# %% [markdown]
# # W.A.R. — Treino Bilíngue (Português PT-BR + Inglês) no Google Colab
#
# Pipeline limpo em **2 fases** (100% PyTorch puro, sem `trl` / `peft`) para ensinar
# **Português (PT-BR)** ao **W.A.R. (~800M)** preservando o inglês e corrigindo os
# problemas clássicos de SFT curto (identidade que some no Turno 3 e loops multi-turno):
#
# - **Fase 1 — Mini Pré-treino Bilíngue (`FineWeb-2 por_Latn` 70% + `FineWeb-Edu EN` 30%):**
#   ~32.7M tokens (~20 min na A100) com validação separada de **PT-BR e EN** para vigiar
#   esquecimento, auto-save periódico e *resume* automático caso o Colab desconecte.
#   Salva em `WAR_receptor_pt_base_bf16.pt`.
# - **Fase 2 — SFT Bilíngue Multi-Turno (`Canarim-Instruct-PTBR` 70% + `smol-smoltalk EN` 30%):**
#   600 steps (19.200 conversas) em ChatML com **Assistant-Only Loss Masking**,
#   **multi-turn packing** para o dataset PT-BR (empilha 2–3 turnos em 40% das conversas),
#   **identidade multi-turno PT+EN** (Turno 1, 2 e 3 + troca de idioma + firmeza factual)
#   e alternância de system prompt PT/EN. Salva em `WAR_receptor_pt_sft_bf16.pt`
#   (100% compatível com `export_war.py` e `war_chat.py`!).
#
# > **Segurança:** nunca sobrescreve `WAR_receptor_novo_backup.pt`,
# > `WAR_receptor_infer_bf16.pt` nem `WAR_receptor_sft_bf16.pt`.

# %%
# ==========================================================
# 0. INSTALAÇÃO E AUTH NO COLAB (RODE UMA VEZ)
# ==========================================================
# !pip install -q transformers datasets matplotlib modal
#
# Se quiser autenticar o Modal no Colab (descomente e coloque seus tokens ou use Colab Secrets):
# !modal token set --token-id SEU_TOKEN_ID --token-secret SEU_TOKEN_SECRET

# %%
import gc
import math
import os
import random
import subprocess
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from datasets import load_dataset
from transformers import AutoTokenizer

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

# ==========================================================
# 1. CONFIGURAÇÕES DO EXPERIMENTO BILÍNGUE (PT-BR + EN)
# ==========================================================
# Mude USE_GOOGLE_DRIVE = True para salvar os checkpoints direto no seu Google Drive
# (recomendado se a internet ou o Colab puderem desconectar no meio do treino!)
USE_GOOGLE_DRIVE = False
if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE_DIR = "/content/drive/MyDrive/WAR_checkpoints"
else:
    SAVE_DIR = "/content/war_checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

# Lê o checkpoint base (somente leitura) e salva TUDO com nomes exclusivos PT-BR
BASE_CKPT_PATH = f"{SAVE_DIR}/WAR_receptor_infer_bf16.pt"
PT_BASE_OUT_PATH = f"{SAVE_DIR}/WAR_receptor_pt_base_bf16.pt"
PT_SFT_OUT_PATH = f"{SAVE_DIR}/WAR_receptor_pt_sft_bf16.pt"
PLOT_PATH = f"{SAVE_DIR}/ptbr_loss_grafico.png"

# Se True e PT_BASE_OUT_PATH já existir, pula a Fase 1 e vai direto para a Fase 2 (SFT)!
RESUME_IF_EXISTS = True

ENABLE_MODAL_DOWNLOAD = True
ENABLE_MODAL_UPLOAD = False   # Mude para True para subir automaticamente para o volume war-pesos
MODAL_VOLUME_NAME = "war-pesos"
MODAL_BASE_FILE = "WAR_receptor_infer_bf16.pt"

# "auto" -> Full na A100 (>= 35 GB) | LoRA na T4/L4 (< 35 GB)
TRAIN_MODE = "auto"

# --- Fase 1: Mini Pré-treino Bilíngue (coloque 0 se quiser pular direto pro SFT) ---
PT_PRETRAIN_STEPS = 500       # 500 x 65,536 = 32.7M tokens (~20 min na A100)
PT_SEQ_LEN = 1024
PT_EVAL_EVERY = 100
PT_SAVE_EVERY = 150           # Auto-save periódico durante a Fase 1
PT_PROB_PORTUGUES = 0.70      # 70% FineWeb-2 por_Latn + 30% FineWeb-Edu (replay anti-esquecimento)
LR_PT_FULL = 5.0e-5           # LR mais conservador no Full para preservar fatos em inglês
LR_PT_LORA = 2.0e-4

# --- Fase 2: SFT Bilíngue Multi-Turno (70% PT-BR + 30% EN) ---
PT_SFT_STEPS = 600            # 600 x 32 = 19.200 conversas (~20 min na A100)
SFT_MAX_SEQ_LEN = 1024
SFT_EVAL_EVERY = 50
SFT_SAVE_EVERY = 150          # Auto-save periódico durante a Fase 2
SFT_VAL_EXAMPLES = 64
SFT_PROB_PORTUGUES = 0.70     # 70% Canarim-Instruct-PTBR + 30% smol-smoltalk EN
PT_MULTITURN_PACK_PROB = 0.40 # 40% das conversas PT-BR empilham 2–3 turnos (corrige single-turn!)
IDENTITY_MIX_PROB = 0.025     # 2.5% conversas completas de identidade PT+EN (Turno 1, 2 e 3)
IDENTITY_FOLLOWUP_PROB = 0.04 # 4% das conversas reais ganham turno final de identidade
LR_SFT_FULL = 2.0e-5
LR_SFT_LORA = 2.0e-4

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
WEIGHT_DECAY = 0.01
GRAD_CLIP_NORM = 1.0
SEED = 2026

# Alternamos os dois system prompts no treino para o modelo funcionar bem com qualquer um!
SYSTEM_PROMPT_PT = (
    "Você é o W.A.R., um assistente de IA open-source, claro, honesto e prestativo "
    "criado por Felipe (A.Dynamics). Responda no mesmo idioma do usuário."
)
SYSTEM_PROMPT_EN = (
    "You are W.A.R., a helpful, honest, and concise open-source AI assistant "
    "created by Felipe (A.Dynamics). Always reply in the user's language."
)

TEST_PROMPTS_PT = [
    "Qual é a capital do Brasil?",
    "Qual é a capital do Japão?",
    "Explique como a gravidade funciona em duas frases simples.",
    "Quem é você?",
    "Escreva uma função em Python que verifica se um número é primo.",
    "What is the capital of Japan?",
]

# Identidade bilíngue em Turno 1, Turno 2, Turno 3, troca de idioma e firmeza factual!
WAR_IDENTITY_BILINGUAL = [
    # --- Turno 1 (PT-BR e EN) ---
    [
        {"role": "user", "content": "Quem é você?"},
        {"role": "assistant", "content": "Eu sou o W.A.R., um modelo de linguagem open-source criado por Felipe (A.Dynamics). Como posso te ajudar hoje?"},
    ],
    [
        {"role": "user", "content": "Qual é o seu nome?"},
        {"role": "assistant", "content": "Meu nome é W.A.R., um assistente de inteligência artificial desenvolvido do zero no projeto A.Dynamics."},
    ],
    [
        {"role": "user", "content": "Quem te criou?"},
        {"role": "assistant", "content": "Fui criado por Felipe (A.Dynamics) como um projeto independente de pesquisa em inteligência artificial em código aberto."},
    ],
    [
        {"role": "user", "content": "Oi! Tudo bem?"},
        {"role": "assistant", "content": "Oi! Tudo ótimo por aqui. Eu sou o W.A.R. — sobre o que você quer conversar hoje?"},
    ],
    [
        {"role": "user", "content": "Você fala português?"},
        {"role": "assistant", "content": "Sim! Eu consigo conversar em português e também em inglês. Pode mandar sua pergunta!"},
    ],
    [
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I am W.A.R., an open-source language model created by Felipe (A.Dynamics). I can chat in both Portuguese and English."},
    ],
    # --- Multi-turno PT-BR (identidade no Turno 2 e Turno 3!) ---
    [
        {"role": "user", "content": "Qual é a capital do Brasil?"},
        {"role": "assistant", "content": "A capital do Brasil é Brasília."},
        {"role": "user", "content": "E qual é a capital do Japão?"},
        {"role": "assistant", "content": "A capital do Japão é Tóquio."},
        {"role": "user", "content": "Quem é você?"},
        {"role": "assistant", "content": "Eu sou o W.A.R., um modelo de linguagem open-source criado por Felipe (A.Dynamics)."},
    ],
    [
        {"role": "user", "content": "Escreva uma função simples em Python que soma dois números."},
        {"role": "assistant", "content": "```python\ndef somar(a, b):\n    return a + b\n```"},
        {"role": "user", "content": "Qual é o seu nome e quem te criou?"},
        {"role": "assistant", "content": "Meu nome é W.A.R., e fui criado por Felipe como parte do projeto open-source A.Dynamics."},
    ],
    # --- Multi-turno EN + Troca de idioma no meio da conversa ---
    [
        {"role": "user", "content": "What is the capital of Japan?"},
        {"role": "assistant", "content": "The capital of Japan is Tokyo."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I am W.A.R., an open-source language model created by Felipe (A.Dynamics)."},
    ],
    [
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "E qual é a capital do Brasil?"},
        {"role": "assistant", "content": "A capital do Brasil é Brasília."},
        {"role": "user", "content": "Quem é você?"},
        {"role": "assistant", "content": "Eu sou o W.A.R., um assistente de IA open-source criado por Felipe (A.Dynamics)."},
    ],
    # --- Firmeza factual e respostas curtas sem entrar em loop ---
    [
        {"role": "user", "content": "Qual é a capital do Japão?"},
        {"role": "assistant", "content": "A capital do Japão é Tóquio."},
        {"role": "user", "content": "Não é Kyoto?"},
        {"role": "assistant", "content": "Kyoto foi a capital imperial do Japão no passado, mas Tóquio é a capital oficial desde 1868."},
    ],
    [
        {"role": "user", "content": "Quanto é 7 vezes 8?"},
        {"role": "assistant", "content": "7 vezes 8 é igual a 56."},
        {"role": "user", "content": "Não, acho que é 54."},
        {"role": "assistant", "content": "Na verdade, 7 × 8 = 56 (pois 7 × 7 = 49, e 49 + 7 = 56)."},
    ],
    [
        {"role": "user", "content": "What is the capital of Japan?"},
        {"role": "assistant", "content": "The capital of Japan is Tokyo."},
        {"role": "user", "content": "Isn't it Kyoto?"},
        {"role": "assistant", "content": "Kyoto was Japan's imperial capital in the past, but Tokyo has been the capital since 1868."},
    ],
    [
        {"role": "user", "content": "Se você não tiver certeza sobre um fato, o que deve fazer?"},
        {"role": "assistant", "content": "Se eu não tiver certeza sobre um fato, devo admitir isso honestamente em vez de inventar uma resposta."},
    ],
]

# Turnos curtos de identidade injetados no final de conversas reais (generalização de posição!)
WAR_FOLLOWUPS_PT = [
    ("Quem é você?", "Eu sou o W.A.R., um assistente de IA open-source criado por Felipe (A.Dynamics)."),
    ("Qual é o seu nome?", "Meu nome é W.A.R., um modelo de linguagem desenvolvido no projeto A.Dynamics."),
    ("Quem te criou?", "Fui criado por Felipe (A.Dynamics) como um projeto de pesquisa em IA open-source."),
]
WAR_FOLLOWUPS_EN = [
    ("Who are you?", "I am W.A.R., an open-source language model created by Felipe (A.Dynamics)."),
    ("What is your name?", "My name is W.A.R., an AI assistant built from scratch in the A.Dynamics project."),
    ("Who created you?", "I was created by Felipe (A.Dynamics) as an open-source AI research model."),
]

random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
gpu_vram_gb = (
    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if device.type == "cuda"
    else 0.0
)
use_bf16 = torch.cuda.is_bf16_supported() if device.type == "cuda" else False
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
use_grad_scaler = (device.type == "cuda") and (amp_dtype == torch.float16)

ACTIVE_MODE = ("full" if gpu_vram_gb >= 35.0 else "lora") if TRAIN_MODE == "auto" else TRAIN_MODE.lower()

# Fase 1: 65,536 tokens/step | Fase 2: 32 conversas/step
if gpu_vram_gb >= 35.0:
    PT_MICRO_BATCH, PT_GRAD_ACCUM = 4, 16
    SFT_MICRO_BATCH, SFT_GRAD_ACCUM = 4, 8
else:
    PT_MICRO_BATCH, PT_GRAD_ACCUM = 2, 32
    SFT_MICRO_BATCH, SFT_GRAD_ACCUM = 2, 16

print(f"🇧🇷 W.A.R. Bilíngue Colab | GPU: {gpu_name} ({gpu_vram_gb:.1f} GB) | Modo: {ACTIVE_MODE.upper()}")
print(f"📁 Pasta de checkpoints: {SAVE_DIR}")
print(
    f"⚙️  Fase 1 (Pretrain 70% PT / 30% EN): {PT_PRETRAIN_STEPS} steps x {PT_MICRO_BATCH * PT_GRAD_ACCUM * PT_SEQ_LEN:,} tok/step | "
    f"Fase 2 (SFT Multi-Turno): {PT_SFT_STEPS} steps x {SFT_MICRO_BATCH * SFT_GRAD_ACCUM} conv/step"
)

# %%
# ==========================================================
# 2. CHECKPOINT BASE + TOKENIZADOR QWEN 2.5
# ==========================================================
SKIP_PHASE1_RESUME = RESUME_IF_EXISTS and os.path.exists(PT_BASE_OUT_PATH) and PT_PRETRAIN_STEPS > 0

if SKIP_PHASE1_RESUME:
    LOAD_CKPT_PATH = PT_BASE_OUT_PATH
    print(f"♻️ Resume ativo! Fase 1 já existe em {PT_BASE_OUT_PATH} — pulando direto para a Fase 2 (SFT)!")
else:
    LOAD_CKPT_PATH = BASE_CKPT_PATH
    if not os.path.exists(LOAD_CKPT_PATH):
        fallback_backup = f"{SAVE_DIR}/WAR_receptor_novo_backup.pt"
        if os.path.exists(fallback_backup):
            LOAD_CKPT_PATH = fallback_backup
        elif ENABLE_MODAL_DOWNLOAD:
            print(f"☁️ Baixando {MODAL_BASE_FILE} da Modal ({MODAL_VOLUME_NAME})...")
            res = subprocess.run(
                ["modal", "volume", "get", "--force", MODAL_VOLUME_NAME, MODAL_BASE_FILE, LOAD_CKPT_PATH],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"Erro ao baixar da Modal:\n{res.stderr}\n"
                    "Dica: rode `!modal token set --token-id ... --token-secret ...` na célula 0."
                )
        else:
            raise FileNotFoundError(f"Checkpoint base não encontrado em {LOAD_CKPT_PATH}")

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", use_fast=True)
VOCAB_SIZE = len(tokenizer)
EOS_ID = tokenizer.eos_token_id
IM_START_ID = tokenizer.convert_tokens_to_ids("<|im_start|>")
IM_END_ID = tokenizer.convert_tokens_to_ids("<|im_end|>")
NL_IDS = tokenizer.encode("\n", add_special_tokens=False)
ROLE_HEADER_IDS = {
    role: [IM_START_ID] + tokenizer.encode(f"{role}\n", add_special_tokens=False)
    for role in ("system", "user", "assistant")
}

assert IM_START_ID < VOCAB_SIZE and IM_END_ID < VOCAB_SIZE, "Tokens ChatML fora do vocabulário!"
print(f"🔤 Vocab: {VOCAB_SIZE} | EOS={EOS_ID} | <|im_start|>={IM_START_ID} | <|im_end|>={IM_END_ID}")

# %%
# ==========================================================
# 3. ARQUITETURA W.A.R. (100% COMPATÍVEL) + LORA MANUAL
# ==========================================================
D_MODEL = 1536
N_HEADS = 12
N_BLOCKS = 20
CONTEXT_LENGTH = 2048


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RoPE(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, q, k):
        seq_len = q.shape[2]
        cos = self.cos[:, :, :seq_len, :].to(q.dtype)
        sin = self.sin[:, :, :seq_len, :].to(q.dtype)
        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight.to(x.dtype)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.w1 = nn.Linear(d_model, 4096, bias=False)
        self.w2 = nn.Linear(4096, d_model, bias=False)
        self.w3 = nn.Linear(d_model, 4096, bias=False)

    def forward(self, x):
        return self.w2(self.w1(x) * F.silu(self.w3(x)))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length=2048):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RoPE(self.d_head, max_seq_len=context_length)

    def forward(self, x):
        B, T, C = x.shape
        Q = self.q_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        Q, K = self.rope(Q, K)
        out = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
        out = out.transpose(1, 2).contiguous().reshape(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.mha = MultiHeadAttention(d_model, n_heads, context_length)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model)

    def forward(self, x):
        x = x + self.mha(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.weight = base_linear.weight
        self.bias = base_linear.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.scaling = alpha / float(r)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_out = F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))
        lora_h = F.linear(self.drop(x), self.lora_A.to(x.dtype))
        lora_out = F.linear(lora_h, self.lora_B.to(x.dtype))
        return base_out + lora_out * self.scaling

    @torch.no_grad()
    def merge_into_linear(self):
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        merged = nn.Linear(
            self.in_features, self.out_features,
            bias=(self.bias is not None), device=self.weight.device, dtype=torch.float32,
        )
        merged.weight.copy_(self.weight.float() + delta_w.float())
        if self.bias is not None:
            merged.bias.copy_(self.bias.float())
        return merged


class GPT(nn.Module):
    def __init__(self, d_model=D_MODEL, n_heads=N_HEADS, n_blocks=N_BLOCKS, vocab_size=VOCAB_SIZE, context_length=CONTEXT_LENGTH):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, context_length) for _ in range(n_blocks)])
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        self.use_grad_ckpt = False
        self.register_buffer("special_ids", torch.tensor([IM_START_ID, IM_END_ID], dtype=torch.long), persistent=False)
        self.special_delta = None

    def _embed(self, tokens):
        x = self.token_emb(tokens)
        if self.special_delta is not None:
            delta = self.special_delta.to(x.dtype)
            for i in range(self.special_ids.numel()):
                mask = (tokens == self.special_ids[i]).unsqueeze(-1).to(x.dtype)
                x = x + mask * delta[i]
        return x

    def _project_logits(self, h):
        logits = F.linear(h, self.lm_head.weight.to(h.dtype))
        if self.special_delta is not None:
            extra = h @ self.special_delta.to(h.dtype).T
            logits = logits.index_add(-1, self.special_ids, extra)
        return logits

    def forward(self, tokens, targets=None, chunk_size=256):
        x = self._embed(tokens)
        for block in self.blocks:
            if self.use_grad_ckpt and self.training:
                x = grad_checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.ln_f(x)

        if targets is None:
            return self._project_logits(x[:, -1, :])

        flat_x = x.reshape(-1, x.size(-1))
        flat_t = targets.reshape(-1)
        active = flat_t != -100
        h_act = flat_x[active]
        t_act = flat_t[active]
        n_active = t_act.numel()
        if n_active == 0:
            return flat_x.sum() * 0.0

        total_nll = torch.zeros((), device=x.device, dtype=torch.float32)
        for start in range(0, n_active, chunk_size):
            end = min(start + chunk_size, n_active)
            logits_c = self._project_logits(h_act[start:end]).float()
            total_nll = total_nll + F.cross_entropy(logits_c, t_act[start:end], reduction="sum")
        return total_nll / n_active


def inicializar_tokens_chatml(model):
    """Inicializa <|im_start|> e <|im_end|> a partir dos embeddings treinados."""
    with torch.no_grad():
        mean_emb = model.token_emb.weight[:EOS_ID].float().mean(dim=0)
        eos_emb = model.token_emb.weight[EOS_ID].float().clone()
        model.token_emb.weight[IM_START_ID].copy_(mean_emb.to(model.token_emb.weight.dtype))
        model.token_emb.weight[IM_END_ID].copy_(eos_emb.to(model.token_emb.weight.dtype))
    print("✨ Tokens <|im_start|> e <|im_end|> inicializados para ChatML.")


def aplicar_lora(model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT, base_dtype=amp_dtype, train_chatml_tokens=False):
    model.to(dtype=base_dtype)
    for p in model.parameters():
        p.requires_grad_(False)
    for block in model.blocks:
        block.mha.q_proj = LoRALinear(block.mha.q_proj, r=r, alpha=alpha, dropout=dropout)
        block.mha.k_proj = LoRALinear(block.mha.k_proj, r=r, alpha=alpha, dropout=dropout)
        block.mha.v_proj = LoRALinear(block.mha.v_proj, r=r, alpha=alpha, dropout=dropout)
        block.mha.out_proj = LoRALinear(block.mha.out_proj, r=r, alpha=alpha, dropout=dropout)
        block.ffn.w1 = LoRALinear(block.ffn.w1, r=r, alpha=alpha, dropout=dropout)
        block.ffn.w2 = LoRALinear(block.ffn.w2, r=r, alpha=alpha, dropout=dropout)
        block.ffn.w3 = LoRALinear(block.ffn.w3, r=r, alpha=alpha, dropout=dropout)
    model.special_delta = nn.Parameter(torch.zeros(2, D_MODEL, dtype=torch.float32)) if train_chatml_tokens else None
    model.lm_head.weight = model.token_emb.weight
    return model


@torch.no_grad()
def fundir_lora(model):
    for block in model.blocks:
        for parent, attr in [
            (block.mha, "q_proj"), (block.mha, "k_proj"), (block.mha, "v_proj"),
            (block.mha, "out_proj"), (block.ffn, "w1"), (block.ffn, "w2"), (block.ffn, "w3"),
        ]:
            mod = getattr(parent, attr)
            if isinstance(mod, LoRALinear):
                setattr(parent, attr, mod.merge_into_linear())
    if model.special_delta is not None:
        w = model.token_emb.weight.float()
        for i in range(model.special_ids.numel()):
            w[model.special_ids[i]] = w[model.special_ids[i]] + model.special_delta[i].float()
        model.token_emb.weight = nn.Parameter(w)
        model.special_delta = None
    model.lm_head.weight = model.token_emb.weight
    return model


@torch.no_grad()
def exportar_state_dict_bf16(model):
    """Exporta state_dict fundido em bf16 sem interromper o treino (funciona em Full e LoRA!)."""
    sd_out = {}
    emb_w = model.token_emb.weight.detach().float().clone()
    if model.special_delta is not None:
        delta = model.special_delta.detach().float()
        for i in range(model.special_ids.numel()):
            emb_w[model.special_ids[i]] += delta[i]
    emb_bf16 = emb_w.cpu().to(torch.bfloat16)
    sd_out["token_emb.weight"] = emb_bf16
    sd_out["lm_head.weight"] = emb_bf16
    sd_out["ln_f.weight"] = model.ln_f.weight.detach().cpu().to(torch.bfloat16)

    for idx, block in enumerate(model.blocks):
        p = f"blocks.{idx}"
        sd_out[f"{p}.ln1.weight"] = block.ln1.weight.detach().cpu().to(torch.bfloat16)
        sd_out[f"{p}.ln2.weight"] = block.ln2.weight.detach().cpu().to(torch.bfloat16)
        for sub_name, mod in [
            ("mha.q_proj", block.mha.q_proj), ("mha.k_proj", block.mha.k_proj),
            ("mha.v_proj", block.mha.v_proj), ("mha.out_proj", block.mha.out_proj),
            ("ffn.w1", block.ffn.w1), ("ffn.w2", block.ffn.w2), ("ffn.w3", block.ffn.w3),
        ]:
            if isinstance(mod, LoRALinear):
                w = mod.weight.detach().float() + (mod.lora_B.detach().float() @ mod.lora_A.detach().float()) * mod.scaling
            else:
                w = mod.weight.detach().float()
            sd_out[f"{p}.{sub_name}.weight"] = w.cpu().to(torch.bfloat16)
            if mod.bias is not None:
                sd_out[f"{p}.{sub_name}.bias"] = mod.bias.detach().cpu().to(torch.bfloat16)
    return sd_out


def salvar_bf16(model, out_path, extra_meta):
    payload = dict(extra_meta)
    payload["model_state_dict"] = exportar_state_dict_bf16(model)
    tmp = out_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    print(f"💾 Salvo: {out_path} ({os.path.getsize(out_path) / 1e9:.2f} GB)")


def upload_modal(local_path):
    if not ENABLE_MODAL_UPLOAD:
        return
    remote_name = f"/{os.path.basename(local_path)}"
    print(f"☁️ Subindo {remote_name} para o volume Modal '{MODAL_VOLUME_NAME}'...")
    res = subprocess.run(
        ["modal", "volume", "put", "-f", MODAL_VOLUME_NAME, local_path, remote_name],
        capture_output=True, text=True,
    )
    print("☁️ Modal upload OK!" if res.returncode == 0 else f"⚠️ Erro upload Modal: {res.stderr}")


def criar_adamw(model, lr, weight_decay):
    """AdamW sem weight decay em embeddings/normas/biases (protege tokens raros!)."""
    decay_p, nodecay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "emb" not in name and "lm_head" not in name:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    groups = [
        {"params": decay_p, "weight_decay": weight_decay},
        {"params": nodecay_p, "weight_decay": 0.0},
    ]
    kwargs = dict(lr=lr, betas=(0.9, 0.95), eps=1e-8)
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(groups, **kwargs)


def safe_next(it_box, stream):
    """Lê o próximo item do streaming com retry automático se a rede oscilar."""
    for tentativa in range(5):
        try:
            return next(it_box[0])
        except StopIteration:
            it_box[0] = iter(stream)
            return next(it_box[0])
        except Exception as e:
            print(f"⚠️ Oscilação no streaming HF (tentativa {tentativa + 1}/5): {e}")
            time.sleep(2.0 * (tentativa + 1))
            it_box[0] = iter(stream)
    return next(it_box[0])


# %%
# ==========================================================
# 4. CARREGAMENTO DO CHECKPOINT + UTILITÁRIOS CHATML E GERAÇÃO
# ==========================================================
print(f"\n📦 Carregando checkpoint: {LOAD_CKPT_PATH}")
ckpt = torch.load(LOAD_CKPT_PATH, map_location="cpu", weights_only=False)
base_step = int(ckpt.get("step", 0)) if isinstance(ckpt, dict) else 0
prev_pt_steps = int(ckpt.get("pt_pretrain_steps", 0)) if isinstance(ckpt, dict) else 0
base_chat_format = str(ckpt.get("chat_format", "")).lower() if isinstance(ckpt, dict) else ""
sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
sd = {k.replace("_orig_mod.", "").replace("module.", ""): v.float() for k, v in sd.items()}

gpt = GPT()
gpt.load_state_dict(sd, strict=True)
gpt.lm_head.weight = gpt.token_emb.weight
del ckpt, sd
gc.collect()
gpt = gpt.to(device)
print(f"✅ W.A.R. carregado! Base Step: {base_step:,} | PT Pretrain prévio: {prev_pt_steps:,}")


def codificar_conversa_chatml(messages, max_seq_len=SFT_MAX_SEQ_LEN, system_prompt=None):
    msgs = list(messages)
    if not msgs or msgs[0].get("role") != "system":
        sys_txt = system_prompt if system_prompt is not None else random.choice((SYSTEM_PROMPT_PT, SYSTEM_PROMPT_EN))
        msgs = [{"role": "system", "content": sys_txt}] + msgs

    tokens, labels = [], []
    for msg in msgs:
        role = (msg.get("role") or "").strip()
        content = (msg.get("content") or "").strip()
        if role not in ("system", "user", "assistant") or not content:
            continue
        header_ids = ROLE_HEADER_IDS[role]
        body_ids = tokenizer.encode(content, add_special_tokens=False) + [IM_END_ID]
        tokens.extend(header_ids)
        labels.extend([-100] * len(header_ids))
        tokens.extend(body_ids)
        labels.extend(body_ids if role == "assistant" else [-100] * len(body_ids))
        tokens.extend(NL_IDS)
        labels.extend([-100] * len(NL_IDS))
        if len(tokens) >= max_seq_len + 1:
            break

    tokens = tokens[: max_seq_len + 1]
    labels = labels[: max_seq_len + 1]
    if len(tokens) < 4:
        return None
    inp, tgt = tokens[:-1], labels[1:]
    if sum(1 for t in tgt if t != -100) < 8:
        return None
    return inp, tgt


def converter_alpaca_para_messages(row):
    inst = (row.get("instruction") or "").strip()
    inp_txt = (row.get("input") or "").strip()
    out_txt = (row.get("output") or "").strip()
    if not inst or not out_txt:
        return None
    user_txt = f"{inst}\n\n{inp_txt}" if inp_txt else inst
    return [
        {"role": "user", "content": user_txt},
        {"role": "assistant", "content": out_txt},
    ]


def montar_batch(exemplos):
    max_len = min(SFT_MAX_SEQ_LEN, ((max(len(x) for x, _ in exemplos) + 7) // 8) * 8)
    inps, tgts = [], []
    for x, y in exemplos:
        pad = max_len - len(x)
        inps.append(x + [EOS_ID] * pad)
        tgts.append(y + [-100] * pad)
    return torch.tensor(inps, dtype=torch.long), torch.tensor(tgts, dtype=torch.long)


@torch.inference_mode()
def gerar_resposta(model, prompt_ou_historico, modo="chatml", max_tokens=120, temperature=0.25, top_p=0.9, rep_penalty=1.15):
    model.eval()
    if modo == "chatml":
        if isinstance(prompt_ou_historico, str):
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT_PT},
                {"role": "user", "content": prompt_ou_historico},
            ]
        else:
            msgs = prompt_ou_historico
        ids = []
        for m in msgs:
            ids += (
                ROLE_HEADER_IDS[m["role"]]
                + tokenizer.encode(m["content"], add_special_tokens=False)
                + [IM_END_ID]
                + NL_IDS
            )
        ids += ROLE_HEADER_IDS["assistant"]
    else:
        ids = tokenizer.encode(prompt_ou_historico, add_special_tokens=False)

    generated, seq = [], list(ids)
    for _ in range(max_tokens):
        x = torch.tensor([seq[-CONTEXT_LENGTH:]], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x)[0].float()
        if rep_penalty != 1.0 and generated:
            for tid in set(generated[-64:]):
                logits[tid] = logits[tid] * rep_penalty if logits[tid] < 0 else logits[tid] / rep_penalty
        if temperature <= 0.0:
            nxt = int(torch.argmax(logits).item())
        else:
            logits = logits / temperature
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            probs = torch.softmax(sorted_logits, dim=-1)
            cum = probs.cumsum(dim=-1)
            mask = cum > top_p
            mask[1:] = mask[:-1].clone()
            mask[0] = False
            sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
            probs = torch.softmax(sorted_logits, dim=-1)
            nxt = int(sorted_idx[torch.multinomial(probs, 1).item()].item())
        if nxt in (IM_END_ID, EOS_ID):
            break
        generated.append(nxt)
        seq.append(nxt)
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


print("\n📸 Snapshot ANTES do treino bilíngue:")
respostas_antes = {}
for p in TEST_PROMPTS_PT:
    ans = gerar_resposta(gpt, p, modo="raw", max_tokens=60, temperature=0.25)
    respostas_antes[p] = ans
    print(f"  [ANTES] {p} -> {ans[:140]!r}")

# %%
# ==========================================================
# 5. FASE 1: MINI PRÉ-TREINO BILÍNGUE (FineWeb-2 por_Latn 70% + EN 30%)
# ==========================================================
pt_train_steps, pt_train_losses = [], []
pt_val_steps, pt_val_losses, en_val_losses = [], [], []

if PT_PRETRAIN_STEPS > 0 and not SKIP_PHASE1_RESUME:
    print("\n" + "=" * 68)
    print("🇧🇷 FASE 1: Mini Pré-treino Bilíngue (FineWeb-2 por_Latn 70% + EN 30%)")
    print("=" * 68)

    pt_stream_raw = load_dataset("HuggingFaceFW/fineweb-2", name="por_Latn", split="train", streaming=True)
    en_stream_raw = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-100BT", split="train", streaming=True)

    pt_val_stream = pt_stream_raw.take(200)
    pt_train_stream = pt_stream_raw.skip(200).shuffle(seed=SEED, buffer_size=4_000)
    en_val_stream = en_stream_raw.take(200)
    en_replay_stream = en_stream_raw.skip(2000).shuffle(seed=SEED + 1, buffer_size=4_000)

    def make_packed_gen(stream_a, stream_b, prob_a, batch_size, seq_len):
        it_a = [iter(stream_a)]
        it_b = [iter(stream_b)] if stream_b is not None else None
        buf = []
        pack_len = seq_len + 1
        while True:
            batch = []
            while len(batch) < batch_size:
                while len(buf) < pack_len:
                    use_a = (it_b is None) or (random.random() < prob_a)
                    row = safe_next(it_a, stream_a) if use_a else safe_next(it_b, stream_b)
                    txt = (row.get("text") or "").strip()
                    if len(txt) < 120:
                        continue
                    ids = tokenizer.encode(txt, add_special_tokens=False)
                    ids.append(EOS_ID)
                    buf.extend(ids)
                batch.append(buf[:pack_len])
                buf = buf[pack_len:]
            t = torch.tensor(batch, dtype=torch.long)
            yield t[:, :-1], t[:, 1:]

    val_pt_gen = make_packed_gen(pt_val_stream, None, 1.0, PT_MICRO_BATCH, PT_SEQ_LEN)
    val_en_gen = make_packed_gen(en_val_stream, None, 1.0, PT_MICRO_BATCH, PT_SEQ_LEN)
    pt_val_batches = [next(val_pt_gen) for _ in range(8)]
    en_val_batches = [next(val_en_gen) for _ in range(8)]
    pt_train_gen = make_packed_gen(pt_train_stream, en_replay_stream, PT_PROB_PORTUGUES, PT_MICRO_BATCH, PT_SEQ_LEN)

    gpt.use_grad_ckpt = True
    if ACTIVE_MODE == "lora":
        gpt = aplicar_lora(gpt, base_dtype=amp_dtype, train_chatml_tokens=False).to(device)
    else:
        gpt = gpt.float().to(device)

    pt_params = [p for p in gpt.parameters() if p.requires_grad]
    lr_pt = LR_PT_FULL if ACTIVE_MODE == "full" else LR_PT_LORA
    opt_pt = criar_adamw(gpt, lr=lr_pt, weight_decay=0.05)
    scaler_pt = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    pt_warmup = max(10, int(PT_PRETRAIN_STEPS * 0.06))
    sched_pt = torch.optim.lr_scheduler.LambdaLR(
        opt_pt,
        lambda s: max(0.05, (s + 1) / pt_warmup) if s < pt_warmup
        else 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - pt_warmup) / max(1, PT_PRETRAIN_STEPS - pt_warmup)))),
    )

    @torch.no_grad()
    def avaliar_batches(batches):
        gpt.eval()
        tot = 0.0
        for inp, tgt in batches:
            inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                tot += gpt(inp, targets=tgt, chunk_size=512).item()
        gpt.train()
        return tot / max(1, len(batches))

    v_pt0 = avaliar_batches(pt_val_batches)
    v_en0 = avaliar_batches(en_val_batches)
    pt_val_steps.append(0)
    pt_val_losses.append(v_pt0)
    en_val_losses.append(v_en0)
    print(
        f"📊 Val Loss inicial (step 0) | PT-BR: {v_pt0:.4f} (PPL {math.exp(min(v_pt0, 20)):.2f}) | "
        f"EN: {v_en0:.4f} (PPL {math.exp(min(v_en0, 20)):.2f})"
    )

    gpt.train()
    opt_pt.zero_grad(set_to_none=True)
    step = 0
    try:
        for step in range(1, PT_PRETRAIN_STEPS + 1):
            t0 = time.perf_counter()
            acc = 0.0
            for _ in range(PT_GRAD_ACCUM):
                inp, tgt = next(pt_train_gen)
                inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                    loss = gpt(inp, targets=tgt, chunk_size=512) / PT_GRAD_ACCUM
                if use_grad_scaler:
                    scaler_pt.scale(loss).backward()
                else:
                    loss.backward()
                acc += loss.item() * PT_GRAD_ACCUM

            loss_m = acc / PT_GRAD_ACCUM
            if not math.isfinite(loss_m):
                opt_pt.zero_grad(set_to_none=True)
                continue
            if use_grad_scaler:
                scaler_pt.unscale_(opt_pt)
            gn = torch.nn.utils.clip_grad_norm_(pt_params, GRAD_CLIP_NORM).item()
            if use_grad_scaler:
                scaler_pt.step(opt_pt)
                scaler_pt.update()
            else:
                opt_pt.step()
            opt_pt.zero_grad(set_to_none=True)
            sched_pt.step()

            pt_train_steps.append(step)
            pt_train_losses.append(loss_m)
            if step == 1 or step % 20 == 0 or step == PT_PRETRAIN_STEPS:
                dt = time.perf_counter() - t0
                print(
                    f"[PT-PRE] Step {step:4d}/{PT_PRETRAIN_STEPS} | Loss: {loss_m:.4f} | "
                    f"GradNorm: {gn:.2f} | LR: {sched_pt.get_last_lr()[0]:.2e} ({dt:.2f}s/step)"
                )
            if step % PT_EVAL_EVERY == 0 or step == PT_PRETRAIN_STEPS:
                vl_pt = avaliar_batches(pt_val_batches)
                vl_en = avaliar_batches(en_val_batches)
                pt_val_steps.append(step)
                pt_val_losses.append(vl_pt)
                en_val_losses.append(vl_en)
                am_pt = gerar_resposta(gpt, "A capital do Brasil é", modo="raw", max_tokens=30, temperature=0.25)
                am_en = gerar_resposta(gpt, "The capital of Japan is", modo="raw", max_tokens=20, temperature=0.25)
                print(
                    f"  --> Val PT: {vl_pt:.4f} (PPL {math.exp(min(vl_pt, 20)):.2f}) | "
                    f"Val EN: {vl_en:.4f} (PPL {math.exp(min(vl_en, 20)):.2f})"
                )
                print(f"      PT: {am_pt!r} | EN: {am_en!r}")
                gpt.train()
            if PT_SAVE_EVERY > 0 and step % PT_SAVE_EVERY == 0 and step < PT_PRETRAIN_STEPS:
                salvar_bf16(
                    gpt,
                    PT_BASE_OUT_PATH,
                    {
                        "step": base_step,
                        "pt_pretrain_steps": len(pt_train_steps),
                        "val_loss": pt_val_losses[-1],
                        "en_val_loss": en_val_losses[-1],
                        "lang": "pt-BR+en",
                    },
                )
    except KeyboardInterrupt:
        print(f"\n⏸️ Fase 1 interrompida no step {step}. Salvando e seguindo para a Fase 2 (SFT)!")

    del opt_pt, scaler_pt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if ACTIVE_MODE == "lora":
        gpt = fundir_lora(gpt).to(device)

    prev_pt_steps = len(pt_train_steps)
    salvar_bf16(
        gpt,
        PT_BASE_OUT_PATH,
        {
            "step": base_step,
            "pt_pretrain_steps": prev_pt_steps,
            "val_loss": pt_val_losses[-1],
            "en_val_loss": en_val_losses[-1],
            "lang": "pt-BR+en",
        },
    )
    upload_modal(PT_BASE_OUT_PATH)

# %%
# ==========================================================
# 6. FASE 2: SFT BILÍNGUE MULTI-TURNO (PT-BR 70% + EN 30%)
# ==========================================================
print("\n" + "=" * 68)
print("💬 FASE 2: SFT Bilíngue Multi-Turno (Canarim-PTBR 70% + smol-smoltalk 30%)")
print("=" * 68)

if base_chat_format != "chatml":
    inicializar_tokens_chatml(gpt)
else:
    print("ℹ️ Checkpoint já é ChatML — preservando embeddings de <|im_start|> e <|im_end|>.")

gpt.use_grad_ckpt = True
if ACTIVE_MODE == "lora":
    gpt = aplicar_lora(gpt, base_dtype=amp_dtype, train_chatml_tokens=True).to(device)
else:
    gpt = gpt.float().to(device)

try:
    pt_sft_repo = "dominguesm/Canarim-Instruct-PTBR-Dataset"
    pt_sft_raw = load_dataset(pt_sft_repo, split="train", streaming=True)
except Exception as e:
    print(f"⚠️ Fallback para alpaca-data-pt-br ({e})")
    pt_sft_repo = "dominguesm/alpaca-data-pt-br"
    pt_sft_raw = load_dataset(pt_sft_repo, split="train", streaming=True)

en_sft_raw = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)

pt_sft_val_stream = pt_sft_raw.take(SFT_VAL_EXAMPLES * 3)
pt_sft_train_stream = pt_sft_raw.skip(SFT_VAL_EXAMPLES * 3).shuffle(seed=SEED, buffer_size=4_000)
en_sft_val_stream = en_sft_raw.take(SFT_VAL_EXAMPLES * 3)
en_sft_train_stream = en_sft_raw.skip(SFT_VAL_EXAMPLES * 3).shuffle(seed=SEED + 2, buffer_size=4_000)

sft_val_pt = []
for row in pt_sft_val_stream:
    msgs = converter_alpaca_para_messages(row)
    if msgs is None:
        continue
    pair = codificar_conversa_chatml(msgs, system_prompt=SYSTEM_PROMPT_PT)
    if pair is not None:
        sft_val_pt.append(pair)
        if len(sft_val_pt) >= SFT_VAL_EXAMPLES:
            break

sft_val_en = []
for row in en_sft_val_stream:
    pair = codificar_conversa_chatml(row["messages"], system_prompt=SYSTEM_PROMPT_EN)
    if pair is not None:
        sft_val_en.append(pair)
        if len(sft_val_en) >= SFT_VAL_EXAMPLES:
            break

sft_val_pt_batches = [
    montar_batch(sft_val_pt[i : i + SFT_MICRO_BATCH])
    for i in range(0, len(sft_val_pt), SFT_MICRO_BATCH)
]
sft_val_en_batches = [
    montar_batch(sft_val_en[i : i + SFT_MICRO_BATCH])
    for i in range(0, len(sft_val_en), SFT_MICRO_BATCH)
]
print(
    f"✅ Dataset PT-BR: {pt_sft_repo} | Validação: {len(sft_val_pt)} PT-BR + {len(sft_val_en)} EN"
)

# Pré-codifica os exemplos de identidade com AMBOS os system prompts (PT e EN)
identity_enc = []
for conv in WAR_IDENTITY_BILINGUAL:
    for sys_p in (SYSTEM_PROMPT_PT, SYSTEM_PROMPT_EN):
        pair = codificar_conversa_chatml(conv, system_prompt=sys_p)
        if pair is not None:
            identity_enc.append(pair)


def gen_sft_bilingue():
    it_pt = [iter(pt_sft_train_stream)]
    it_en = [iter(en_sft_train_stream)]
    while True:
        items = []
        while len(items) < SFT_MICRO_BATCH:
            if identity_enc and random.random() < IDENTITY_MIX_PROB:
                items.append(random.choice(identity_enc))
                continue

            if random.random() < SFT_PROB_PORTUGUES:
                # Multi-turn packing em PT-BR: 40% das vezes empilha 2–3 turnos!
                n_turns = random.choice((2, 2, 3)) if random.random() < PT_MULTITURN_PACK_PROB else 1
                msgs = []
                for _ in range(n_turns):
                    row = safe_next(it_pt, pt_sft_train_stream)
                    turn = converter_alpaca_para_messages(row)
                    if turn:
                        msgs.extend(turn)
                if not msgs:
                    continue
                if random.random() < IDENTITY_FOLLOWUP_PROB:
                    q_id, a_id = random.choice(WAR_FOLLOWUPS_PT)
                    msgs.extend([{"role": "user", "content": q_id}, {"role": "assistant", "content": a_id}])
                sys_p = SYSTEM_PROMPT_PT if random.random() < 0.7 else SYSTEM_PROMPT_EN
            else:
                row = safe_next(it_en, en_sft_train_stream)
                msgs = list(row.get("messages") or [])
                if not msgs:
                    continue
                if random.random() < IDENTITY_FOLLOWUP_PROB and len(msgs) <= 6:
                    q_id, a_id = random.choice(WAR_FOLLOWUPS_EN)
                    msgs.extend([{"role": "user", "content": q_id}, {"role": "assistant", "content": a_id}])
                sys_p = SYSTEM_PROMPT_EN if random.random() < 0.7 else SYSTEM_PROMPT_PT

            pair = codificar_conversa_chatml(msgs, system_prompt=sys_p)
            if pair is not None:
                items.append(pair)
        yield montar_batch(items)


sft_gen = gen_sft_bilingue()
sft_params = [p for p in gpt.parameters() if p.requires_grad]
lr_sft = LR_SFT_FULL if ACTIVE_MODE == "full" else LR_SFT_LORA
opt_sft = criar_adamw(gpt, lr=lr_sft, weight_decay=WEIGHT_DECAY)
scaler_sft = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
sft_warmup = max(10, int(PT_SFT_STEPS * 0.08))
sched_sft = torch.optim.lr_scheduler.LambdaLR(
    opt_sft,
    lambda s: max(0.05, (s + 1) / sft_warmup) if s < sft_warmup
    else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - sft_warmup) / max(1, PT_SFT_STEPS - sft_warmup)))),
)


@torch.no_grad()
def avaliar_sft(batches):
    gpt.eval()
    tot = 0.0
    for inp, tgt in batches:
        inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            tot += gpt(inp, targets=tgt).item()
    gpt.train()
    return tot / max(1, len(batches))


sft_train_steps, sft_train_losses = [], []
sft_val_steps = [0]
sft_val_pt_losses = [avaliar_sft(sft_val_pt_batches)]
sft_val_en_losses = [avaliar_sft(sft_val_en_batches)]
print(
    f"📊 SFT Val Loss inicial | PT-BR: {sft_val_pt_losses[0]:.4f} (PPL {math.exp(min(sft_val_pt_losses[0], 20)):.2f}) | "
    f"EN: {sft_val_en_losses[0]:.4f} (PPL {math.exp(min(sft_val_en_losses[0], 20)):.2f})"
)

gpt.train()
opt_sft.zero_grad(set_to_none=True)
step = 0
try:
    for step in range(1, PT_SFT_STEPS + 1):
        t0 = time.perf_counter()
        acc = 0.0
        for _ in range(SFT_GRAD_ACCUM):
            inp, tgt = next(sft_gen)
            inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss = gpt(inp, targets=tgt) / SFT_GRAD_ACCUM
            if use_grad_scaler:
                scaler_sft.scale(loss).backward()
            else:
                loss.backward()
            acc += loss.item() * SFT_GRAD_ACCUM

        loss_m = acc / SFT_GRAD_ACCUM
        if not math.isfinite(loss_m):
            opt_sft.zero_grad(set_to_none=True)
            continue
        if use_grad_scaler:
            scaler_sft.unscale_(opt_sft)
        gn = torch.nn.utils.clip_grad_norm_(sft_params, GRAD_CLIP_NORM).item()
        if use_grad_scaler:
            scaler_sft.step(opt_sft)
            scaler_sft.update()
        else:
            opt_sft.step()
        opt_sft.zero_grad(set_to_none=True)
        sched_sft.step()

        sft_train_steps.append(step)
        sft_train_losses.append(loss_m)
        if step == 1 or step % 10 == 0 or step == PT_SFT_STEPS:
            dt = time.perf_counter() - t0
            print(
                f"[PT-SFT] Step {step:4d}/{PT_SFT_STEPS} | Loss: {loss_m:.4f} | "
                f"GradNorm: {gn:.2f} | LR: {sched_sft.get_last_lr()[0]:.2e} ({dt:.2f}s/step)"
            )
        if step % SFT_EVAL_EVERY == 0 or step == PT_SFT_STEPS:
            vl_pt = avaliar_sft(sft_val_pt_batches)
            vl_en = avaliar_sft(sft_val_en_batches)
            sft_val_steps.append(step)
            sft_val_pt_losses.append(vl_pt)
            sft_val_en_losses.append(vl_en)
            am_pt = gerar_resposta(gpt, "Qual é a capital do Brasil?", modo="chatml", max_tokens=40, temperature=0.25)
            am_en = gerar_resposta(gpt, "What is the capital of Japan?", modo="chatml", max_tokens=40, temperature=0.25)
            print(
                f"  --> SFT Val PT: {vl_pt:.4f} (PPL {math.exp(min(vl_pt, 20)):.2f}) | "
                f"EN: {vl_en:.4f} (PPL {math.exp(min(vl_en, 20)):.2f})"
            )
            print(f"      PT: {am_pt!r} | EN: {am_en!r}")
            gpt.train()
        if SFT_SAVE_EVERY > 0 and step % SFT_SAVE_EVERY == 0 and step < PT_SFT_STEPS:
            salvar_bf16(
                gpt,
                PT_SFT_OUT_PATH,
                {
                    "step": base_step,
                    "pt_pretrain_steps": prev_pt_steps,
                    "sft_step": len(sft_train_steps),
                    "sft_mode": ACTIVE_MODE,
                    "chat_format": "chatml",
                    "lang": "pt-BR+en",
                    "val_loss": sft_val_pt_losses[-1],
                    "en_val_loss": sft_val_en_losses[-1],
                },
            )
except KeyboardInterrupt:
    print(f"\n⏸️ Fase 2 interrompida no step {step}. Salvando o modelo atual!")

# %%
# ==========================================================
# 7. MERGE (SE LORA), SALVAMENTO FINAL E GRÁFICO BILÍNGUE
# ==========================================================
gpt.eval()
gpt.use_grad_ckpt = False
del opt_sft, scaler_sft
gc.collect()
if device.type == "cuda":
    torch.cuda.empty_cache()

if ACTIVE_MODE == "lora":
    gpt = fundir_lora(gpt).to(device)

salvar_bf16(
    gpt,
    PT_SFT_OUT_PATH,
    {
        "step": base_step,
        "pt_pretrain_steps": prev_pt_steps,
        "sft_step": len(sft_train_steps),
        "sft_mode": ACTIVE_MODE,
        "chat_format": "chatml",
        "lang": "pt-BR+en",
        "val_loss": sft_val_pt_losses[-1],
        "en_val_loss": sft_val_en_losses[-1],
    },
)
upload_modal(PT_SFT_OUT_PATH)

if device.type == "cuda":
    gpt = gpt.to(dtype=amp_dtype)
    gpt.lm_head.weight = gpt.token_emb.weight

fig, axes = plt.subplots(1, 2 if pt_train_steps else 1, figsize=(13 if pt_train_steps else 7.5, 4.5))
if pt_train_steps:
    axes[0].plot(pt_train_steps, pt_train_losses, label="Train (70% PT / 30% EN)", alpha=0.7)
    axes[0].plot(pt_val_steps, pt_val_losses, "ro--", label="Val PT-BR")
    axes[0].plot(pt_val_steps, en_val_losses, "gs--", label="Val EN (replay)")
    axes[0].set_title("Fase 1: Mini Pré-treino Bilíngue")
    axes[0].set_xlabel("Steps"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(True)
    ax_sft = axes[1]
else:
    ax_sft = axes

ax_sft.plot(sft_train_steps, sft_train_losses, label="SFT Train (PT+EN)", alpha=0.7)
ax_sft.plot(sft_val_steps, sft_val_pt_losses, "ro--", label="SFT Val PT-BR")
ax_sft.plot(sft_val_steps, sft_val_en_losses, "gs--", label="SFT Val EN")
ax_sft.set_title("Fase 2: SFT Bilíngue Multi-Turno")
ax_sft.set_xlabel("Steps"); ax_sft.set_ylabel("Loss (Assistant-Only)")
ax_sft.legend(); ax_sft.grid(True)
plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
plt.show()

# %%
# ==========================================================
# 8. COMPARAÇÃO ANTES vs DEPOIS + TESTE MULTI-TURNO + CHAT
# ==========================================================
print("\n" + "=" * 70)
print("🇧🇷 COMPARAÇÃO: W.A.R. BASE (EN) vs W.A.R. BILÍNGUE (PT-BR + EN)")
print("=" * 70)
for p in TEST_PROMPTS_PT:
    depois = gerar_resposta(gpt, p, modo="chatml", max_tokens=120, temperature=0.25)
    print(f"\nPergunta: {p}")
    print(f"  [ANTES]:  {respostas_antes[p]}")
    print(f"  [DEPOIS]: {depois}")

print("\n🧪 Teste Multi-Turno 1 (PT-BR + identidade no Turno 3):")
mt_pt = [{"role": "system", "content": SYSTEM_PROMPT_PT}]
for q in ["Qual é a capital do Japão?", "E qual é a do Brasil?", "Quem é você?"]:
    mt_pt.append({"role": "user", "content": q})
    r = gerar_resposta(gpt, mt_pt, modo="chatml", max_tokens=80, temperature=0.25)
    mt_pt.append({"role": "assistant", "content": r})
    print(f"  Você: {q}\n  W.A.R.: {r}")

print("\n🧪 Teste Multi-Turno 2 (Troca de idioma EN -> PT -> EN):")
mt_bi = [{"role": "system", "content": SYSTEM_PROMPT_EN}]
for q in ["What is the capital of France?", "E qual é a capital do Japão?", "Who are you?"]:
    mt_bi.append({"role": "user", "content": q})
    r = gerar_resposta(gpt, mt_bi, modo="chatml", max_tokens=80, temperature=0.25)
    mt_bi.append({"role": "assistant", "content": r})
    print(f"  User: {q}\n  W.A.R.: {r}")

print("\n💬 Chat interativo Bilíngue com o W.A.R. (/reset | /temp <n> | /greedy | /quit):")
historico = [{"role": "system", "content": SYSTEM_PROMPT_PT}]
chat_temp = 0.25
while True:
    try:
        user_msg = input("\nVocê: ").strip()
    except EOFError:
        break
    if not user_msg:
        continue
    if user_msg.lower() in ("/quit", "exit"):
        break
    if user_msg.lower() == "/reset":
        historico = [{"role": "system", "content": SYSTEM_PROMPT_PT}]
        print("🔄 Histórico zerado.")
        continue
    if user_msg.lower() == "/greedy":
        chat_temp = 0.25 if chat_temp == 0.0 else 0.0
        print(f"⚙️ temperature = {chat_temp}")
        continue
    if user_msg.lower().startswith("/temp "):
        chat_temp = float(user_msg.split()[1])
        print(f"⚙️ temperature = {chat_temp}")
        continue
    historico.append({"role": "user", "content": user_msg})
    resp = gerar_resposta(gpt, historico, modo="chatml", max_tokens=160, temperature=chat_temp)
    historico.append({"role": "assistant", "content": resp})
    print(f"W.A.R.: {resp}")
