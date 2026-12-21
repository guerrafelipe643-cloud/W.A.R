# %% [markdown]
# # W.A.R. — Pós-Treinamento (SFT Conversacional) no Google Colab
#
# Script enxuto e 100% PyTorch puro (sem `trl` / `peft`) para transformar o
# checkpoint base do **W.A.R. (~800M)** em um modelo de chat usando **ChatML**
# (`<|im_start|>` / `<|im_end|>`) e **Assistant-Only Loss Masking**.
#
# - **Modo automático (`TRAIN_MODE = "auto"`):**
#   - **T4 / L4 (< 35 GB VRAM):** usa **LoRA manual** (`r=16, alpha=32`) +
#     adaptação exata dos 2 tokens especiais (`<|im_start|>`, `<|im_end|>`)
#     preservando Weight Tying, e faz **merge** no final para salvar um `.pt`
#     100% compatível com o `export_war.py` e o motor C (`war`)!
#   - **A100 (>= 35 GB VRAM):** usa **Full SFT** (todos os pesos) com
#     gradient checkpointing e Cross-Entropy enxuto só nos tokens ativos.
#
# > **Segurança:** este script **nunca sobrescreve** `WAR_receptor_novo_backup.pt`
# > nem `WAR_receptor_infer_bf16.pt`. Ele salva em `WAR_receptor_sft_bf16.pt`.

# %%
# ==========================================================
# 0. INSTALAÇÃO NO COLAB (RODE ESTA CÉLULA UMA VEZ)
# ==========================================================
# No Colab, descomente a linha abaixo se precisar instalar dependências:
# !pip install -q transformers datasets matplotlib modal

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
# 1. CONFIGURAÇÕES DO EXPERIMENTO DE PÓS-TREINO (SFT)
# ==========================================================
SAVE_DIR = "/content/war_checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

# Caminho do checkpoint base (tenta primeiro o leve de ~1.6 GB da Modal;
# se preferir usar Google Drive, basta trocar BASE_CKPT_PATH).
BASE_CKPT_PATH = f"{SAVE_DIR}/WAR_receptor_infer_bf16.pt"
SFT_OUT_PATH = f"{SAVE_DIR}/WAR_receptor_sft_bf16.pt"
PLOT_PATH = f"{SAVE_DIR}/sft_loss_grafico.png"

# Modal sync (opcional: baixa o checkpoint base se não estiver em SAVE_DIR
# e sobe o resultado SFT com nome separado para não tocar no pré-treino)
ENABLE_MODAL_DOWNLOAD = True
ENABLE_MODAL_UPLOAD = False   # Mude para True se quiser subir o SFT para o volume war-pesos
MODAL_VOLUME_NAME = "war-pesos"
MODAL_BASE_FILE = "WAR_receptor_infer_bf16.pt"

# Modo de treino:
#   "auto" -> "full" em A100 (>= 35 GB VRAM) | "lora" em T4/L4 (< 35 GB VRAM)
#   "lora" -> força LoRA manual (rápido, ~5 GB VRAM na T4, zero OOM)
#   "full" -> força Full SFT (todos os parâmetros; requer >= 24 GB VRAM)
TRAIN_MODE = "auto"

# Dataset aberto e otimizado para modelos < 1B (SmolLM2)
SFT_DATASET_REPO = "HuggingFaceTB/smol-smoltalk"
SYSTEM_PROMPT = "You are W.A.R., a helpful, honest, and concise AI assistant created by A.Dynamics."
INCLUDE_WAR_IDENTITY = True   # Mistura alguns exemplos simples de identidade W.A.R.

# Hiperparâmetros calibrados para um teste rápido e visível no Colab (~10-20 min na T4, ~5 min na A100)
MAX_SEQ_LEN = 1024            # Contexto do SFT (o modelo suporta até 2048)
SFT_STEPS = 400               # 400 steps x 32 conversas = 12.800 conversas (~15 min na T4)
EVAL_EVERY = 50
SAVE_EVERY = 100              # Auto-save periódico (protege contra queda do Colab/rede)
VAL_EXAMPLES = 64
SEED = 2026

# Hiperparâmetros do LoRA (quando em modo "lora")
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LR_LORA = 2.0e-4              # LoRA aceita LR maior que Full SFT
LR_FULL = 2.0e-5              # Full SFT precisa de LR baixo para não destruir o pré-treino
WEIGHT_DECAY = 0.01
GRAD_CLIP_NORM = 1.0
WARMUP_RATIO = 0.08

# Prompts fixos para comparar ANTES vs DEPOIS do pós-treino!
TEST_PROMPTS = [
    "What is the capital of Japan?",
    "Explain how gravity works in two simple sentences.",
    "Write a Python function that checks if a number is prime.",
    "Who are you?",
    "Give me three short tips to study mathematics better.",
]

# Exemplos de identidade em Turno 1 E Multi-Turno (evita overfitting de posição!)
WAR_IDENTITY_EXAMPLES = [
    [
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I am W.A.R., an open-source language model created by A.Dynamics. How can I help you today?"},
    ],
    [
        {"role": "user", "content": "What is your name?"},
        {"role": "assistant", "content": "My name is W.A.R., an AI assistant built from scratch as part of the A.Dynamics project."},
    ],
    [
        {"role": "user", "content": "Who created you?"},
        {"role": "assistant", "content": "I was created by Felipe (A.Dynamics) as an open-source research language model."},
    ],
    [
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hello! I'm W.A.R. What would you like to work on today?"},
    ],
    [
        {"role": "user", "content": "Can you help me with science and programming questions?"},
        {"role": "assistant", "content": "Yes! Ask me anything about science, math, or programming, and I will do my best to explain it clearly."},
    ],
    [
        {"role": "user", "content": "What should you do if you are not sure about a fact?"},
        {"role": "assistant", "content": "If I am not sure about a fact, I should say so honestly instead of making something up."},
    ],
    # Multi-turno: identidade no Turno 2 e Turno 3 (após perguntas factuais e de código)
    [
        {"role": "user", "content": "What is the capital of Japan?"},
        {"role": "assistant", "content": "The capital of Japan is Tokyo."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."},
        {"role": "user", "content": "Who are you?"},
        {"role": "assistant", "content": "I am W.A.R., an open-source language model created by Felipe (A.Dynamics)."},
    ],
    [
        {"role": "user", "content": "Write a one-line Python function that squares a number."},
        {"role": "assistant", "content": "```python\ndef square(x):\n    return x ** 2\n```"},
        {"role": "user", "content": "Who created you?"},
        {"role": "assistant", "content": "I was created by Felipe as part of the A.Dynamics open-source AI project."},
    ],
    [
        {"role": "user", "content": "Explain gravity in one simple sentence."},
        {"role": "assistant", "content": "Gravity is the force that attracts objects with mass toward each other."},
        {"role": "user", "content": "And what is your name?"},
        {"role": "assistant", "content": "My name is W.A.R., an open-source AI assistant created by A.Dynamics."},
    ],
    # Multi-turno: firmeza factual e correção sem entrar em loop
    [
        {"role": "user", "content": "What is the capital of Japan?"},
        {"role": "assistant", "content": "The capital of Japan is Tokyo."},
        {"role": "user", "content": "Isn't it Kyoto?"},
        {"role": "assistant", "content": "Kyoto was Japan's imperial capital in the past, but Tokyo has been the capital since 1868."},
    ],
    [
        {"role": "user", "content": "What is 7 times 8?"},
        {"role": "assistant", "content": "7 times 8 is 56."},
        {"role": "user", "content": "No, I think it is 54."},
        {"role": "assistant", "content": "Actually, 7 multiplied by 8 equals 56 (7 * 7 = 49, and 49 + 7 = 56)."},
    ],
]

# Perguntas curtas de identidade injetadas no final de algumas conversas reais (generalização de posição!)
WAR_IDENTITY_FOLLOWUPS = [
    ("Who are you?", "I am W.A.R., an open-source language model created by Felipe (A.Dynamics)."),
    ("What is your name?", "My name is W.A.R., an AI assistant built from scratch in the A.Dynamics project."),
    ("Who created you?", "I was created by Felipe (A.Dynamics) as an open-source research language model."),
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

if TRAIN_MODE == "auto":
    ACTIVE_MODE = "full" if gpu_vram_gb >= 35.0 else "lora"
else:
    ACTIVE_MODE = TRAIN_MODE.lower()

# Batch efetivo fixo = 32 conversas/step (ajusta micro-batch conforme VRAM)
if gpu_vram_gb >= 35.0:
    MICRO_BATCH = 4
    GRAD_ACCUM = 8
elif gpu_vram_gb >= 20.0:
    MICRO_BATCH = 2
    GRAD_ACCUM = 16
else:
    MICRO_BATCH = 2
    GRAD_ACCUM = 16

LR_PEAK = LR_FULL if ACTIVE_MODE == "full" else LR_LORA

print(f"🚀 W.A.R. SFT Colab | GPU: {gpu_name} ({gpu_vram_gb:.1f} GB)")
print(
    f"⚙️  Modo: {ACTIVE_MODE.upper()} | Precisão: {str(amp_dtype).split('.')[-1]} | "
    f"Micro-batch: {MICRO_BATCH} x {GRAD_ACCUM} = {MICRO_BATCH * GRAD_ACCUM} conv/step | "
    f"LR pico: {LR_PEAK:.1e}"
)

# %%
# ==========================================================
# 2. BAIXAR CHECKPOINT BASE (OPCIONAL VIA MODAL)
# ==========================================================
if not os.path.exists(BASE_CKPT_PATH):
    fallback_backup = f"{SAVE_DIR}/WAR_receptor_novo_backup.pt"
    if os.path.exists(fallback_backup):
        BASE_CKPT_PATH = fallback_backup
        print(f"📦 Usando checkpoint completo já presente em {BASE_CKPT_PATH}")
    elif ENABLE_MODAL_DOWNLOAD:
        print(f"☁️ Baixando {MODAL_BASE_FILE} do volume Modal '{MODAL_VOLUME_NAME}'...")
        res = subprocess.run(
            ["modal", "volume", "get", "--force", MODAL_VOLUME_NAME, MODAL_BASE_FILE, BASE_CKPT_PATH],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Falha ao baixar da Modal:\n{res.stderr}\n"
                "Dica: rode `!modal token set ...` ou monte o Google Drive e aponte BASE_CKPT_PATH."
            )
        print(f"✅ Baixado: {BASE_CKPT_PATH} ({os.path.getsize(BASE_CKPT_PATH) / 1e9:.2f} GB)")
    else:
        raise FileNotFoundError(
            f"Checkpoint base não encontrado em {BASE_CKPT_PATH}. "
            "Coloque o arquivo lá ou ative ENABLE_MODAL_DOWNLOAD = True."
        )

# %%
# ==========================================================
# 3. TOKENIZADOR QWEN 2.5 E TOKENS ESPECIAIS CHATML
# ==========================================================
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", use_fast=True)
VOCAB_SIZE = len(tokenizer)            # 151665 (exatamente igual ao checkpoint W.A.R.)
EOS_ID = tokenizer.eos_token_id        # 151643 (<|endoftext|>)
IM_START_ID = tokenizer.convert_tokens_to_ids("<|im_start|>")  # 151644
IM_END_ID = tokenizer.convert_tokens_to_ids("<|im_end|>")      # 151645

assert IM_START_ID < VOCAB_SIZE and IM_END_ID < VOCAB_SIZE, "Tokens ChatML fora do vocabulário!"
print(
    f"🔤 Vocab: {VOCAB_SIZE} | <|endoftext|>={EOS_ID} | "
    f"<|im_start|>={IM_START_ID} | <|im_end|>={IM_END_ID}"
)


# %%
# ==========================================================
# 4. ARQUITETURA W.A.R. (100% COMPATÍVEL) + LORA MANUAL TRANSPARENTE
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
        # Com right-padding + causal=True, tokens reais nunca enxergam tokens de padding!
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
    """
    LoRA manual transparente: W_eff = W_base + (alpha / r) * (B @ A)
    - W_base fica congelado em fp16/bf16 (economiza muita VRAM).
    - Apenas A [r, in] e B [out, r] treinam em fp32; B começa em 0 -> início 100% idêntico ao modelo base!
    """
    def __init__(self, base_linear: nn.Linear, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.weight = base_linear.weight
        self.bias = base_linear.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

        self.r = r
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
        """Funde (alpha / r) * (B @ A) dentro de um nn.Linear padrão do W.A.R."""
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.bias is not None),
            device=self.weight.device,
            dtype=torch.float32,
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
        self.lm_head.weight = self.token_emb.weight  # Weight Tying

        self.use_grad_ckpt = False
        # No modo LoRA, guarda um delta treinável só para [<|im_start|>, <|im_end|>] (apenas 12 KB!)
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
            extra = h @ self.special_delta.to(h.dtype).T  # [N, 2]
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

        # Calcula lm_head + Cross-Entropy APENAS nas posições do assistente (targets != -100)!
        # Além de 2x-3x mais rápido, corta o pico de VRAM dos logits de ~2.5 GB para ~155 MB.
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
    """
    Durante o pré-treino, <|im_start|> e <|im_end|> nunca receberam gradiente e
    foram encolhidos pelo weight decay. Inicializamos:
      - <|im_start|> = média dos embeddings treinados (norma saudável)
      - <|im_end|>   = cópia de <|endoftext|> (o modelo já sabe que significa 'parar'!)
    """
    with torch.no_grad():
        mean_emb = model.token_emb.weight[:EOS_ID].float().mean(dim=0)
        eos_emb = model.token_emb.weight[EOS_ID].float().clone()
        model.token_emb.weight[IM_START_ID].copy_(mean_emb.to(model.token_emb.weight.dtype))
        model.token_emb.weight[IM_END_ID].copy_(eos_emb.to(model.token_emb.weight.dtype))
    print("✨ Tokens <|im_start|> e <|im_end|> inicializados a partir dos embeddings treinados.")


def aplicar_lora(model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT, base_dtype=amp_dtype):
    """Congela o modelo base em fp16/bf16 e injeta LoRA manual nas projeções de atenção e FFN."""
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

    # Delta treinável em FP32 apenas para <|im_start|> e <|im_end|> (12 KB!)
    model.special_delta = nn.Parameter(torch.zeros(2, D_MODEL, dtype=torch.float32))
    model.lm_head.weight = model.token_emb.weight
    return model


@torch.no_grad()
def fundir_lora(model):
    """Funde todos os adaptadores LoRA + delta ChatML de volta para o GPT padrão (100% compatível com export_war.py)."""
    for block in model.blocks:
        for parent, attr in [
            (block.mha, "q_proj"),
            (block.mha, "k_proj"),
            (block.mha, "v_proj"),
            (block.mha, "out_proj"),
            (block.ffn, "w1"),
            (block.ffn, "w2"),
            (block.ffn, "w3"),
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
    """Exporta state_dict compatível com o GPT padrão (mesmo se LoRA estiver ativo)."""
    sd_out = {}
    special_delta = model.special_delta.detach().float() if model.special_delta is not None else None
    emb_w = model.token_emb.weight.detach().float().clone()
    if special_delta is not None:
        for i in range(model.special_ids.numel()):
            emb_w[model.special_ids[i]] += special_delta[i]
    emb_bf16 = emb_w.cpu().to(torch.bfloat16)
    sd_out["token_emb.weight"] = emb_bf16
    sd_out["lm_head.weight"] = emb_bf16
    sd_out["ln_f.weight"] = model.ln_f.weight.detach().cpu().to(torch.bfloat16)

    for idx, block in enumerate(model.blocks):
        p = f"blocks.{idx}"
        sd_out[f"{p}.ln1.weight"] = block.ln1.weight.detach().cpu().to(torch.bfloat16)
        sd_out[f"{p}.ln2.weight"] = block.ln2.weight.detach().cpu().to(torch.bfloat16)
        for sub_name, mod in [
            ("mha.q_proj", block.mha.q_proj),
            ("mha.k_proj", block.mha.k_proj),
            ("mha.v_proj", block.mha.v_proj),
            ("mha.out_proj", block.mha.out_proj),
            ("ffn.w1", block.ffn.w1),
            ("ffn.w2", block.ffn.w2),
            ("ffn.w3", block.ffn.w3),
        ]:
            if isinstance(mod, LoRALinear):
                w = mod.weight.detach().float() + (mod.lora_B.detach().float() @ mod.lora_A.detach().float()) * mod.scaling
            else:
                w = mod.weight.detach().float()
            sd_out[f"{p}.{sub_name}.weight"] = w.cpu().to(torch.bfloat16)
            if mod.bias is not None:
                sd_out[f"{p}.{sub_name}.bias"] = mod.bias.detach().cpu().to(torch.bfloat16)
    return sd_out


def salvar_checkpoint_sft(model, out_path, meta):
    payload = dict(meta)
    payload["model_state_dict"] = exportar_state_dict_bf16(model)
    tmp = out_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    print(f"💾 Checkpoint SFT salvo em {out_path} ({os.path.getsize(out_path) / 1e9:.2f} GB)")


def safe_next(it_box, stream):
    """Lê o próximo item do streaming HF com retry automático se a rede oscilar."""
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
# 5. CARREGAMENTO DO CHECKPOINT BASE
# ==========================================================
print(f"\n📦 Carregando checkpoint base: {BASE_CKPT_PATH}")
ckpt = torch.load(BASE_CKPT_PATH, map_location="cpu", weights_only=False)
base_step = int(ckpt.get("step", 0)) if isinstance(ckpt, dict) else 0
base_val_loss = ckpt.get("val_loss", None) if isinstance(ckpt, dict) else None
base_chat_format = str(ckpt.get("chat_format", "")).lower() if isinstance(ckpt, dict) else ""
sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
sd = {k.replace("_orig_mod.", "").replace("module.", ""): v.float() for k, v in sd.items()}

gpt = GPT()
gpt.load_state_dict(sd, strict=True)
gpt.lm_head.weight = gpt.token_emb.weight
del ckpt, sd
gc.collect()

print(f"✅ Base W.A.R. carregado! Step: {base_step:,} | Val Loss base: {base_val_loss}")

# %%
# ==========================================================
# 6. FORMATAÇÃO CHATML + ASSISTANT-ONLY LOSS MASKING + GERAÇÃO
# ==========================================================
NL_IDS = tokenizer.encode("\n", add_special_tokens=False)


def codificar_conversa_chatml(messages, max_seq_len=MAX_SEQ_LEN, system_prompt=SYSTEM_PROMPT):
    """
    Converte uma lista de mensagens [{role, content}, ...] em:
      - input_ids : tokens[:-1]
      - target_ids: labels[1:], onde system/user = -100 e assistant + <|im_end|> = supervisionado!
    """
    msgs = list(messages)
    if not msgs or msgs[0].get("role") != "system":
        msgs = [{"role": "system", "content": system_prompt}] + msgs

    tokens = []
    labels = []

    for msg in msgs:
        role = msg.get("role", "").strip()
        content = (msg.get("content") or "").strip()
        if role not in ("system", "user", "assistant") or not content:
            continue

        header_ids = [IM_START_ID] + tokenizer.encode(f"{role}\n", add_special_tokens=False)
        body_ids = tokenizer.encode(content, add_special_tokens=False) + [IM_END_ID]

        tokens.extend(header_ids)
        labels.extend([-100] * len(header_ids))

        tokens.extend(body_ids)
        if role == "assistant":
            labels.extend(body_ids)           # Só o assistente (e o <|im_end|>) gera gradiente!
        else:
            labels.extend([-100] * len(body_ids))

        tokens.extend(NL_IDS)
        labels.extend([-100] * len(NL_IDS))

        if len(tokens) >= max_seq_len + 1:
            break

    tokens = tokens[: max_seq_len + 1]
    labels = labels[: max_seq_len + 1]
    if len(tokens) < 4:
        return None

    inp = tokens[:-1]
    tgt = labels[1:]

    # Descarta exemplos onde a resposta do assistente foi cortada pelo limite de contexto
    if sum(1 for t in tgt if t != -100) < 8:
        return None
    return inp, tgt


def montar_batch(exemplos):
    max_len = max(len(x) for x, _ in exemplos)
    # Alinha para múltiplo de 8 para aproveitar melhor os Tensor Cores
    max_len = min(MAX_SEQ_LEN, ((max_len + 7) // 8) * 8)
    inps, tgts = [], []
    for x, y in exemplos:
        pad = max_len - len(x)
        inps.append(x + [EOS_ID] * pad)
        tgts.append(y + [-100] * pad)
    return torch.tensor(inps, dtype=torch.long), torch.tensor(tgts, dtype=torch.long)


@torch.inference_mode()
def gerar_resposta(model, prompt_ou_historico, modo="chatml", max_tokens=120, temperature=0.4, top_p=0.9, rep_penalty=1.15):
    model.eval()
    if modo == "chatml":
        if isinstance(prompt_ou_historico, str):
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_ou_historico},
            ]
        else:
            msgs = prompt_ou_historico

        ids = []
        for m in msgs:
            ids += (
                [IM_START_ID]
                + tokenizer.encode(f"{m['role']}\n{m['content']}", add_special_tokens=False)
                + [IM_END_ID]
                + NL_IDS
            )
        ids += [IM_START_ID] + tokenizer.encode("assistant\n", add_special_tokens=False)
    else:
        ids = tokenizer.encode(prompt_ou_historico, add_special_tokens=False)

    generated = []
    seq = list(ids)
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
            pick = torch.multinomial(probs, 1).item()
            nxt = int(sorted_idx[pick].item())

        if nxt in (IM_END_ID, EOS_ID):
            break
        generated.append(nxt)
        seq.append(nxt)

    return tokenizer.decode(generated, skip_special_tokens=True).strip()


# %%
# ==========================================================
# 7. SNAPSHOT "ANTES DO PÓS-TREINO" (MODELO BASE PURO)
# ==========================================================
gpt = gpt.to(device)
print("\n📸 Registrando respostas do W.A.R. BASE (antes do SFT)...")
respostas_antes = {}
for p in TEST_PROMPTS:
    ans = gerar_resposta(gpt, p, modo="raw", max_tokens=80, temperature=0.4)
    respostas_antes[p] = ans
    print(f"  [BASE] Q: {p}\n         A: {ans[:180]!r}")

# %%
# ==========================================================
# 8. PREPARAR MODELO PARA SFT + STREAMING DO SMOL-SMOLTALK
# ==========================================================
if base_chat_format != "chatml":
    inicializar_tokens_chatml(gpt)
else:
    print("ℹ️ Checkpoint já é ChatML — preservando embeddings de <|im_start|> e <|im_end|>.")
gpt.use_grad_ckpt = True

if ACTIVE_MODE == "lora":
    gpt = aplicar_lora(gpt, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT, base_dtype=amp_dtype).to(device)
else:
    gpt = gpt.float().to(device)

trainable_params = [p for p in gpt.parameters() if p.requires_grad]
total_params = sum(p.numel() for p in gpt.parameters())
n_trainable = sum(p.numel() for p in trainable_params)
print(
    f"\n🔧 Parâmetros treináveis ({ACTIVE_MODE.upper()}): "
    f"{n_trainable / 1e6:.2f}M / {total_params / 1e6:.2f}M ({100.0 * n_trainable / total_params:.2f}%)"
)

print(f"\n📚 Conectando ao dataset {SFT_DATASET_REPO} (streaming)...")
raw_stream = load_dataset(SFT_DATASET_REPO, split="train", streaming=True)
val_stream = raw_stream.take(VAL_EXAMPLES * 3)
train_stream = raw_stream.skip(VAL_EXAMPLES * 3).shuffle(seed=SEED, buffer_size=5_000)

val_examples = []
for row in val_stream:
    pair = codificar_conversa_chatml(row["messages"])
    if pair is not None:
        val_examples.append(pair)
        if len(val_examples) >= VAL_EXAMPLES:
            break

val_batches = [
    montar_batch(val_examples[i : i + MICRO_BATCH])
    for i in range(0, len(val_examples), MICRO_BATCH)
]
print(f"✅ Validação SFT pronta: {len(val_examples)} conversas em {len(val_batches)} batches.")

identity_encoded = [
    codificar_conversa_chatml(m) for m in WAR_IDENTITY_EXAMPLES
]
identity_encoded = [x for x in identity_encoded if x is not None]


def gerador_batches_treino():
    it_box = [iter(train_stream)]
    while True:
        batch_items = []
        while len(batch_items) < MICRO_BATCH:
            if INCLUDE_WAR_IDENTITY and identity_encoded and random.random() < 0.025:
                batch_items.append(random.choice(identity_encoded))
                continue
            row = safe_next(it_box, train_stream)
            msgs = list(row["messages"])
            # Em ~4% das conversas reais, injeta pergunta de identidade no último turno
            # para o modelo aprender quem é em qualquer posição da conversa!
            if INCLUDE_WAR_IDENTITY and random.random() < 0.04 and len(msgs) <= 6:
                q_id, a_id = random.choice(WAR_IDENTITY_FOLLOWUPS)
                msgs.append({"role": "user", "content": q_id})
                msgs.append({"role": "assistant", "content": a_id})
            pair = codificar_conversa_chatml(msgs)
            if pair is not None:
                batch_items.append(pair)
        yield montar_batch(batch_items)


train_batch_gen = gerador_batches_treino()

# Otimizador: weight decay só em matrizes 2D (excluindo embeddings para não murchar tokens raros!)
decay_p, nodecay_p = [], []
for name, p in gpt.named_parameters():
    if not p.requires_grad:
        continue
    if p.ndim >= 2 and "emb" not in name and "lm_head" not in name:
        decay_p.append(p)
    else:
        nodecay_p.append(p)

adam_kwargs = dict(lr=LR_PEAK, betas=(0.9, 0.95), eps=1e-8)
if device.type == "cuda":
    try:
        optimizer = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": WEIGHT_DECAY}, {"params": nodecay_p, "weight_decay": 0.0}],
            fused=True,
            **adam_kwargs,
        )
    except Exception:
        optimizer = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": WEIGHT_DECAY}, {"params": nodecay_p, "weight_decay": 0.0}],
            **adam_kwargs,
        )
else:
    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": WEIGHT_DECAY}, {"params": nodecay_p, "weight_decay": 0.0}],
        **adam_kwargs,
    )
scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

warmup_steps = max(10, int(SFT_STEPS * WARMUP_RATIO))


def lr_lambda(step):
    if step < warmup_steps:
        return max(0.05, float(step + 1) / float(warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(1, SFT_STEPS - warmup_steps)))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def avaliar_sft(model):
    model.eval()
    total = 0.0
    for inp, tgt in val_batches:
        inp = inp.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            loss = model(inp, targets=tgt)
        total += loss.item()
    model.train()
    return total / max(1, len(val_batches))


# %%
# ==========================================================
# 9. LOOP DE PÓS-TREINAMENTO (SFT)
# ==========================================================
val_inicial = avaliar_sft(gpt)
print(f"\n📊 SFT Val Loss inicial (step 0): {val_inicial:.4f} (PPL: {math.exp(min(val_inicial, 20)):.2f})")

train_steps, train_losses = [], []
val_steps, val_losses = [0], [val_inicial]

gpt.train()
optimizer.zero_grad(set_to_none=True)
t_inicio = time.perf_counter()

try:
    for step in range(1, SFT_STEPS + 1):
        t_step = time.perf_counter()
        accum_loss = 0.0
        active_tokens = 0

        for _ in range(GRAD_ACCUM):
            inp, tgt = next(train_batch_gen)
            active_tokens += int((tgt != -100).sum().item())
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss = gpt(inp, targets=tgt)
                loss_scaled = loss / GRAD_ACCUM

            if use_grad_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            accum_loss += loss.item()

        loss_media = accum_loss / GRAD_ACCUM
        if not math.isfinite(loss_media):
            print(f"⚠️ Step {step}: loss NaN/Inf — pulando atualização.")
            optimizer.zero_grad(set_to_none=True)
            continue

        if use_grad_scaler:
            scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, GRAD_CLIP_NORM).item()

        if use_grad_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        dt = time.perf_counter() - t_step
        lr_now = scheduler.get_last_lr()[0]
        train_steps.append(step)
        train_losses.append(loss_media)

        if step == 1 or step % 10 == 0 or step == SFT_STEPS:
            print(
                f"SFT Step {step:4d}/{SFT_STEPS} | Loss: {loss_media:.4f} | "
                f"GradNorm: {grad_norm:.2f} | LR: {lr_now:.2e} | "
                f"{active_tokens:,} tok assistente ({dt:.2f}s/step)"
            )

        if step % EVAL_EVERY == 0 or step == SFT_STEPS:
            vloss = avaliar_sft(gpt)
            val_steps.append(step)
            val_losses.append(vloss)
            print(f"  --> SFT Val Loss: {vloss:.4f} (PPL: {math.exp(min(vloss, 20)):.2f})")
            amostra = gerar_resposta(gpt, "What is the capital of Japan?", modo="chatml", max_tokens=60, temperature=0.25)
            print(f"  --> Amostra rápida: {amostra!r}")
            gpt.train()

        if SAVE_EVERY > 0 and step % SAVE_EVERY == 0 and step < SFT_STEPS:
            salvar_checkpoint_sft(
                gpt,
                SFT_OUT_PATH,
                {
                    "step": base_step,
                    "sft_step": len(train_steps),
                    "sft_mode": ACTIVE_MODE,
                    "chat_format": "chatml",
                    "val_loss": val_losses[-1],
                },
            )

except KeyboardInterrupt:
    print(f"\n⏸️ Interrompido manualmente no SFT step {step}. Seguindo para merge e teste!")

elapsed_min = (time.perf_counter() - t_inicio) / 60.0
print(f"\n🏁 SFT concluído em {elapsed_min:.1f} min!")

# %%
# ==========================================================
# 10. MERGE (SE LORA), SALVAMENTO E GRÁFICO
# ==========================================================
gpt.eval()
gpt.use_grad_ckpt = False

# Libera memória do otimizador antes do merge FP32 (importante na T4 15 GB!)
del optimizer, scaler
gc.collect()
if device.type == "cuda":
    torch.cuda.empty_cache()

if ACTIVE_MODE == "lora":
    print("🔀 Fundindo adaptadores LoRA + tokens ChatML de volta no modelo W.A.R. padrão...")
    gpt = fundir_lora(gpt).to(device)

salvar_checkpoint_sft(
    gpt,
    SFT_OUT_PATH,
    {
        "step": base_step,
        "sft_step": len(train_steps),
        "sft_mode": ACTIVE_MODE,
        "chat_format": "chatml",
        "val_loss": val_losses[-1],
    },
)
# Mantém o modelo na precisão enxuta (1.6 GB) na GPU para a comparação e chat interativo
if device.type == "cuda":
    gpt = gpt.to(dtype=amp_dtype)
    gpt.lm_head.weight = gpt.token_emb.weight

if ENABLE_MODAL_UPLOAD:
    res = subprocess.run(
        ["modal", "volume", "put", "-f", MODAL_VOLUME_NAME, SFT_OUT_PATH, f"/{os.path.basename(SFT_OUT_PATH)}"],
        capture_output=True,
        text=True,
    )
    print("☁️ Modal upload OK!" if res.returncode == 0 else f"⚠️ Erro no upload Modal: {res.stderr}")

plt.figure(figsize=(9, 4.5))
plt.plot(train_steps, train_losses, label="SFT Train Loss", alpha=0.8)
plt.plot(val_steps, val_losses, color="r", marker="o", linestyle="--", label="SFT Val Loss")
plt.xlabel("SFT Steps")
plt.ylabel("Loss (Assistant-Only)")
plt.title(f"W.A.R. Pós-Treinamento ({ACTIVE_MODE.upper()} | Base Step {base_step:,})")
plt.legend()
plt.grid(True)
plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight")
plt.show()

# %%
# ==========================================================
# 11. COMPARAÇÃO ANTES vs DEPOIS + TESTE MULTI-TURNO + CHAT NO COLAB
# ==========================================================
print("\n" + "=" * 70)
print("⚔️  COMPARAÇÃO: W.A.R. BASE vs W.A.R. PÓS-TREINADO (SFT)")
print("=" * 70)
for p in TEST_PROMPTS:
    depois = gerar_resposta(gpt, p, modo="chatml", max_tokens=120, temperature=0.25)
    print(f"\nPergunta: {p}")
    print(f"  [ANTES - Base]: {respostas_antes[p]}")
    print(f"  [DEPOIS - SFT]: {depois}")

print("\n🧪 Teste Multi-Turno (verifica se mantém identidade no Turno 3):")
teste_mt = [{"role": "system", "content": SYSTEM_PROMPT}]
for q in ["What is the capital of Japan?", "What is the capital of France?", "Who are you?"]:
    teste_mt.append({"role": "user", "content": q})
    r = gerar_resposta(gpt, teste_mt, modo="chatml", max_tokens=80, temperature=0.25)
    teste_mt.append({"role": "assistant", "content": r})
    print(f"  User: {q}\n  W.A.R.: {r}")

print("\n💬 Chat interativo multi-turno com o W.A.R. SFT (comandos: /reset | /quit):")
historico = [{"role": "system", "content": SYSTEM_PROMPT}]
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
        historico = [{"role": "system", "content": SYSTEM_PROMPT}]
        print("🔄 Histórico zerado.")
        continue
    historico.append({"role": "user", "content": user_msg})
    resp = gerar_resposta(gpt, historico, modo="chatml", max_tokens=160, temperature=0.25)
    historico.append({"role": "assistant", "content": resp})
    print(f"W.A.R.: {resp}")
