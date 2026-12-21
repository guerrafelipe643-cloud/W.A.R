import gc
import math
import os
import queue
import subprocess
import threading
import time
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from datasets import load_dataset

# Kernel Triton fundido para lm_head + cross_entropy (economiza ~15 GB VRAM e +25-35% tok/s na A100!)
# No Colab, rode antes numa célula: !pip install -q liger-kernel
try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    HAS_LIGER = True
except ImportError:
    LigerFusedLinearCrossEntropyLoss = None
    HAS_LIGER = False

# Evita quedas por timeout curto no streaming da Hugging Face
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

# ==========================================================
# 0. CONFIGURAÇÕES GERAIS (PRÉ-TREINO 15B TOKENS + MODAL)
# ==========================================================
SAVE_DIR = "/content/war_checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

ENABLE_MODAL_SYNC = True
MODAL_VOLUME_NAME = "war-pesos"
DATASET_SEED = 2026

# True  -> FineWeb-Edu (sample-100BT): muito mais denso em ciência, raciocínio e qualidade
# False -> FineWeb clássico (CC-MAIN-2024-10)
USE_FINEWEB_EDU = True

# Escala de treino FIXA em 131,072 tokens/step (8*8 ou 16*4)
# 115,000 steps = 15.07 bilhões de tokens (Chinchilla-optimal para 800M!)
CONTEXT_LENGTH = 2048
PACK_LENGTH = CONTEXT_LENGTH + 1
_gpu_vram_gb = (
    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if torch.cuda.is_available()
    else 0.0
)
# Com Liger Fused CE (sem materializar 10 GB de logits!) em A100 (40/80 GB), dobra micro-batch: 16x4 = 131,072 tok/step!
if HAS_LIGER and _gpu_vram_gb >= 35.0:
    BATCH_SIZE = 16
    GRAD_ACCUM_STEPS = 4
else:
    BATCH_SIZE = 8
    GRAD_ACCUM_STEPS = 8
TOKENS_PER_STEP = BATCH_SIZE * GRAD_ACCUM_STEPS * CONTEXT_LENGTH  # 131,072
NUM_VAL_BATCHES = 10
VAL_SKIP_DOCS = 1000  # Impede data leakage entre validação e treino!

# Plano calibrado para ~120 CUs no pré-treino (~8,600 steps = +1.13B tokens de FineWeb-Edu!)
# reservando ~15-20 CUs no final para o SFT conversacional (e ~2,500 steps de cooldown suave)
TOTAL_STEPS = 43_000         # ~5.64B tokens totais fechando com cooldown perfeito
DECAY_START_STEP = 40_500    # Estável em 1.0e-4 até 40,500; depois 2,500 steps de cosine decay até 43,000!
REWARMUP_STEPS = 0           # Já está quente; entra direto em 1.0e-4 (onde val_loss estava 3.01!)
LR_PEAK = 1.0e-4             # Ponto doce medido nos teus logs (zero overshoot)
LR_MIN = 1.0e-5              # Piso final do cosine decay no step 43,000
GRAD_CLIP_NORM = 1.0
SAVE_EVERY_STEPS = 200
FALLBACK_START_STEP = 33_200

backup_path = f"{SAVE_DIR}/WAR_receptor_novo_backup.pt"
infer_bf16_path = f"{SAVE_DIR}/WAR_receptor_infer_bf16.pt"  # Só pesos (~1.6 GB, baixa 6x mais rápido!)
final_model_path = f"{SAVE_DIR}/WAR_receptor_final.pt"
plot_path = f"{SAVE_DIR}/loss_grafico.png"

upload_thread = None


def subir_para_modal_async(arquivos_pares, esperar_anterior=True):
    """Envia uma lista de (caminho_local, nome_no_volume) em background sem travar a GPU."""
    global upload_thread
    if not ENABLE_MODAL_SYNC:
        return
    if esperar_anterior and upload_thread is not None and upload_thread.is_alive():
        print("⏳ Aguardando upload anterior para a Modal finalizar...")
        upload_thread.join()

    def _worker():
        for caminho_local, nome_no_volume in arquivos_pares:
            t0 = time.time()
            res = subprocess.run(
                ["modal", "volume", "put", "-f", MODAL_VOLUME_NAME, caminho_local, f"/{nome_no_volume}"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                size_gb = os.path.getsize(caminho_local) / (1024 ** 3)
                print(f"☁️ Modal sync OK: {nome_no_volume} ({size_gb:.2f} GB) em {time.time() - t0:.1f}s!")
            else:
                print(f"⚠️ Erro ao enviar {nome_no_volume} para a Modal:\n{res.stderr.strip()}")

    upload_thread = threading.Thread(target=_worker, daemon=False)
    upload_thread.start()


print("🚀 Preparando treino W.A.R. 15B (WSD + A100 Turbo) no Colab...")
print(
    f"⚡ Liger Fused CE: {'ATIVO' if HAS_LIGER else 'inativo (rode !pip install -q liger-kernel)'} | "
    f"Micro-batch: {BATCH_SIZE} x {GRAD_ACCUM_STEPS} = {TOKENS_PER_STEP:,} tok/step"
)
print("👀 Arquivos em", SAVE_DIR, ":", os.listdir(SAVE_DIR))

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# ==========================================================
# 1. TOKENIZADOR QWEN 2.5
# ==========================================================
print("\nCarregando Tokenizador...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", use_fast=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

vocab_size = len(tokenizer)
eos_token_id = tokenizer.eos_token_id
print(f"Tokenizador: {tokenizer.name_or_path} | Vocab: {vocab_size} | EOS: {eos_token_id}")

# ==========================================================
# 2. DATASET EM STREAMING COM ESTADO EXATO E SEM DATA LEAKAGE
# ==========================================================
if USE_FINEWEB_EDU:
    DATASET_REPO = "HuggingFaceFW/fineweb-edu"
    DATASET_CONFIG = "sample-100BT"
else:
    DATASET_REPO = "HuggingFaceFW/fineweb"
    DATASET_CONFIG = "CC-MAIN-2024-10"

DATASET_SIGNATURE = f"{DATASET_REPO}|{DATASET_CONFIG}|skip{VAL_SKIP_DOCS}|seed{DATASET_SEED}"

print(f"\nConectando ao {DATASET_REPO} ({DATASET_CONFIG}) em streaming (seed={DATASET_SEED})...")
# .skip(VAL_SKIP_DOCS) garante que os docs de validação NUNCA entrem no treino!
train_dataset = (
    load_dataset(DATASET_REPO, name=DATASET_CONFIG, split="train", streaming=True)
    .skip(VAL_SKIP_DOCS)
    .shuffle(seed=DATASET_SEED, buffer_size=10_000)
)
val_dataset = (
    load_dataset(DATASET_REPO, name=DATASET_CONFIG, split="train", streaming=True)
    .take(VAL_SKIP_DOCS)
)


class StatefulBatchLoader:
    def __init__(self, dataset, tok, batch_size, pack_length, signature, seed=DATASET_SEED, allow_set_epoch=True):
        self.dataset = dataset
        self.tok = tok
        self.batch_size = batch_size
        self.pack_length = pack_length
        self.signature = signature
        self.seed = seed
        self.allow_set_epoch = allow_set_epoch
        self.epoch = 0
        self.docs_seen = 0
        self.buffer = []
        self._iterator = None

    def _ensure_iterator(self):
        if self._iterator is None:
            self._iterator = iter(self.dataset)

    def __next__(self):
        self._ensure_iterator()
        batch = []
        while len(batch) < self.batch_size:
            while len(self.buffer) < self.pack_length:
                try:
                    example = next(self._iterator)
                except StopIteration:
                    self.epoch += 1
                    if self.allow_set_epoch and hasattr(self.dataset, "set_epoch"):
                        self.dataset.set_epoch(self.epoch)
                    self._iterator = iter(self.dataset)
                    example = next(self._iterator)

                self.docs_seen += 1
                texto = example.get("text", "")
                if not texto or len(texto.strip()) < 100:
                    continue

                ids = self.tok.encode(texto, add_special_tokens=False)
                ids.append(self.tok.eos_token_id)
                self.buffer.extend(ids)

            seq = self.buffer[: self.pack_length]
            self.buffer = self.buffer[self.pack_length :]
            batch.append(seq)

        return torch.tensor(batch, dtype=torch.long)

    def state_dict(self):
        return {
            "signature": self.signature,
            "dataset_state": self.dataset.state_dict(),
            "buffer": list(self.buffer),
            "epoch": self.epoch,
            "docs_seen": self.docs_seen,
            "seed": self.seed,
        }

    def load_state_dict(self, state):
        self.docs_seen = int(state.get("docs_seen", 0))
        saved_sig = state.get("signature")
        if saved_sig != self.signature:
            print(
                f"ℹ️ Dataset/pipeline atualizado ({saved_sig} -> {self.signature}). "
                f"Iniciando stream limpo do novo dataset (docs_seen acumulado={self.docs_seen:,})."
            )
            self.epoch = 0
            self.buffer = []
            self._iterator = None
            return

        self.epoch = int(state.get("epoch", 0))
        self.buffer = list(state.get("buffer", []))
        if self.allow_set_epoch and self.epoch > 0 and hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(self.epoch)
        ds_state = state.get("dataset_state")
        if ds_state is not None:
            try:
                self.dataset.load_state_dict(ds_state)
            except Exception as e:
                print(f"⚠️ Não foi possível restaurar cursor do stream ({e}); seguindo do início do shuffle.")
        self._iterator = None


class AsyncBatchPrefetcher:
    """
    Tokeniza e empacota os próximos batches em background (CPU) enquanto a A100 calcula
    o batch atual — zera tempo ocioso de I/O/CPU mantendo state_dict 100% exato!
    """
    def __init__(self, loader, prefetch=4, pin_mem=False):
        self.loader = loader
        self.pin_mem = pin_mem
        self.q = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._error = None
        self.last_state = None
        self._thread = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            while not self._stop.is_set():
                batch = next(self.loader)
                if self.pin_mem:
                    batch = batch.pin_memory()
                snap = self.loader.state_dict()
                while not self._stop.is_set():
                    try:
                        self.q.put((batch, snap), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            self._error = e
            try:
                self.q.put((None, None), timeout=1.0)
            except queue.Full:
                pass

    def __next__(self):
        if self._thread is None:
            self.start()
        batch, snap = self.q.get()
        if batch is None and self._error is not None:
            raise self._error
        self.last_state = snap
        return batch

    def state_dict(self):
        return self.last_state if self.last_state is not None else self.loader.state_dict()

    def stop(self):
        self._stop.set()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None:
            self._thread.join(timeout=2.0)


train_loader = StatefulBatchLoader(
    train_dataset, tokenizer, BATCH_SIZE, PACK_LENGTH,
    signature=DATASET_SIGNATURE, seed=DATASET_SEED, allow_set_epoch=True,
)
val_loader = StatefulBatchLoader(
    val_dataset, tokenizer, min(BATCH_SIZE, 8), PACK_LENGTH,
    signature=DATASET_SIGNATURE, seed=DATASET_SEED, allow_set_epoch=False,
)

print(f"Carregando {NUM_VAL_BATCHES} batches fixos de validação em memória...")
val_batches_fixos = [next(val_loader) for _ in range(NUM_VAL_BATCHES)]
print(f"✅ Validação pronta ({len(val_batches_fixos)} batches de {min(BATCH_SIZE, 8)}x{CONTEXT_LENGTH} tokens, zero leakage!).")

# ==========================================================
# 3. CONFIGURAR DISPOSITIVO
# ==========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_bf16 = torch.cuda.is_bf16_supported() if device.type == "cuda" else False
gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
print(f"\nDispositivo: {device} ({gpu_name}) | BF16 habilitado: {use_bf16}")

# ==========================================================
# 4. ARQUITETURA DO MODELO WAR (100% COMPATÍVEL COM CHECKPOINTS)
# ==========================================================
d_model = 1536
context_length = CONTEXT_LENGTH
n_heads = 12
n_blocks = 20


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RoPE(nn.Module):
    def __init__(self, dim, max_seq_len=8192, base=10000.0):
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
        q_out = (q * cos) + (rotate_half(q) * sin)
        k_out = (k * cos) + (rotate_half(k) * sin)
        return q_out, k_out


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        hidden_dim = 4096
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(self.w1(x) * torch.nn.functional.silu(self.w3(x)))


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm_x * self.weight


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length=8192):
        super().__init__()
        assert d_model % n_heads == 0, "d_model deve ser divisível por n_heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RoPE(self.d_head, max_seq_len=context_length)

    def forward(self, x, is_causal=True):
        B, T, C = x.shape
        Q = self.q_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        Q, K = self.rope(Q, K)
        out = torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().reshape(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.mha = MultiHeadAttention(d_model, n_heads, context_length)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model)

    def forward(self, x, is_causal=True):
        x = x + self.mha(self.ln1(x), is_causal=is_causal)
        x = x + self.ffn(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, d_model, n_heads, n_blocks, vocab_size, context_length):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, context_length) for _ in range(n_blocks)]
        )
        self.init_weights(n_blocks)
        self.lm_head.weight = self.token_emb.weight
        self.fused_ce = LigerFusedLinearCrossEntropyLoss() if HAS_LIGER else None

    @torch.compiler.disable
    def _fused_loss(self, x, targets):
        # Converte o peso para o dtype de x (bf16 sob autocast) preservando gradiente no Weight Tying!
        w = self.lm_head.weight.to(x.dtype)
        return self.fused_ce(w, x.reshape(-1, x.size(-1)), targets.reshape(-1))

    def forward(self, tokens, targets=None):
        x = self.token_emb(tokens)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x[:, [-1], :])
        if self.fused_ce is not None and x.is_cuda:
            return self._fused_loss(x, targets)
        logits = self.lm_head(x)
        return torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.reshape(-1),
        )

    def init_weights(self, n_blocks):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2 * n_blocks)
        for block in self.blocks:
            torch.nn.init.normal_(block.mha.out_proj.weight, mean=0.0, std=residual_std)
            torch.nn.init.normal_(block.ffn.w2.weight, mean=0.0, std=residual_std)


print("Inicializando modelo W.A.R. com RoPE...")
gpt = GPT(d_model, n_heads, n_blocks, vocab_size, context_length).to(device)
n_params = sum(p.numel() for p in gpt.parameters())
print(f"Parâmetros únicos: {n_params / 1e6:.2f}M")

# ==========================================================
# 5. OTIMIZADOR (2 GRUPOS: DECAY SÓ EM 2D) + MIGRAÇÃO SEGURA + WSD
# ==========================================================
# Padrão LLaMA/Qwen: weight_decay=0.1 só em matrizes 2D; 0.0 em RMSNorm e biases!
decay_params = [p for p in gpt.parameters() if p.requires_grad and p.ndim >= 2]
nodecay_params = [p for p in gpt.parameters() if p.requires_grad and p.ndim < 2]
print(
    f"Param groups -> Decay (2D): {sum(p.numel() for p in decay_params)/1e6:.2f}M | "
    f"No-Decay (Norm/Bias): {sum(p.numel() for p in nodecay_params)/1e6:.2f}M"
)

optimizer = torch.optim.AdamW(
    [
        {"params": decay_params, "weight_decay": 0.1},
        {"params": nodecay_params, "weight_decay": 0.0},
    ],
    lr=LR_PEAK,
    betas=(0.9, 0.95),  # Mais responsivo que (0.95, 0.99)
    eps=1e-8,
    fused=(device.type == "cuda"),
)


def carregar_otimizador_compativel(opt, model, opt_state_dict):
    """
    Restaura o estado do AdamW mesmo quando o checkpoint antigo tinha 1 único param_group
    e o otimizador novo tem 2 grupos (decay / no_decay), preservando exp_avg e exp_avg_sq
    e já aplicando os novos betas=(0.9, 0.95) e weight_decay!
    """
    old_groups = opt_state_dict.get("param_groups", [])
    old_lr = float(old_groups[0].get("lr", LR_PEAK)) if old_groups else LR_PEAK

    if len(old_groups) == len(opt.param_groups):
        opt.load_state_dict(opt_state_dict)
    elif len(old_groups) == 1 and len(opt.param_groups) == 2:
        # Mapeia cada parâmetro na ordem original de model.parameters() -> novo índice nos 2 grupos
        all_params = [p for p in model.parameters() if p.requires_grad]
        old_idx_by_pid = {id(p): idx for idx, p in enumerate(all_params)}
        new_ordered_params = [p for g in opt.param_groups for p in g["params"]]

        old_state = opt_state_dict["state"]
        migrated_state = {}
        for new_idx, p in enumerate(new_ordered_params):
            old_idx = old_idx_by_pid[id(p)]
            if old_idx in old_state:
                migrated_state[new_idx] = old_state[old_idx]

        # Constroi param_groups compativeis com os novos hiperparametros
        new_groups_sd = []
        cursor = 0
        for g in opt.param_groups:
            n_p = len(g["params"])
            gd = {k: v for k, v in g.items() if k != "params"}
            gd["params"] = list(range(cursor, cursor + n_p))
            new_groups_sd.append(gd)
            cursor += n_p

        opt.load_state_dict({"state": migrated_state, "param_groups": new_groups_sd})
        print(f"✅ Estado do AdamW migrado (1 -> 2 grupos) preservando {len(migrated_state)} tensores de momento!")
    else:
        raise ValueError(f"Número inesperado de grupos no checkpoint: {len(old_groups)}")

    # Garante aplicação dos novos hiperparâmetros (betas, weight_decay, initial_lr)
    opt.param_groups[0]["weight_decay"] = 0.1
    opt.param_groups[1]["weight_decay"] = 0.0
    for g in opt.param_groups:
        g["betas"] = (0.9, 0.95)
        g["initial_lr"] = LR_PEAK
        g["lr"] = LR_PEAK
    return old_lr


start_step = 0
optimizer_restaurado = False
rewarmup_start_step = None
rewarmup_start_lr = LR_PEAK

if os.path.exists(backup_path):
    print(f"Backup encontrado! Restaurando de: {backup_path}")
    ckpt = torch.load(backup_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        estado_limpo = {
            k.replace("_orig_mod.", "").replace("module.", ""): v.float()
            for k, v in ckpt["model_state_dict"].items()
        }
        gpt.load_state_dict(estado_limpo)
        gpt.lm_head.weight = gpt.token_emb.weight
        start_step = int(ckpt.get("step", FALLBACK_START_STEP))

        saved_opt_kind = ckpt.get("optimizer_kind", "torch_fp32")
        if "optimizer_state_dict" in ckpt and saved_opt_kind == "torch_fp32":
            lr_anterior = carregar_otimizador_compativel(optimizer, gpt, ckpt["optimizer_state_dict"])
            optimizer_restaurado = True
        else:
            lr_anterior = LR_PEAK
            if saved_opt_kind != "torch_fp32":
                print(f"🔄 Checkpoint veio do Kaggle ({saved_opt_kind}): pesos 100% restaurados, iniciando AdamW FP32 limpo!")

        # Se veio do schedule antigo (sem wsd_meta), ativa 1 único re-warmup suave de 500 steps
        wsd_meta = ckpt.get("wsd_meta")
        if isinstance(wsd_meta, dict) and "rewarmup_start_step" in wsd_meta:
            rewarmup_start_step = wsd_meta["rewarmup_start_step"]
            rewarmup_start_lr = float(wsd_meta.get("rewarmup_start_lr", lr_anterior))
        elif start_step > 0:
            rewarmup_start_step = start_step
            rewarmup_start_lr = min(lr_anterior, LR_PEAK)
            print(
                f"🔄 Transição WSD ativada: re-warmup suave de {rewarmup_start_lr:.2e} -> {LR_PEAK:.2e} "
                f"nos steps {start_step:,}..{start_step + REWARMUP_STEPS:,}, depois estável até {DECAY_START_STEP:,}!"
            )

        print(
            f"Modelo restaurado no step {start_step:,} (~{start_step * TOKENS_PER_STEP / 1e9:.2f}B tokens | "
            f"{'com otimizador' if optimizer_restaurado else 'sem otimizador'})."
        )

        if "loader_state_dict" in ckpt:
            train_loader.load_state_dict(ckpt["loader_state_dict"])
    else:
        estado_limpo = {k.replace("_orig_mod.", ""): v for k, v in ckpt.items()}
        gpt.load_state_dict(estado_limpo)
        gpt.lm_head.weight = gpt.token_emb.weight
        start_step = FALLBACK_START_STEP
        rewarmup_start_step = start_step
        rewarmup_start_lr = 4e-5
        print(f"Pesos antigos restaurados no step {start_step:,} (sem otimizador/dataset).")

    del ckpt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
else:
    print(f"⚠️ Nenhum backup encontrado em {backup_path}. Iniciando do zero (step 0).")

for g in optimizer.param_groups:
    g["initial_lr"] = LR_PEAK
    g["lr"] = LR_PEAK


def wsd_lr_lambda(step):
    """
    Warmup-Stable-Decay (WSD — usado no DeepSeek / MiniCPM / OLMo-2):
      - Se iniciou do zero: warmup 0..2000 até 1.0 (LR_PEAK)
      - Se retomou do schedule antigo: re-warmup suave por 500 steps até 1.0 (LR_PEAK)
      - Fase Estável: mantém 1.0 (LR_PEAK) até DECAY_START_STEP (~13.1B tokens)
      - Fase Decay: cosseno suave de LR_PEAK até LR_MIN nos últimos 15k steps (~2B tokens)
    """
    s = max(0, int(step))
    min_ratio = LR_MIN / LR_PEAK

    # Warmup inicial (só se treinando do zero)
    if rewarmup_start_step is None and s < 2000:
        return max(0.05, float(s) / 2000.0)

    # Re-warmup suave único na transição pro WSD (quando REWARMUP_STEPS > 0)
    if rewarmup_start_step is not None and REWARMUP_STEPS > 0 and s < rewarmup_start_step + REWARMUP_STEPS:
        start_ratio = max(min_ratio, min(1.0, rewarmup_start_lr / LR_PEAK))
        frac = float(max(0, s - rewarmup_start_step)) / float(max(1, REWARMUP_STEPS))
        return start_ratio + (1.0 - start_ratio) * frac

    # Fase estável (Stable)
    if s < DECAY_START_STEP:
        return 1.0

    # Fase de decay final (Cosine)
    progress = min(1.0, float(s - DECAY_START_STEP) / float(max(1, TOTAL_STEPS - DECAY_START_STEP)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


scheduler = LambdaLR(
    optimizer,
    wsd_lr_lambda,
    last_epoch=(start_step - 1) if start_step > 0 else -1,
)

gpt = torch.compile(gpt)


@torch.no_grad()
def evaluate(model, val_batches, dev):
    model.eval()
    total_loss = 0.0
    for batch in val_batches:
        batch = batch.to(dev, non_blocking=True)
        inputs, targets = batch[:, :-1], batch[:, 1:]
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            loss = model(inputs, targets=targets)
        total_loss += loss.item()
    model.train()
    return total_loss / max(1, len(val_batches))


def salvar_checkpoint_completo(passo, val_perda=None):
    if upload_thread is not None and upload_thread.is_alive():
        upload_thread.join()

    modelo_limpo = {
        k.replace("_orig_mod.", ""): v.detach().cpu() for k, v in gpt.state_dict().items()
    }
    tokens_vistos = passo * TOKENS_PER_STEP

    # 1. Backup completo (10.5 GB) para retomada exata no Colab
    payload = {
        "step": passo,
        "tokens_seen": tokens_vistos,
        "model_state_dict": modelo_limpo,
        "optimizer_state_dict": optimizer.state_dict(),
        "loader_state_dict": prefetcher.state_dict(),
        "wsd_meta": {
            "rewarmup_start_step": rewarmup_start_step,
            "rewarmup_start_lr": rewarmup_start_lr,
        },
    }
    if val_perda is not None:
        payload["val_loss"] = val_perda

    tmp_full = f"{backup_path}.tmp"
    torch.save(payload, tmp_full)
    os.replace(tmp_full, backup_path)

    # 2. Cópia leve só de pesos em BF16 (~1.6 GB) para baixar rápido no PC / motor C!
    payload_infer = {
        "step": passo,
        "tokens_seen": tokens_vistos,
        "val_loss": val_perda,
        "model_state_dict": {k: v.to(torch.bfloat16) for k, v in modelo_limpo.items()},
    }
    tmp_infer = f"{infer_bf16_path}.tmp"
    torch.save(payload_infer, tmp_infer)
    os.replace(tmp_infer, infer_bf16_path)

    subir_para_modal_async(
        [
            (backup_path, os.path.basename(backup_path)),
            (infer_bf16_path, os.path.basename(infer_bf16_path)),
        ],
        esperar_anterior=False,
    )


# ==========================================================
# 6. LOOP DE TREINAMENTO (COM PROTEÇÃO ANTI-NaN E TELEMETRIA)
# ==========================================================
train_steps, losses = [], []
val_steps, val_losses = [], []
ultimo_val_loss = None
step = start_step
ultimo_step_salvo = start_step

prefetcher = AsyncBatchPrefetcher(train_loader, prefetch=4, pin_mem=(device.type == "cuda"))
prefetcher.start()

print(
    f"\n🚀 Iniciando Treinamento W.A.R. (FineWeb-Edu + WSD): step {start_step + 1:,}/{TOTAL_STEPS:,} "
    f"({start_step * TOKENS_PER_STEP / 1e9:.2f}B -> {TOTAL_STEPS * TOKENS_PER_STEP / 1e9:.2f}B tokens | "
    f"LR pico={LR_PEAK:.1e}, decay {DECAY_START_STEP:,}->{TOTAL_STEPS:,} até {LR_MIN:.1e})!"
)
gpt.train()
optimizer.zero_grad(set_to_none=True)

try:
    for step in range(start_step + 1, TOTAL_STEPS + 1):
        t_step = time.perf_counter()
        accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)

        for _ in range(GRAD_ACCUM_STEPS):
            batch = next(prefetcher).to(device, non_blocking=True)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = gpt(inputs, targets=targets)
                loss_scaled = loss / GRAD_ACCUM_STEPS

            loss_scaled.backward()
            accum_loss_t += loss.detach().float()

        loss_media = (accum_loss_t / GRAD_ACCUM_STEPS).item()
        if not math.isfinite(loss_media):
            print(f"⚠️ Step {step:,}: loss NaN/Inf detectada — pulando atualização para proteger os pesos!")
            optimizer.zero_grad(set_to_none=True)
            continue

        grad_norm = torch.nn.utils.clip_grad_norm_(gpt.parameters(), max_norm=GRAD_CLIP_NORM).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        dt = time.perf_counter() - t_step
        tok_s = TOKENS_PER_STEP / max(dt, 1e-6)
        lr_atual = scheduler.get_last_lr()[0]
        tokens_b = (step * TOKENS_PER_STEP) / 1e9

        train_steps.append(step)
        losses.append(loss_media)
        print(
            f"Step {step:,}/{TOTAL_STEPS:,} ({tokens_b:.2f}B tok) | Loss: {loss_media:.4f} | "
            f"GradNorm: {grad_norm:.2f} | LR: {lr_atual:.2e} | {tok_s:,.0f} tok/s"
        )

        if step % SAVE_EVERY_STEPS == 0:
            val_loss = evaluate(gpt, val_batches_fixos, dev=device)
            ultimo_val_loss = val_loss
            val_steps.append(step)
            val_losses.append(val_loss)
            print(f"--> Validation Loss: {val_loss:.4f} (PPL: {math.exp(min(val_loss, 20)):.2f})")
            salvar_checkpoint_completo(step, val_perda=val_loss)
            ultimo_step_salvo = step
            print(f"--> Backup completo + versão leve BF16 (1.6 GB) enviados para a Modal (Step {step:,})!")

except KeyboardInterrupt:
    print(f"\n⏸️ Interrompido manualmente no step {step:,}. Salvando backup antes de encerrar...")
    if step != ultimo_step_salvo:
        salvar_checkpoint_completo(step, val_perda=ultimo_val_loss)
        ultimo_step_salvo = step
finally:
    prefetcher.stop()

# ==========================================================
# 7. SALVAMENTO FINAL E GRÁFICO
# ==========================================================
print("\nFinalizando backups e salvando gráfico...")
if step != ultimo_step_salvo:
    salvar_checkpoint_completo(step, val_perda=ultimo_val_loss)
if upload_thread is not None and upload_thread.is_alive():
    upload_thread.join()

modelo_final_limpo = {
    k.replace("_orig_mod.", ""): v.detach().cpu().to(torch.bfloat16) for k, v in gpt.state_dict().items()
}
torch.save({"step": step, "tokens_seen": step * TOKENS_PER_STEP, "val_loss": ultimo_val_loss, "model_state_dict": modelo_final_limpo}, final_model_path)

plt.figure(figsize=(10, 5))
plt.plot(train_steps, losses, label="Training Loss")
if val_losses:
    plt.plot(val_steps, val_losses, color="r", marker="o", linestyle="--", label="Validation Loss")
plt.xlabel("Steps")
plt.ylabel("Loss")
plt.title(f"W.A.R. 15B WSD Training ({step:,} steps / {step * TOKENS_PER_STEP / 1e9:.2f}B tokens)")
plt.legend()
plt.grid(True)
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
plt.show()

subir_para_modal_async(
    [
        (final_model_path, os.path.basename(final_model_path)),
        (plot_path, os.path.basename(plot_path)),
    ]
)
if upload_thread is not None and upload_thread.is_alive():
    upload_thread.join()

print("✅ Tudo salvo no SSD do Colab e sincronizado no Volume war-pesos da Modal!")
