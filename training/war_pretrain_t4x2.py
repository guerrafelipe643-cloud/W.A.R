import os

# CRÍTICO: precisa ser setado ANTES do `import torch` para eliminar fragmentação na T4 (economiza ~1.6 GB)!
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import gc
import math
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.checkpoint import checkpoint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from datasets import load_dataset

# AdamW 8-bit economiza 4.8 GB de VRAM (essencial pra caber 800M + T=2048 na T4 de 15 GB!)
# No Kaggle, rode antes: !pip install -q bitsandbytes modal
try:
    import bitsandbytes as bnb
    HAS_BNB = True
except ImportError:
    bnb = None
    HAS_BNB = False

# ==========================================================
# 0. DETECÇÃO DDP (2x T4 via torchrun) OU 1x T4 DIRETO
# ==========================================================
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_DDP = WORLD_SIZE > 1
IS_MAIN = (RANK == 0)

device = torch.device(f"cuda:{LOCAL_RANK}" if torch.cuda.is_available() else "cpu")

if IS_DDP:
    torch.cuda.set_device(LOCAL_RANK)
    try:
        dist.init_process_group(backend="nccl", device_id=device)
    except TypeError:
        dist.init_process_group(backend="nccl")

# ==========================================================
# 1. CONFIGURAÇÕES GERAIS (KAGGLE T4 x2 + MODAL SYNC)
# ==========================================================
# /tmp no Kaggle tem muito mais espaço livre que /kaggle/working (~19.5 GB)
SAVE_DIR = "/tmp/war_checkpoints" if os.path.isdir("/tmp") else "/kaggle/working/war_checkpoints"
PLOT_OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else SAVE_DIR
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(PLOT_OUT_DIR, exist_ok=True)

ENABLE_MODAL_SYNC = True
MODAL_VOLUME_NAME = "war-pesos"
DATASET_SEED = 2026
USE_FINEWEB_EDU = True

# Mantém EXATAMENTE 131,072 tokens/step (100% compatível com o Colab!)
# 2x T4: micro_batch=1 * 2 GPUs * grad_accum=32 * 2048 = 131,072 tok/step (~10.5 GB VRAM/GPU!)
# 1x T4: micro_batch=1 * 1 GPU  * grad_accum=64 * 2048 = 131,072 tok/step
CONTEXT_LENGTH = 2048
PACK_LENGTH = CONTEXT_LENGTH + 1
MICRO_BATCH_SIZE = int(os.environ.get("WAR_MICRO_BATCH", "1"))
TARGET_TOKENS_PER_STEP = 131_072
assert TARGET_TOKENS_PER_STEP % (WORLD_SIZE * MICRO_BATCH_SIZE * CONTEXT_LENGTH) == 0
GRAD_ACCUM_STEPS = TARGET_TOKENS_PER_STEP // (WORLD_SIZE * MICRO_BATCH_SIZE * CONTEXT_LENGTH)
TOKENS_PER_STEP = TARGET_TOKENS_PER_STEP

# Validação: 80 batches x 1 = EXATAMENTE as mesmas 80 sequências (10x8) do Colab (VRAM mínima!)
VAL_BATCH_SIZE = 1
NUM_VAL_BATCHES = 80
VAL_SKIP_DOCS = 1000

# Chunk size da lm_head: 256 tokens = apenas 149 MB de pico (matematicamente exato!)
CE_CHUNK_SIZE = 256

# Schedule WSD (Warmup-Stable-Decay) sincronizado com o Colab (pode ajustar via env na Célula 4!)
TOTAL_STEPS = int(os.environ.get("WAR_TOTAL_STEPS", "43000"))         # ~5.64B tokens totais
DECAY_START_STEP = int(os.environ.get("WAR_DECAY_START", "40500"))    # Estável em 1.0e-4; depois cosine decay
LR_PEAK = float(os.environ.get("WAR_LR_PEAK", "1.0e-4"))
LR_MIN = float(os.environ.get("WAR_LR_MIN", "1.0e-5"))
OPT_RESET_WARMUP = 100       # Micro-warmup suave (100 steps) só quando migrar Colab FP32 -> T4 8-bit
GRAD_CLIP_NORM = 1.0
SAVE_EVERY_STEPS = int(os.environ.get("WAR_SAVE_EVERY", "100"))       # ~30 min na T4 x2
MAX_SESSION_HOURS = float(os.environ.get("WAR_MAX_HOURS", "11.2"))    # Para antes das 12h do Kaggle!
FALLBACK_START_STEP = 34_400

backup_path = f"{SAVE_DIR}/WAR_receptor_novo_backup.pt"
infer_bf16_path = f"{SAVE_DIR}/WAR_receptor_infer_bf16.pt"
plot_path = f"{PLOT_OUT_DIR}/loss_grafico_kaggle.png"

# Precisão: T4 (sm_75) NÃO tem BF16 nativo -> usa FP16 + GradScaler (com RMSNorm e CE em FP32!)
if device.type == "cuda":
    cc_major, cc_minor = torch.cuda.get_device_capability(device)
    gpu_name = torch.cuda.get_device_name(device)
    gpu_vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    use_bf16 = (cc_major >= 8) and torch.cuda.is_bf16_supported()
    use_fp16 = not use_bf16
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    if cc_major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
else:
    cc_major, cc_minor = 0, 0
    gpu_name = "CPU"
    gpu_vram_gb = 0.0
    use_bf16 = False
    use_fp16 = False
    amp_dtype = torch.float32

use_adamw8bit = HAS_BNB and (device.type == "cuda") and (gpu_vram_gb < 24.0)

upload_thread = None


def log(msg):
    if IS_MAIN:
        print(msg, flush=True)


def baixar_backup_modal_se_preciso():
    """No rank 0, baixa o último checkpoint do volume war-pesos se não estiver no disco local."""
    if not IS_MAIN or not ENABLE_MODAL_SYNC or os.path.exists(backup_path):
        return
    log(f"☁️ Baixando último backup do Volume Modal '{MODAL_VOLUME_NAME}'...")
    t0 = time.time()
    res = subprocess.run(
        [sys.executable, "-m", "modal", "volume", "get", "--force", MODAL_VOLUME_NAME, "WAR_receptor_novo_backup.pt", backup_path],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and os.path.exists(backup_path):
        gb = os.path.getsize(backup_path) / (1024 ** 3)
        log(f"✅ Backup baixado da Modal ({gb:.2f} GB) em {time.time() - t0:.1f}s!")
    else:
        log(f"⚠️ Não encontrei WAR_receptor_novo_backup.pt na Modal ({res.stderr.strip()}).")
        log("   Tentando baixar WAR_receptor_infer_bf16.pt (pesos leves)...")
        res2 = subprocess.run(
            [sys.executable, "-m", "modal", "volume", "get", "--force", MODAL_VOLUME_NAME, "WAR_receptor_infer_bf16.pt", backup_path],
            capture_output=True,
            text=True,
        )
        if res2.returncode == 0 and os.path.exists(backup_path):
            gb = os.path.getsize(backup_path) / (1024 ** 3)
            log(f"✅ Pesos BF16 baixados da Modal ({gb:.2f} GB)!")
        else:
            log("⚠️ Nenhum checkpoint encontrado na Modal. Verifique MODAL_TOKEN_ID/MODAL_TOKEN_SECRET!")


def subir_para_modal_async(arquivos_pares, esperar_anterior=True):
    global upload_thread
    if not IS_MAIN or not ENABLE_MODAL_SYNC:
        return
    if esperar_anterior and upload_thread is not None and upload_thread.is_alive():
        log("⏳ Aguardando upload anterior para a Modal finalizar...")
        upload_thread.join()

    def _worker():
        for caminho_local, nome_no_volume in arquivos_pares:
            t0 = time.time()
            res = subprocess.run(
                [sys.executable, "-m", "modal", "volume", "put", "--force", MODAL_VOLUME_NAME, caminho_local, f"/{nome_no_volume}"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                size_gb = os.path.getsize(caminho_local) / (1024 ** 3)
                log(f"☁️ Modal sync OK: {nome_no_volume} ({size_gb:.2f} GB) em {time.time() - t0:.1f}s!")
            else:
                log(f"⚠️ Erro ao enviar {nome_no_volume} para a Modal:\n{res.stderr.strip()}")

    upload_thread = threading.Thread(target=_worker, daemon=False)
    upload_thread.start()


log("=" * 68)
log(f"🚀 W.A.R. 800M — Kaggle T4 Edition | GPUs: {WORLD_SIZE}x {gpu_name} ({gpu_vram_gb:.1f} GB)")
log(
    f"   AMP: {'BF16' if use_bf16 else ('FP16+GradScaler' if use_fp16 else 'FP32')} | "
    f"Otimizador: {'AdamW8bit (bitsandbytes)' if use_adamw8bit else 'AdamW FP32'} | "
    f"GradCheckpointing: ON | Chunked CE: {CE_CHUNK_SIZE}"
)
log(
    f"   Batch global: {WORLD_SIZE} GPUs x {MICRO_BATCH_SIZE} micro x {GRAD_ACCUM_STEPS} accum "
    f"x {CONTEXT_LENGTH} = {TOKENS_PER_STEP:,} tok/step"
)
free_gb = shutil.disk_usage(SAVE_DIR).free / (1024 ** 3)
log(f"   Save dir: {SAVE_DIR} ({free_gb:.1f} GB livres)")
log("=" * 68)

if device.type == "cuda" and gpu_vram_gb < 20.0 and not use_adamw8bit:
    log("⚠️ AVISO: bitsandbytes não encontrado! Em GPU 15 GB (T4), AdamW FP32 pode dar OOM.")
    log("   Rode antes: !pip install -q bitsandbytes")

baixar_backup_modal_se_preciso()
if IS_DDP:
    dist.barrier()

# ==========================================================
# 2. TOKENIZADOR QWEN 2.5
# ==========================================================
log("\nCarregando Tokenizador...")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", use_fast=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id
vocab_size = len(tokenizer)
eos_token_id = tokenizer.eos_token_id
log(f"Tokenizador: {tokenizer.name_or_path} | Vocab: {vocab_size} | EOS: {eos_token_id}")

# ==========================================================
# 3. DATASET EM STREAMING (SHARDING SEM DUPLICAÇÃO EM 2x T4)
# ==========================================================
if USE_FINEWEB_EDU:
    DATASET_REPO = "HuggingFaceFW/fineweb-edu"
    DATASET_CONFIG = "sample-100BT"
else:
    DATASET_REPO = "HuggingFaceFW/fineweb"
    DATASET_CONFIG = "CC-MAIN-2024-10"

DATASET_SIGNATURE = f"{DATASET_REPO}|{DATASET_CONFIG}|skip{VAL_SKIP_DOCS}|seed{DATASET_SEED}"

log(f"\nConectando ao {DATASET_REPO} ({DATASET_CONFIG}) em streaming...")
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
    def __init__(
        self, dataset, tok, batch_size, pack_length, signature,
        seed=DATASET_SEED, allow_set_epoch=True, rank=0, world_size=1,
    ):
        self.dataset = dataset
        self.tok = tok
        self.batch_size = batch_size
        self.pack_length = pack_length
        self.signature = signature
        self.seed = seed
        self.allow_set_epoch = allow_set_epoch
        self.rank = rank
        self.world_size = world_size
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

                doc_idx = self.docs_seen
                self.docs_seen += 1

                # Em 2x T4: GPU 0 pega docs pares, GPU 1 pega docs ímpares (zero duplicação!)
                if self.world_size > 1 and (doc_idx % self.world_size) != self.rank:
                    continue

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
            log(
                f"ℹ️ Dataset/pipeline atualizado ({saved_sig} -> {self.signature}). "
                f"Iniciando stream limpo (docs_seen acumulado={self.docs_seen:,})."
            )
            self.epoch = 0
            self.buffer = []
            self._iterator = None
            return

        self.epoch = int(state.get("epoch", 0))
        self.buffer = list(state.get("buffer", [])) if self.rank == 0 else []
        if self.allow_set_epoch and self.epoch > 0 and hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(self.epoch)
        ds_state = state.get("dataset_state")
        if ds_state is not None:
            try:
                self.dataset.load_state_dict(ds_state)
            except Exception as e:
                log(f"⚠️ Não foi possível restaurar cursor do stream ({e}); seguindo do início.")
        self._iterator = None


class AsyncBatchPrefetcher:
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
    train_dataset, tokenizer, MICRO_BATCH_SIZE, PACK_LENGTH,
    signature=DATASET_SIGNATURE, seed=DATASET_SEED,
    allow_set_epoch=True, rank=RANK, world_size=WORLD_SIZE,
)

# Apenas rank 0 carrega os 40x2 = 80 batches de validação (mesma escala exata do Colab!)
val_batches_fixos = []
if IS_MAIN:
    val_loader = StatefulBatchLoader(
        val_dataset, tokenizer, VAL_BATCH_SIZE, PACK_LENGTH,
        signature=DATASET_SIGNATURE, seed=DATASET_SEED,
        allow_set_epoch=False, rank=0, world_size=1,
    )
    log(f"Carregando {NUM_VAL_BATCHES} batches fixos de validação ({NUM_VAL_BATCHES}x{VAL_BATCH_SIZE} = 80 seqs)...")
    val_batches_fixos = [next(val_loader) for _ in range(NUM_VAL_BATCHES)]
    log("✅ Validação pronta (zero leakage, 100% comparável ao Colab!).")

# ==========================================================
# 4. ARQUITETURA W.A.R. (100% COMPATÍVEL + FP16-SAFE + CHECKPOINTING)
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
        # CRÍTICO EM FP16 (T4): x^2 em float16 dá overflow (>65504) se |x| > 256!
        # Calcular a variância em float32 evita NaN e mantém os pesos 100% compatíveis.
        x_f32 = x.float()
        norm_x = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm_x * self.weight.float()).to(x.dtype)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length=8192):
        super().__init__()
        assert d_model % n_heads == 0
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
        # Na T4 (sm_75), SDPA usa automaticamente Memory-Efficient Attention em FP16!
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


def _ce_chunk_fn(hidden_chunk, target_chunk, weight):
    logits = torch.nn.functional.linear(hidden_chunk, weight).float()
    return torch.nn.functional.cross_entropy(logits, target_chunk, reduction="sum")


class GPT(nn.Module):
    def __init__(self, d_model, n_heads, n_blocks, vocab_size, context_length, use_ckpt=True):
        super().__init__()
        self.use_ckpt = use_ckpt
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, context_length) for _ in range(n_blocks)]
        )
        self.init_weights(n_blocks)
        self.lm_head.weight = self.token_emb.weight

    def forward(self, tokens, targets=None):
        x = self.token_emb(tokens)
        for block in self.blocks:
            if self.use_ckpt and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x[:, [-1], :])

        # Chunked Cross-Entropy exato: calcula logits em fatias de 512 tokens (~0.35 GB VRAM!)
        flat_h = x.reshape(-1, x.size(-1))
        flat_t = targets.reshape(-1)
        n_tokens = flat_t.numel()
        w = self.lm_head.weight.to(flat_h.dtype)
        total_loss = flat_h.new_zeros((), dtype=torch.float32)

        for i in range(0, n_tokens, CE_CHUNK_SIZE):
            h_c = flat_h[i : i + CE_CHUNK_SIZE]
            t_c = flat_t[i : i + CE_CHUNK_SIZE]
            if self.training:
                c_loss = checkpoint(_ce_chunk_fn, h_c, t_c, w, use_reentrant=False)
            else:
                c_loss = _ce_chunk_fn(h_c, t_c, w)
            total_loss = total_loss + c_loss

        return total_loss / n_tokens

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


log("\nInicializando modelo W.A.R. 800M (FP16-safe + Gradient Checkpointing)...")
raw_gpt = GPT(d_model, n_heads, n_blocks, vocab_size, context_length, use_ckpt=True).to(device)
n_params = sum(p.numel() for p in raw_gpt.parameters())
log(f"Parâmetros únicos: {n_params / 1e6:.2f}M")

# ==========================================================
# 5. OTIMIZADOR (AdamW8bit NA T4) + RESTAURAÇÃO + WSD
# ==========================================================
decay_params = [p for p in raw_gpt.parameters() if p.requires_grad and p.ndim >= 2]
nodecay_params = [p for p in raw_gpt.parameters() if p.requires_grad and p.ndim < 2]
param_groups = [
    {"params": decay_params, "weight_decay": 0.1},
    {"params": nodecay_params, "weight_decay": 0.0},
]

if use_adamw8bit:
    optimizer = bnb.optim.AdamW8bit(param_groups, lr=LR_PEAK, betas=(0.9, 0.95), eps=1e-8)
    OPTIMIZER_KIND = "bnb_8bit"
else:
    optimizer = torch.optim.AdamW(
        param_groups, lr=LR_PEAK, betas=(0.9, 0.95), eps=1e-8, fused=(device.type == "cuda")
    )
    OPTIMIZER_KIND = "torch_fp32"

scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

start_step = 0
optimizer_restaurado = False
opt_warmup_start_step = None

if os.path.exists(backup_path):
    log(f"Restaurando checkpoint: {backup_path}")
    ckpt = torch.load(backup_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        estado_limpo = {
            k.replace("_orig_mod.", "").replace("module.", ""): v.float()
            for k, v in ckpt["model_state_dict"].items()
        }
        raw_gpt.load_state_dict(estado_limpo)
        raw_gpt.lm_head.weight = raw_gpt.token_emb.weight
        start_step = int(ckpt.get("step", FALLBACK_START_STEP))

        saved_opt_kind = ckpt.get("optimizer_kind", "torch_fp32")
        if "optimizer_state_dict" in ckpt and saved_opt_kind == OPTIMIZER_KIND:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                optimizer_restaurado = True
                if "scaler_state_dict" in ckpt and use_fp16:
                    scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception as e:
                log(f"⚠️ Não foi possível restaurar estado do otimizador ({e}); iniciando momentos limpos.")
        elif "optimizer_state_dict" in ckpt:
            log(
                f"🔄 Migrando otimizador ({saved_opt_kind} -> {OPTIMIZER_KIND}): "
                f"pesos 100% preservados + micro-warmup suave de {OPT_RESET_WARMUP} steps nos momentos!"
            )

        if not optimizer_restaurado and start_step > 0:
            opt_warmup_start_step = start_step

        if "loader_state_dict" in ckpt:
            train_loader.load_state_dict(ckpt["loader_state_dict"])

        log(
            f"✅ Modelo restaurado no step {start_step:,} (~{start_step * TOKENS_PER_STEP / 1e9:.2f}B tokens | "
            f"{'otimizador restaurado' if optimizer_restaurado else f'micro-warmup {OPT_RESET_WARMUP} steps'})."
        )
    else:
        estado_limpo = {
            k.replace("_orig_mod.", "").replace("module.", ""): v.float() for k, v in ckpt.items()
        }
        raw_gpt.load_state_dict(estado_limpo)
        raw_gpt.lm_head.weight = raw_gpt.token_emb.weight
        start_step = FALLBACK_START_STEP
        opt_warmup_start_step = start_step
        log(f"✅ Pesos restaurados no step {start_step:,}.")

    del ckpt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
else:
    log("⚠️ Nenhum backup encontrado! Iniciando do zero (step 0).")

# Aplica hiperparâmetros atuais no otimizador
optimizer.param_groups[0]["weight_decay"] = 0.1
optimizer.param_groups[1]["weight_decay"] = 0.0
for g in optimizer.param_groups:
    g["betas"] = (0.9, 0.95)
    g["initial_lr"] = LR_PEAK
    g["lr"] = LR_PEAK


def wsd_lr_lambda(step):
    s = max(0, int(step))
    min_ratio = LR_MIN / LR_PEAK

    # Warmup inicial se começando do zero
    if start_step == 0 and s < 2000:
        return max(0.05, float(s) / 2000.0)

    # Micro-warmup suave (100 steps) apenas quando os momentos do otimizador foram resetados
    if opt_warmup_start_step is not None and s < opt_warmup_start_step + OPT_RESET_WARMUP:
        frac = float(max(0, s - opt_warmup_start_step)) / float(max(1, OPT_RESET_WARMUP))
        # Alvo do ponto atual do WSD (respeita decay se já estivermos na fase de decay!)
        if s < DECAY_START_STEP:
            target_ratio = 1.0
        else:
            p = min(1.0, float(s - DECAY_START_STEP) / float(max(1, TOTAL_STEPS - DECAY_START_STEP)))
            target_ratio = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
        return max(min_ratio, target_ratio * (0.1 + 0.9 * frac))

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

# Envolve com DDP se estivermos em 2x T4 (bucket_cap_mb=25 economiza VRAM na T4!)
model = DDP(raw_gpt, device_ids=[LOCAL_RANK], bucket_cap_mb=25) if IS_DDP else raw_gpt


@torch.no_grad()
def evaluate(m, val_batches, dev):
    m.eval()
    total_loss = 0.0
    for batch in val_batches:
        batch = batch.to(dev, non_blocking=True)
        inputs, targets = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
            loss = m(inputs, targets=targets)
        total_loss += loss.item()
    m.train()
    return total_loss / max(1, len(val_batches))


def salvar_checkpoint_completo(passo, val_perda=None):
    if not IS_MAIN:
        return
    if upload_thread is not None and upload_thread.is_alive():
        upload_thread.join()

    modelo_limpo = {
        k.replace("_orig_mod.", "").replace("module.", ""): v.detach().cpu()
        for k, v in raw_gpt.state_dict().items()
    }
    tokens_vistos = passo * TOKENS_PER_STEP

    # 1. Backup completo (~5.2 GB com AdamW8bit) para retomada exata
    payload = {
        "step": passo,
        "tokens_seen": tokens_vistos,
        "optimizer_kind": OPTIMIZER_KIND,
        "model_state_dict": modelo_limpo,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if use_fp16 else None,
        "loader_state_dict": prefetcher.state_dict(),
        "wsd_meta": {"rewarmup_start_step": start_step, "rewarmup_start_lr": LR_PEAK},
    }
    if val_perda is not None:
        payload["val_loss"] = val_perda

    tmp_full = f"{backup_path}.tmp"
    torch.save(payload, tmp_full)
    os.replace(tmp_full, backup_path)

    # 2. Cópia leve só de pesos em BF16 (~1.6 GB) para o PC / motor C!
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
# 6. LOOP DE TREINAMENTO (DDP no_sync + AUTO-PARADA 11.2h)
# ==========================================================
train_steps, losses = [], []
val_steps, val_losses = [], []
ultimo_val_loss = None
step = start_step
ultimo_step_salvo = start_step
t_session_start = time.time()

stop_requested = False


def _handle_stop_signal(signum, frame):
    global stop_requested
    stop_requested = True
    log(f"\n⏸️ Sinal {signum} recebido — finalizando o step atual e salvando backup na Modal...")


signal.signal(signal.SIGTERM, _handle_stop_signal)

prefetcher = AsyncBatchPrefetcher(train_loader, prefetch=4, pin_mem=(device.type == "cuda"))
prefetcher.start()

log(
    f"\n🚀 Iniciando W.A.R. na T4: step {start_step + 1:,}/{TOTAL_STEPS:,} "
    f"({start_step * TOKENS_PER_STEP / 1e9:.2f}B -> {TOTAL_STEPS * TOKENS_PER_STEP / 1e9:.2f}B tokens | "
    f"LR pico={LR_PEAK:.1e}, decay {DECAY_START_STEP:,}->{TOTAL_STEPS:,} até {LR_MIN:.1e})!"
)
model.train()
optimizer.zero_grad(set_to_none=True)

try:
    for step in range(start_step + 1, TOTAL_STEPS + 1):
        t_step = time.perf_counter()
        accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)

        for micro in range(GRAD_ACCUM_STEPS):
            batch = next(prefetcher).to(device, non_blocking=True)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]

            # Em DDP, só sincroniza gradientes pelo PCIe no ÚLTIMO micro-batch!
            sync_ctx = (
                model.no_sync()
                if (IS_DDP and micro < GRAD_ACCUM_STEPS - 1)
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    loss = model(inputs, targets=targets)
                    loss_scaled = loss / GRAD_ACCUM_STEPS
                scaler.scale(loss_scaled).backward()

            accum_loss_t += loss.detach().float()

        accum_loss_t /= GRAD_ACCUM_STEPS
        if IS_DDP:
            dist.all_reduce(accum_loss_t, op=dist.ReduceOp.AVG)
        loss_media = accum_loss_t.item()

        if not math.isfinite(loss_media):
            log(f"⚠️ Step {step:,}: loss NaN/Inf detectada — pulando atualização!")
            optimizer.zero_grad(set_to_none=True)
            continue

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_gpt.parameters(), max_norm=GRAD_CLIP_NORM).item()

        scale_antes = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        step_ok = (not use_fp16) or (scaler.get_scale() >= scale_antes)
        if step_ok:
            scheduler.step()

        dt = time.perf_counter() - t_step
        tok_s = TOKENS_PER_STEP / max(dt, 1e-6)
        lr_atual = scheduler.get_last_lr()[0]
        tokens_b = (step * TOKENS_PER_STEP) / 1e9
        vram_gb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        )

        if IS_MAIN:
            train_steps.append(step)
            losses.append(loss_media)
            flag = "" if step_ok else " [FP16 scale adj]"
            log(
                f"Step {step:,}/{TOTAL_STEPS:,} ({tokens_b:.2f}B tok) | Loss: {loss_media:.4f} | "
                f"GradNorm: {grad_norm:.2f} | LR: {lr_atual:.2e} | {tok_s:,.0f} tok/s | "
                f"VRAM: {vram_gb:.1f}GB{flag}"
            )

        if step % SAVE_EVERY_STEPS == 0:
            if IS_DDP:
                dist.barrier()
            if IS_MAIN:
                torch.cuda.empty_cache()
                val_loss = evaluate(raw_gpt, val_batches_fixos, dev=device)
                ultimo_val_loss = val_loss
                val_steps.append(step)
                val_losses.append(val_loss)
                log(f"--> Validation Loss: {val_loss:.4f} (PPL: {math.exp(min(val_loss, 20)):.2f})")
                salvar_checkpoint_completo(step, val_perda=val_loss)
                ultimo_step_salvo = step
                log(f"--> Backup completo + versão leve BF16 enviados para a Modal (Step {step:,})!")
            if IS_DDP:
                dist.barrier()

        # Para limpamente antes do limite de 12h do Kaggle ou se recebeu SIGTERM (todos os ranks decidem juntos!)
        elapsed_h = (time.time() - t_session_start) / 3600.0
        local_stop = 1 if (stop_requested or (IS_MAIN and elapsed_h >= MAX_SESSION_HOURS)) else 0
        stop_flag = torch.tensor(local_stop, device=device)
        if IS_DDP:
            dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
        if stop_flag.item() >= 1:
            if elapsed_h >= MAX_SESSION_HOURS:
                log(f"\n⏰ Limite seguro de {MAX_SESSION_HOURS:.1f}h atingido! Encerrando e sincronizando...")
            break

except KeyboardInterrupt:
    log(f"\n⏸️ Interrompido manualmente no step {step:,}. Salvando backup...")
finally:
    prefetcher.stop()

# ==========================================================
# 7. SALVAMENTO FINAL E GRÁFICO
# ==========================================================
if IS_MAIN:
    log("\nFinalizando backups e salvando gráfico...")
    if step != ultimo_step_salvo and step > start_step:
        salvar_checkpoint_completo(step, val_perda=ultimo_val_loss)
    if upload_thread is not None and upload_thread.is_alive():
        upload_thread.join()

    if train_steps:
        plt.figure(figsize=(10, 5))
        plt.plot(train_steps, losses, label="Training Loss")
        if val_losses:
            plt.plot(val_steps, val_losses, color="r", marker="o", linestyle="--", label="Validation Loss")
        plt.xlabel("Steps")
        plt.ylabel("Loss")
        plt.title(f"W.A.R. Kaggle T4 Training ({step:,} steps / {step * TOKENS_PER_STEP / 1e9:.2f}B tokens)")
        plt.legend()
        plt.grid(True)
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        subir_para_modal_async([(plot_path, os.path.basename(plot_path))])
        if upload_thread is not None and upload_thread.is_alive():
            upload_thread.join()

    log("✅ Tudo salvo e sincronizado no Volume war-pesos da Modal!")

if IS_DDP:
    dist.barrier()
    dist.destroy_process_group()
