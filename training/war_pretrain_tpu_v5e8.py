import gc
import inspect
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time

# ==========================================================
# 0. AMBIENTE TPU (PJRT) — PRECISA SER SETADO ANTES DO XLA
# ==========================================================
os.environ.setdefault("PJRT_DEVICE", "TPU")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from datasets import load_dataset

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.xla_multiprocessing as xmp
    try:
        import torch_xla.runtime as xr
    except ImportError:
        xr = None
    try:
        from torch_xla.utils.checkpoint import checkpoint as xla_checkpoint
    except ImportError:
        xla_checkpoint = None
    HAS_XLA = True
except ImportError:
    torch_xla = None
    xm = None
    xmp = None
    xr = None
    xla_checkpoint = None
    HAS_XLA = False


# ==========================================================
# 1. CONFIGURAÇÕES GERAIS (KAGGLE TPU v5e-8 + MODAL SYNC)
# ==========================================================
SAVE_DIR = "/tmp/war_checkpoints" if os.path.isdir("/tmp") else "/kaggle/working/war_checkpoints"
PLOT_OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else SAVE_DIR
STOP_FLAG_FILE = os.path.join(SAVE_DIR, ".war_tpu_stop.flag")

ENABLE_MODAL_SYNC = os.environ.get("WAR_ENABLE_MODAL", "1") == "1"
MODAL_VOLUME_NAME = os.environ.get("WAR_MODAL_VOLUME", "war-pesos")
DATASET_SEED = 2026
USE_FINEWEB_EDU = True

# Mantém EXATAMENTE 131,072 tokens/step (100% compatível com Colab e Kaggle T4!)
# Em TPU v5e-8 (8 chips): micro_batch=2 x 8 chips x grad_accum=4 x 2048 = 131,072 tok/step!
CONTEXT_LENGTH = 2048
PACK_LENGTH = CONTEXT_LENGTH + 1
MICRO_BATCH_SIZE = int(os.environ.get("WAR_MICRO_BATCH", "2"))
TARGET_TOKENS_PER_STEP = 131_072
TOKENS_PER_STEP = TARGET_TOKENS_PER_STEP

# Validação: 80 sequências fixas (exatamente as mesmas do Colab e da T4, divididas nos 8 chips!)
NUM_VAL_SEQS = 80
VAL_SKIP_DOCS = 1000

# Chunked Cross-Entropy: 512 tokens -> apenas ~310 MB de pico na HBM (matematicamente exato!)
CE_CHUNK_SIZE = int(os.environ.get("WAR_CE_CHUNK", "512"))
USE_GRAD_CKPT = os.environ.get("WAR_TPU_CKPT", "1") == "1"

# Schedule WSD (Warmup-Stable-Decay)
# Dica: na TPU v5e-8 você fecha 43k steps em ~4-5h! Para ir além (ex.: 8B-10B tokens),
# basta subir WAR_TOTAL_STEPS (ex.: 65000) e WAR_DECAY_START (ex.: 61000) na Célula 3.
TOTAL_STEPS = int(os.environ.get("WAR_TOTAL_STEPS", "43000"))
DECAY_START_STEP = int(os.environ.get("WAR_DECAY_START", "40500"))
LR_PEAK = float(os.environ.get("WAR_LR_PEAK", "1.0e-4"))
LR_MIN = float(os.environ.get("WAR_LR_MIN", "1.0e-5"))
OPT_RESET_WARMUP = 100
GRAD_CLIP_NORM = 1.0

# Na TPU v5e-8 (~55k-85k tok/s), 500 steps (~65.5M tokens) levam ~13-20 min
SAVE_EVERY_STEPS = int(os.environ.get("WAR_SAVE_EVERY", "500"))
LOG_EVERY_STEPS = int(os.environ.get("WAR_LOG_EVERY", "10"))
MAX_SESSION_HOURS = float(os.environ.get("WAR_MAX_HOURS", "8.5"))
FALLBACK_START_STEP = 34_800

backup_path = os.path.join(SAVE_DIR, "WAR_receptor_novo_backup.pt")
infer_bf16_path = os.path.join(SAVE_DIR, "WAR_receptor_infer_bf16.pt")
plot_path = os.path.join(PLOT_OUT_DIR, "loss_grafico_tpu.png")

# Arquitetura W.A.R. 800M (100% compatível com Colab, Kaggle T4 e Motor C!)
D_MODEL = 1536   # 12 x 128 (alinhado ao MXU 128x128 da TPU v5e!)
N_HEADS = 12     # d_head = 128
N_BLOCKS = 20
HIDDEN_DIM = 4096  # 32 x 128


# ==========================================================
# 2. HELPERS XLA (COMPATÍVEIS COM torch_xla 2.2 → 2.6+)
# ==========================================================
def get_xla_device():
    if not HAS_XLA:
        return torch.device("cpu")
    if hasattr(torch_xla, "device"):
        return torch_xla.device()
    return xm.xla_device()


def xla_sync():
    if not HAS_XLA:
        return
    if hasattr(torch_xla, "sync"):
        torch_xla.sync()
    else:
        xm.mark_step()


def get_world_size():
    if not HAS_XLA:
        return 1
    if xr is not None and hasattr(xr, "world_size"):
        return int(xr.world_size())
    return int(xm.xrt_world_size())


def get_rank():
    if not HAS_XLA:
        return 0
    if xr is not None and hasattr(xr, "global_ordinal"):
        return int(xr.global_ordinal())
    return int(xm.get_ordinal())


def xla_rendezvous(tag):
    if HAS_XLA and get_world_size() > 1:
        xm.rendezvous(tag)


def xla_all_reduce_sum(tensors, scale=1.0):
    if not HAS_XLA or get_world_size() <= 1:
        if scale != 1.0:
            if isinstance(tensors, list):
                for t in tensors:
                    t.mul_(scale)
                return tensors
            return tensors * scale
        return tensors
    return xm.all_reduce(xm.REDUCE_SUM, tensors, scale=scale)


def xla_all_gather(tensor):
    if not HAS_XLA or get_world_size() <= 1:
        return tensor
    return xm.all_gather(tensor, dim=0, pin_layout=False)


# Wrapper seguro para gradient checkpointing em qualquer versão do torch_xla
_XLA_CKPT_ACCEPTS_REENTRANT = False
if xla_checkpoint is not None:
    try:
        sig = inspect.signature(xla_checkpoint)
        _XLA_CKPT_ACCEPTS_REENTRANT = (
            "use_reentrant" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )
    except Exception:
        _XLA_CKPT_ACCEPTS_REENTRANT = False


def grad_checkpoint(fn, *args):
    if HAS_XLA and xla_checkpoint is not None:
        if _XLA_CKPT_ACCEPTS_REENTRANT:
            return xla_checkpoint(fn, *args, use_reentrant=False)
        return xla_checkpoint(fn, *args)
    return torch_checkpoint(fn, *args, use_reentrant=False)


# ==========================================================
# 3. DATASET EM STREAMING (SHARDING EM 8 CHIPS SEM DUPLICAÇÃO)
# ==========================================================
if USE_FINEWEB_EDU:
    DATASET_REPO = "HuggingFaceFW/fineweb-edu"
    DATASET_CONFIG = "sample-100BT"
else:
    DATASET_REPO = "HuggingFaceFW/fineweb"
    DATASET_CONFIG = "CC-MAIN-2024-10"

DATASET_SIGNATURE = f"{DATASET_REPO}|{DATASET_CONFIG}|skip{VAL_SKIP_DOCS}|seed{DATASET_SEED}"


class StatefulBatchLoader:
    def __init__(
        self, dataset, tok, batch_size, pack_length, signature,
        seed=DATASET_SEED, allow_set_epoch=True, rank=0, world_size=1, log_fn=print,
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
        self.log_fn = log_fn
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

                # Em 8 chips TPU: cada rank tokeniza apenas doc_idx % 8 == rank (zero duplicação!)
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
            if self.rank == 0:
                self.log_fn(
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
                if self.rank == 0:
                    self.log_fn(f"⚠️ Não foi possível restaurar cursor do stream ({e}); seguindo do início.")
        self._iterator = None


class AsyncBatchPrefetcher:
    """Thread produtora em CPU para manter os 8 chips da TPU sempre alimentados."""
    def __init__(self, loader, prefetch=16):
        self.loader = loader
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


# ==========================================================
# 4. ARQUITETURA W.A.R. (100% COMPATÍVEL + BF16 NATIVO TPU)
# ==========================================================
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
    def __init__(self, d_model, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(self.w1(x) * F.silu(self.w3(x)))


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        # Mantém variância em FP32 para máxima estabilidade numérica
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
        out = F.scaled_dot_product_attention(Q, K, V, is_causal=is_causal)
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
        x = x + self.mha(self.ln1(x), is_causal=True)
        x = x + self.ffn(self.ln2(x))
        return x


def _ce_chunk_fn(hidden_chunk, target_chunk, weight):
    logits = F.linear(hidden_chunk, weight).float()
    return F.cross_entropy(logits, target_chunk, reduction="sum")


class GPT(nn.Module):
    def __init__(
        self, d_model, n_heads, n_blocks, vocab_size, context_length,
        use_ckpt=True, ce_chunk_size=CE_CHUNK_SIZE,
    ):
        super().__init__()
        self.use_ckpt = use_ckpt
        self.ce_chunk_size = ce_chunk_size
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
                x = grad_checkpoint(block, x)
            else:
                x = block(x)
        x = self.ln_f(x)
        if targets is None:
            return self.lm_head(x[:, [-1], :])

        flat_h = x.reshape(-1, x.size(-1))
        flat_t = targets.reshape(-1)
        n_tokens = flat_t.numel()
        w = self.lm_head.weight.to(flat_h.dtype)
        total_loss = flat_h.new_zeros((), dtype=torch.float32)

        for i in range(0, n_tokens, self.ce_chunk_size):
            h_c = flat_h[i : i + self.ce_chunk_size]
            t_c = flat_t[i : i + self.ce_chunk_size]
            if self.training:
                c_loss = grad_checkpoint(_ce_chunk_fn, h_c, t_c, w)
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


# ==========================================================
# 5. OTIMIZADOR ZeRO-1 PURO EM XLA (FP32-MASTER + BF16-COMPUTE)
# ==========================================================
class ShardedAdamW:
    """
    ZeRO-1 escrito de forma explícita e sem caixas-pretas para TPU v5e-8 (16 GB HBM/chip):
    - Os pesos ativos do modelo ficam em bfloat16 (1.60 GB/chip) -> MXU nativo!
    - Master weights FP32 + momentos AdamW (m, v) FP32 ficam fatiados nos 8 chips (1.20 GB/chip!).
    - LR e correções de viés entram como tensores [3] -> ZERO recompilação XLA no warmup/decay!
    - Matematicamente 100% equivalente ao torch.optim.AdamW FP32 do Colab A100
      e com state_dict() 100% compatível com optimizer_kind='torch_fp32'!
    """

    def __init__(
        self,
        model,
        device,
        rank,
        world_size,
        lr=1e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        compute_dtype=torch.bfloat16,
    ):
        self.model = model
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.compute_dtype = compute_dtype
        self.step_count = 0

        # Mesma exata ordenação do Colab / T4: primeiro ndim>=2 (decay), depois ndim<2 (nodecay)
        named_unique = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        decay_entries = [(n, p, weight_decay) for n, p in named_unique if p.ndim >= 2]
        nodecay_entries = [(n, p, 0.0) for n, p in named_unique if p.ndim < 2]

        self.entries = decay_entries + nodecay_entries
        self.num_decay = len(decay_entries)
        self.params = [p for _, p, _ in self.entries]

        self.shards = []
        for name, p, wd in self.entries:
            numel = p.numel()
            shard_len = (numel + world_size - 1) // world_size
            start = rank * shard_len
            end = min(numel, start + shard_len)
            valid_len = max(0, end - start)
            pad_len = shard_len - valid_len

            flat_fp32 = p.detach().float().reshape(-1)
            if valid_len > 0:
                master_piece = flat_fp32[start:end].clone()
            else:
                master_piece = torch.zeros(0, dtype=torch.float32, device=device)
            if pad_len > 0:
                master_piece = torch.cat(
                    [master_piece, torch.zeros(pad_len, dtype=torch.float32, device=device)]
                )

            self.shards.append(
                {
                    "name": name,
                    "param": p,
                    "wd": wd,
                    "numel": numel,
                    "shard_len": shard_len,
                    "start": start,
                    "end": end,
                    "valid_len": valid_len,
                    "pad_len": pad_len,
                    "master": master_piece.to(device),
                    "m": torch.zeros(shard_len, dtype=torch.float32, device=device),
                    "v": torch.zeros(shard_len, dtype=torch.float32, device=device),
                }
            )

        # Converte pesos ativos do modelo para compute_dtype (BF16 na TPU!) preservando weight tying
        with torch.no_grad():
            for p in self.params:
                p.data = p.data.to(device=device, dtype=compute_dtype)
            if hasattr(model, "lm_head") and hasattr(model, "token_emb"):
                model.lm_head.weight = model.token_emb.weight

    def init_acc_grads(self):
        return [torch.zeros_like(p, dtype=torch.float32, device=self.device) for p in self.params]

    def load_master_weights_from_cpu_state_dict(self, cpu_sd):
        """Carrega pesos FP32 exatos na fatia master de cada chip + ativa BF16 no modelo."""
        with torch.no_grad():
            for sh in self.shards:
                t_cpu = cpu_sd[sh["name"]].detach().float().reshape(-1)
                piece = t_cpu[sh["start"] : sh["end"]].clone()
                if sh["pad_len"] > 0:
                    piece = torch.cat([piece, torch.zeros(sh["pad_len"], dtype=torch.float32)])
                sh["master"].copy_(piece.to(self.device))
                sh["param"].data.copy_(
                    t_cpu.reshape_as(sh["param"]).to(device=self.device, dtype=self.compute_dtype)
                )
            if hasattr(self.model, "lm_head") and hasattr(self.model, "token_emb"):
                self.model.lm_head.weight = self.model.token_emb.weight

    def load_torch_adamw_state_dict(self, opt_sd):
        """Restaura momentos m/v diretamente de um torch.optim.AdamW FP32 (Colab ou TPU anterior)."""
        state = opt_sd.get("state", {})
        if len(state) != len(self.shards):
            raise ValueError(
                f"Esperava {len(self.shards)} tensores no optimizer_state_dict, veio {len(state)}."
            )
        restored_step = 0
        with torch.no_grad():
            for idx, sh in enumerate(self.shards):
                st = state.get(idx, state.get(str(idx)))
                if st is None or "exp_avg" not in st or "exp_avg_sq" not in st:
                    raise KeyError(f"Estado incompleto para parâmetro índice {idx} ({sh['name']}).")
                m_full = st["exp_avg"].detach().float().reshape(-1)
                v_full = st["exp_avg_sq"].detach().float().reshape(-1)
                if m_full.numel() != sh["numel"] or v_full.numel() != sh["numel"]:
                    raise ValueError(f"Shape incompatível no estado do otimizador para {sh['name']}.")

                m_piece = m_full[sh["start"] : sh["end"]].clone()
                v_piece = v_full[sh["start"] : sh["end"]].clone()
                if sh["pad_len"] > 0:
                    z = torch.zeros(sh["pad_len"], dtype=torch.float32)
                    m_piece = torch.cat([m_piece, z])
                    v_piece = torch.cat([v_piece, z])
                sh["m"].copy_(m_piece.to(self.device))
                sh["v"].copy_(v_piece.to(self.device))
                if "step" in st:
                    s_val = st["step"]
                    restored_step = int(s_val.item() if torch.is_tensor(s_val) else s_val)

        self.step_count = max(0, restored_step)

    @torch.no_grad()
    def step(self, acc_grads, lr_val, max_grad_norm=1.0):
        """
        Executa 1 passo completo dentro do grafo XLA (ZERO host sync!):
        1) All-reduce da média dos gradientes FP32 entre os 8 chips
        2) Clip global de norma FP32 (com guarda NaN/Inf sem .item()!)
        3) Atualização AdamW FP32 apenas na fatia 1/8 deste chip
        4) All-gather dos pesos atualizados em BF16 para os 8 chips
        5) Zera acc_grads in-place
        """
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)

        # Hiperparâmetros como tensor [3] do host -> evita recompilação XLA durante warmup e decay!
        hparams = torch.tensor(
            [float(lr_val), 1.0 / bc1, 1.0 / math.sqrt(bc2)],
            dtype=torch.float32,
            device=self.device,
        )
        lr_t = hparams[0]
        step_size_t = lr_t * hparams[1]
        inv_sqrt_bc2_t = hparams[2]

        # 1. All-reduce dos gradientes acumulados (média nos 8 chips)
        acc_grads = xla_all_reduce_sum(acc_grads, scale=1.0 / self.world_size)

        # 2. Norma global FP32 + clip seguro contra NaN/Inf (100% no grafo XLA!)
        total_norm_sq = torch.zeros((), dtype=torch.float32, device=self.device)
        for g in acc_grads:
            total_norm_sq = total_norm_sq + (g * g).sum()
        total_norm = torch.sqrt(total_norm_sq)
        is_finite = torch.isfinite(total_norm)
        clip_coef = torch.clamp(max_grad_norm / (total_norm + 1e-6), max=1.0)
        safe_clip = torch.where(is_finite, clip_coef, torch.zeros_like(clip_coef))

        # 3 & 4. Update AdamW FP32 por shard + all-gather BF16
        for sh, g_full in zip(self.shards, acc_grads):
            g_flat = g_full.reshape(-1)
            if sh["valid_len"] > 0:
                g_piece = g_flat[sh["start"] : sh["end"]]
            else:
                g_piece = torch.zeros(0, dtype=torch.float32, device=self.device)
            if sh["pad_len"] > 0:
                g_piece = torch.cat(
                    [g_piece, torch.zeros(sh["pad_len"], dtype=torch.float32, device=self.device)]
                )

            # Aplica clip e zera o gradiente se houver NaN/Inf (sem NaN * 0 = NaN!)
            g_sh = torch.where(is_finite, g_piece * safe_clip, torch.zeros_like(g_piece))

            master = sh["master"]
            m = sh["m"]
            v = sh["v"]

            # Decoupled weight decay (pula se gradiente teve NaN/Inf)
            if sh["wd"] > 0.0:
                decay_factor = torch.where(
                    is_finite, 1.0 - lr_t * sh["wd"], torch.ones_like(lr_t)
                )
                master.mul_(decay_factor)

            # Momentos AdamW FP32 (se houver NaN/Inf no gradiente, mantém master, m e v 100% intactos!)
            m_next = m * self.beta1 + g_sh * (1.0 - self.beta1)
            v_next = v * self.beta2 + (g_sh * g_sh) * (1.0 - self.beta2)
            m.copy_(torch.where(is_finite, m_next, m))
            v.copy_(torch.where(is_finite, v_next, v))
            denom = torch.sqrt(v) * inv_sqrt_bc2_t + self.eps
            update = torch.where(is_finite, step_size_t * (m / denom), torch.zeros_like(master))
            master.sub_(update)

            # Reúne o peso atualizado em BF16 entre os 8 chips
            shard_active = master.to(self.compute_dtype)
            full_active = xla_all_gather(shard_active)
            sh["param"].data.copy_(full_active[: sh["numel"]].reshape_as(sh["param"]))

            # 5. Zera acumulador de gradiente para o próximo step
            g_full.zero_()

        return total_norm

    @torch.no_grad()
    def gather_full_state_for_save(self, is_main, include_optimizer=True):
        """
        Reúne pesos master FP32 (e opcionalmente momentos m/v FP32 no formato padrão torch.optim.AdamW)
        no rank 0 sem estourar HBM (sincroniza todos os ranks em lotes pequenos para zero deadlock!).
        """
        model_sd = {} if is_main else None
        opt_state = {} if (is_main and include_optimizer) else None

        xla_sync()
        for idx, sh in enumerate(self.shards):
            shape = sh["param"].shape
            n = sh["numel"]

            # Reúne um tensor por vez (w -> m -> v) para manter o pico de HBM < 1 GB!
            full_w = xla_all_gather(sh["master"])
            xla_sync()
            if is_main:
                model_sd[sh["name"]] = full_w[:n].cpu().reshape(shape).contiguous()
            del full_w

            if include_optimizer:
                full_m = xla_all_gather(sh["m"])
                xla_sync()
                m_cpu = full_m[:n].cpu().reshape(shape).contiguous() if is_main else None
                del full_m

                full_v = xla_all_gather(sh["v"])
                xla_sync()
                v_cpu = full_v[:n].cpu().reshape(shape).contiguous() if is_main else None
                del full_v

                if is_main:
                    opt_state[idx] = {
                        "step": torch.tensor(float(self.step_count), dtype=torch.float32),
                        "exp_avg": m_cpu,
                        "exp_avg_sq": v_cpu,
                    }

        if is_main:
            # Preserva entrada lm_head.weight (Weight Tying) idêntica ao raw_gpt.state_dict()
            if "token_emb.weight" in model_sd:
                model_sd["lm_head.weight"] = model_sd["token_emb.weight"]

        opt_sd = None
        if is_main and include_optimizer:
            opt_sd = {
                "state": opt_state,
                "param_groups": [
                    {
                        "lr": LR_PEAK,
                        "betas": (self.beta1, self.beta2),
                        "eps": self.eps,
                        "weight_decay": self.weight_decay,
                        "amsgrad": False,
                        "params": list(range(0, self.num_decay)),
                    },
                    {
                        "lr": LR_PEAK,
                        "betas": (self.beta1, self.beta2),
                        "eps": self.eps,
                        "weight_decay": 0.0,
                        "amsgrad": False,
                        "params": list(range(self.num_decay, len(self.shards))),
                    },
                ],
            }
        return model_sd, opt_sd


# ==========================================================
# 6. SCHEDULE WSD (IDÊNTICO AO COLAB E À T4!)
# ==========================================================
def compute_wsd_lr(step, start_step, opt_warmup_start_step):
    s = max(0, int(step))
    min_ratio = LR_MIN / LR_PEAK

    if start_step == 0 and s < 2000:
        ratio = max(0.05, float(s) / 2000.0)
    elif opt_warmup_start_step is not None and s < opt_warmup_start_step + OPT_RESET_WARMUP:
        frac = float(max(0, s - opt_warmup_start_step)) / float(max(1, OPT_RESET_WARMUP))
        if s < DECAY_START_STEP:
            target_ratio = 1.0
        else:
            p = min(1.0, float(s - DECAY_START_STEP) / float(max(1, TOTAL_STEPS - DECAY_START_STEP)))
            target_ratio = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
        ratio = max(min_ratio, target_ratio * (0.1 + 0.9 * frac))
    elif s < DECAY_START_STEP:
        ratio = 1.0
    else:
        p = min(1.0, float(s - DECAY_START_STEP) / float(max(1, TOTAL_STEPS - DECAY_START_STEP)))
        ratio = min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))

    return LR_PEAK * ratio


# ==========================================================
# 7. SINCRONIZAÇÃO MODAL (RODA APENAS NO RANK 0)
# ==========================================================
def baixar_backup_modal_se_preciso(log_fn=print):
    if not ENABLE_MODAL_SYNC or os.path.exists(backup_path):
        return
    os.makedirs(SAVE_DIR, exist_ok=True)
    log_fn(f"☁️ Baixando último backup do Volume Modal '{MODAL_VOLUME_NAME}'...")
    t0 = time.time()
    res = subprocess.run(
        [sys.executable, "-m", "modal", "volume", "get", "--force", MODAL_VOLUME_NAME, "WAR_receptor_novo_backup.pt", backup_path],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and os.path.exists(backup_path):
        gb = os.path.getsize(backup_path) / (1024 ** 3)
        log_fn(f"✅ Backup baixado da Modal ({gb:.2f} GB) em {time.time() - t0:.1f}s!")
    else:
        log_fn(f"⚠️ Não encontrei WAR_receptor_novo_backup.pt na Modal ({res.stderr.strip()}).")
        log_fn("   Tentando baixar WAR_receptor_infer_bf16.pt (pesos leves)...")
        res2 = subprocess.run(
            [sys.executable, "-m", "modal", "volume", "get", "--force", MODAL_VOLUME_NAME, "WAR_receptor_infer_bf16.pt", backup_path],
            capture_output=True,
            text=True,
        )
        if res2.returncode == 0 and os.path.exists(backup_path):
            gb = os.path.getsize(backup_path) / (1024 ** 3)
            log_fn(f"✅ Pesos BF16 baixados da Modal ({gb:.2f} GB)!")
        else:
            log_fn("⚠️ Nenhum checkpoint encontrado na Modal. Iniciando do zero (step 0)!")


class ModalAsyncUploader:
    def __init__(self, log_fn=print):
        self.log_fn = log_fn
        self._thread = None

    def wait(self):
        if self._thread is not None and self._thread.is_alive():
            self.log_fn("⏳ Aguardando upload anterior para a Modal finalizar...")
            self._thread.join()

    def upload_async(self, arquivos_pares, esperar_anterior=True):
        if not ENABLE_MODAL_SYNC:
            return
        if esperar_anterior:
            self.wait()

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
                    self.log_fn(f"☁️ Modal sync OK: {nome_no_volume} ({size_gb:.2f} GB) em {time.time() - t0:.1f}s!")
                else:
                    self.log_fn(f"⚠️ Erro ao enviar {nome_no_volume} para a Modal:\n{res.stderr.strip()}")

        self._thread = threading.Thread(target=_worker, daemon=False)
        self._thread.start()


# ==========================================================
# 8. VALIDAÇÃO DISTRIBUÍDA NOS 8 CHIPS (EXATAS 80 SEQUÊNCIAS)
# ==========================================================
@torch.no_grad()
def evaluate_distributed(model, local_val_batches, device, world_size):
    model.eval()
    local_sum = torch.zeros((), dtype=torch.float32, device=device)
    local_count = 0
    for batch in local_val_batches:
        batch_dev = batch.to(device)
        inputs, targets = batch_dev[:, :-1], batch_dev[:, 1:]
        loss = model(inputs, targets=targets)
        local_sum = local_sum + loss.detach().float() * batch_dev.size(0)
        local_count += batch_dev.size(0)
        xla_sync()

    global_sum = xla_all_reduce_sum(local_sum, scale=1.0)
    xla_sync()
    model.train()
    total_seqs = max(1, local_count * world_size)
    return global_sum.item() / float(total_seqs)


# ==========================================================
# 9. WORKER PRINCIPAL (RODA EM CADA UM DOS 8 CHIPS DA TPU!)
# ==========================================================
def train_worker(index):
    device = get_xla_device()
    world_size = get_world_size()
    rank = get_rank()
    is_main = (rank == 0)

    def log(msg):
        if is_main:
            print(msg, flush=True)

    # Garante parada limpa mesmo se os workers nascerem via 'spawn'
    def _worker_stop_handler(signum, frame):
        try:
            with open(STOP_FLAG_FILE, "w", encoding="utf-8") as f:
                f.write(str(signum))
        except Exception:
            pass

    signal.signal(signal.SIGTERM, _worker_stop_handler)
    signal.signal(signal.SIGINT, _worker_stop_handler)

    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(PLOT_OUT_DIR, exist_ok=True)

    assert TARGET_TOKENS_PER_STEP % (world_size * MICRO_BATCH_SIZE * CONTEXT_LENGTH) == 0, (
        f"TARGET_TOKENS_PER_STEP={TARGET_TOKENS_PER_STEP} precisa ser divisível por "
        f"world_size({world_size}) * micro_batch({MICRO_BATCH_SIZE}) * ctx({CONTEXT_LENGTH})"
    )
    grad_accum_steps = TARGET_TOKENS_PER_STEP // (world_size * MICRO_BATCH_SIZE * CONTEXT_LENGTH)

    torch.manual_seed(DATASET_SEED + rank)
    compute_dtype = torch.bfloat16 if HAS_XLA else torch.float32

    log("=" * 72)
    log(f"🚀 W.A.R. 800M — Kaggle TPU v5e-8 Edition | Chips: {world_size}x ({device})")
    log(
        f"   Compute: {compute_dtype} nativo | Otimizador: ShardedAdamW ZeRO-1 FP32-Master "
        f"| GradCkpt: {'ON' if USE_GRAD_CKPT else 'OFF'} | Chunked CE: {CE_CHUNK_SIZE}"
    )
    log(
        f"   Batch global: {world_size} chips x {MICRO_BATCH_SIZE} micro x {grad_accum_steps} accum "
        f"x {CONTEXT_LENGTH} = {TOKENS_PER_STEP:,} tok/step"
    )
    free_gb = shutil.disk_usage(SAVE_DIR).free / (1024 ** 3)
    log(
        f"   Save dir: {SAVE_DIR} ({free_gb:.1f} GB livres) | "
        f"Save a cada {SAVE_EVERY_STEPS} steps | Log a cada {LOG_EVERY_STEPS} steps"
    )
    log("=" * 72)

    # 1. Tokenizador (já pré-cacheado no processo pai antes do spawn)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = len(tokenizer)
    log(f"Tokenizador: {tokenizer.name_or_path} | Vocab: {vocab_size:,}")

    # 2. Dataset em streaming (escalona levemente as 8 conexões para evitar rate-limit no HF)
    if world_size > 1 and rank > 0:
        time.sleep(rank * 0.25)
    log(f"Conectando ao {DATASET_REPO} ({DATASET_CONFIG}) em streaming ({world_size} shards)...")
    train_dataset = (
        load_dataset(DATASET_REPO, name=DATASET_CONFIG, split="train", streaming=True)
        .skip(VAL_SKIP_DOCS)
        .shuffle(seed=DATASET_SEED, buffer_size=10_000)
    )
    train_loader = StatefulBatchLoader(
        train_dataset, tokenizer, MICRO_BATCH_SIZE, PACK_LENGTH,
        signature=DATASET_SIGNATURE, seed=DATASET_SEED,
        allow_set_epoch=True, rank=rank, world_size=world_size, log_fn=log,
    )

    # Validação fixa (exatamente as mesmas 80 sequências do Colab/T4, distribuídas entre os 8 chips!)
    val_per_chip = NUM_VAL_SEQS // world_size
    val_bs = 2 if (val_per_chip % 2 == 0 and MICRO_BATCH_SIZE >= 2) else 1
    log(f"Carregando {NUM_VAL_SEQS} sequências fixas de validação ({val_per_chip} seqs/chip, bs={val_bs})...")
    val_dataset = (
        load_dataset(DATASET_REPO, name=DATASET_CONFIG, split="train", streaming=True)
        .take(VAL_SKIP_DOCS)
    )
    # Lê todas as 80 sequências em ordem determinística e cada chip fica com seu subconjunto i % world_size == rank
    val_loader_all = StatefulBatchLoader(
        val_dataset, tokenizer, 1, PACK_LENGTH,
        signature=DATASET_SIGNATURE, seed=DATASET_SEED,
        allow_set_epoch=False, rank=0, world_size=1, log_fn=log,
    )
    my_val_seqs = []
    for i in range(NUM_VAL_SEQS):
        seq_t = next(val_loader_all)  # [1, PACK_LENGTH]
        if (i % world_size) == rank:
            my_val_seqs.append(seq_t)
    local_val_batches = [
        torch.cat(my_val_seqs[j : j + val_bs], dim=0)
        for j in range(0, len(my_val_seqs), val_bs)
    ]
    del val_loader_all, my_val_seqs
    xla_rendezvous("val_ready")
    log("✅ Validação distribuída pronta (zero leakage, 100% comparável ao Colab e à T4!).")

    # 3. Modelo W.A.R. 800M + Otimizador ShardedAdamW ZeRO-1
    log("\nInicializando modelo W.A.R. 800M + ShardedAdamW ZeRO-1...")
    raw_gpt = GPT(
        D_MODEL, N_HEADS, N_BLOCKS, vocab_size, CONTEXT_LENGTH,
        use_ckpt=USE_GRAD_CKPT, ce_chunk_size=CE_CHUNK_SIZE,
    )
    n_params = sum(p.numel() for p in raw_gpt.parameters())
    log(f"Parâmetros únicos: {n_params / 1e6:.2f}M (~{n_params / world_size / 1e6:.2f}M master+AdamW/chip)")

    optimizer = ShardedAdamW(
        raw_gpt,
        device=device,
        rank=rank,
        world_size=world_size,
        lr=LR_PEAK,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        compute_dtype=compute_dtype,
    )
    xla_sync()

    # 4. Restauração em ondas (evita 8 processos carregarem 10 GB na RAM ao mesmo tempo!)
    start_step = 0
    optimizer_restaurado = False
    opt_warmup_start_step = None

    if os.path.exists(backup_path):
        n_waves = min(4, world_size)
        for wave in range(n_waves):
            if (rank % n_waves) == wave:
                if is_main:
                    log(f"Restaurando checkpoint: {backup_path}")
                ckpt = torch.load(backup_path, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                    estado_limpo = {
                        k.replace("_orig_mod.", "").replace("module.", ""): v.float()
                        for k, v in ckpt["model_state_dict"].items()
                    }
                    optimizer.load_master_weights_from_cpu_state_dict(estado_limpo)
                    start_step = int(ckpt.get("step", FALLBACK_START_STEP))

                    saved_opt_kind = ckpt.get("optimizer_kind", "torch_fp32")
                    if "optimizer_state_dict" in ckpt and saved_opt_kind == "torch_fp32":
                        try:
                            optimizer.load_torch_adamw_state_dict(ckpt["optimizer_state_dict"])
                            optimizer_restaurado = True
                        except Exception as e:
                            if is_main:
                                log(f"⚠️ Não foi possível restaurar momentos ({e}); usando micro-warmup.")
                    elif "optimizer_state_dict" in ckpt and is_main:
                        log(
                            f"🔄 Migrando otimizador ({saved_opt_kind} -> xla_zero1_fp32/torch_fp32): "
                            f"pesos 100% preservados + micro-warmup suave de {OPT_RESET_WARMUP} steps!"
                        )

                    if not optimizer_restaurado and start_step > 0:
                        opt_warmup_start_step = start_step

                    if "loader_state_dict" in ckpt:
                        train_loader.load_state_dict(ckpt["loader_state_dict"])
                else:
                    estado_limpo = {
                        k.replace("_orig_mod.", "").replace("module.", ""): v.float()
                        for k, v in ckpt.items()
                    }
                    optimizer.load_master_weights_from_cpu_state_dict(estado_limpo)
                    start_step = FALLBACK_START_STEP
                    opt_warmup_start_step = start_step

                del ckpt, estado_limpo
                gc.collect()
                xla_sync()
            xla_rendezvous(f"load_wave_{wave}")

        log(
            f"✅ Modelo restaurado nos {world_size} chips no step {start_step:,} "
            f"(~{start_step * TOKENS_PER_STEP / 1e9:.2f}B tokens | "
            f"{'momentos AdamW restaurados' if optimizer_restaurado else f'micro-warmup {OPT_RESET_WARMUP} steps'})."
        )
    else:
        log("⚠️ Nenhum backup encontrado! Iniciando do zero (step 0).")

    uploader = ModalAsyncUploader(log_fn=log) if is_main else None

    def salvar_checkpoint_completo(passo, val_perda=None):
        if is_main:
            uploader.wait()

        # Todos os 8 ranks participam do all_gather dos master weights e momentos!
        modelo_limpo, opt_sd = optimizer.gather_full_state_for_save(
            is_main=is_main, include_optimizer=True
        )

        if is_main:
            tokens_vistos = passo * TOKENS_PER_STEP
            payload = {
                "step": passo,
                "tokens_seen": tokens_vistos,
                "optimizer_kind": "torch_fp32",  # 100% compatível com TPU e Colab A100!
                "model_state_dict": modelo_limpo,
                "optimizer_state_dict": opt_sd,
                "loader_state_dict": prefetcher.state_dict(),
                "wsd_meta": {"rewarmup_start_step": start_step, "rewarmup_start_lr": LR_PEAK},
            }
            if val_perda is not None:
                payload["val_loss"] = val_perda

            # Se espaço em /tmp estiver apertado (<14 GB), remove backup antigo antes de gravar o novo
            free_gb_now = shutil.disk_usage(SAVE_DIR).free / (1024 ** 3)
            if free_gb_now < 14.0 and os.path.exists(backup_path):
                os.remove(backup_path)

            tmp_full = f"{backup_path}.tmp"
            t_sv = time.time()
            torch.save(payload, tmp_full)
            os.replace(tmp_full, backup_path)

            # Cópia leve só de pesos em BF16 (~1.92 GiB) para o PC / motor C!
            payload_infer = {
                "step": passo,
                "tokens_seen": tokens_vistos,
                "val_loss": val_perda,
                "model_state_dict": {k: v.to(torch.bfloat16) for k, v in modelo_limpo.items()},
            }
            tmp_infer = f"{infer_bf16_path}.tmp"
            torch.save(payload_infer, tmp_infer)
            os.replace(tmp_infer, infer_bf16_path)
            log(f"💾 Checkpoints gravados localmente em {time.time() - t_sv:.1f}s!")

            del payload, payload_infer, modelo_limpo, opt_sd
            gc.collect()

            uploader.upload_async(
                [
                    (backup_path, os.path.basename(backup_path)),
                    (infer_bf16_path, os.path.basename(infer_bf16_path)),
                ],
                esperar_anterior=False,
            )

        xla_rendezvous(f"save_done_{passo}")

    # 5. Loop de treinamento (grafos fixos: 1 grafo micro-batch + 1 grafo optimizer!)
    acc_grads = optimizer.init_acc_grads()
    xla_sync()

    prefetcher = AsyncBatchPrefetcher(train_loader, prefetch=16)
    prefetcher.start()

    train_steps, losses = [], []
    val_steps, val_losses = [], []
    ultimo_val_loss = None
    step = start_step
    ultimo_step_salvo = start_step
    t_session_start = time.time()
    t_window_start = time.perf_counter()
    steps_in_window = 0

    log(
        f"\n🚀 Iniciando W.A.R. na TPU v5e-8: step {start_step + 1:,}/{TOTAL_STEPS:,} "
        f"({start_step * TOKENS_PER_STEP / 1e9:.2f}B -> {TOTAL_STEPS * TOKENS_PER_STEP / 1e9:.2f}B tokens | "
        f"LR pico={LR_PEAK:.1e}, decay {DECAY_START_STEP:,}->{TOTAL_STEPS:,} até {LR_MIN:.1e})!"
    )
    log("⏳ Nota: o 1º step compila os 2 grafos XLA (~30-90s); depois a TPU dispara em velocidade máxima!\n")

    raw_gpt.train()

    try:
        for step in range(start_step + 1, TOTAL_STEPS + 1):
            accum_loss_t = torch.zeros((), dtype=torch.float32, device=device)

            # A) Micro-batches (grafo fixo compilado 1 única vez!)
            for _ in range(grad_accum_steps):
                batch_cpu = next(prefetcher)
                batch_dev = batch_cpu.to(device)
                inputs = batch_dev[:, :-1]
                targets = batch_dev[:, 1:]

                loss = raw_gpt(inputs, targets=targets)
                (loss / grad_accum_steps).backward()
                accum_loss_t = accum_loss_t + loss.detach().float()

                for acc_g, p in zip(acc_grads, optimizer.params):
                    if p.grad is not None:
                        acc_g.add_(p.grad.float())
                        p.grad = None

                xla_sync()

            # B) Passo do otimizador ZeRO-1 (2º grafo fixo — ZERO recompilação no warmup/decay!)
            lr_atual = compute_wsd_lr(step - 1, start_step, opt_warmup_start_step)
            accum_loss_t = xla_all_reduce_sum(accum_loss_t, scale=1.0 / (grad_accum_steps * world_size))
            grad_norm_t = optimizer.step(acc_grads, lr_val=lr_atual, max_grad_norm=GRAD_CLIP_NORM)
            xla_sync()

            steps_in_window += 1
            should_log = (
                (step <= start_step + 3)
                or (step % LOG_EVERY_STEPS == 0)
                or (step % SAVE_EVERY_STEPS == 0)
                or (step == TOTAL_STEPS)
            )
            if should_log and is_main:
                loss_media = accum_loss_t.item()
                grad_norm = grad_norm_t.item()
                dt_win = max(time.perf_counter() - t_window_start, 1e-6)
                tok_s = (steps_in_window * TOKENS_PER_STEP) / dt_win
                tokens_b = (step * TOKENS_PER_STEP) / 1e9
                elapsed_min = (time.time() - t_session_start) / 60.0

                train_steps.append(step)
                losses.append(loss_media)
                warn = " [⚠️ NaN/Inf ignorado]" if not math.isfinite(loss_media) else ""
                log(
                    f"Step {step:,}/{TOTAL_STEPS:,} ({tokens_b:.3f}B tok) | Loss: {loss_media:.4f} | "
                    f"GradNorm: {grad_norm:.2f} | LR: {lr_atual:.2e} | {tok_s:,.0f} tok/s | "
                    f"t={elapsed_min:.1f}m{warn}"
                )
                t_window_start = time.perf_counter()
                steps_in_window = 0

            # C) Validação distribuída + Backup Modal
            if step % SAVE_EVERY_STEPS == 0:
                val_loss = evaluate_distributed(raw_gpt, local_val_batches, device, world_size)
                ultimo_val_loss = val_loss
                if is_main:
                    val_steps.append(step)
                    val_losses.append(val_loss)
                    log(f"--> Validation Loss: {val_loss:.4f} (PPL: {math.exp(min(val_loss, 20)):.2f})")
                salvar_checkpoint_completo(step, val_perda=val_loss)
                ultimo_step_salvo = step
                log(f"--> Backup completo + versão leve BF16 enviados para a Modal (Step {step:,})!")
                t_window_start = time.perf_counter()
                steps_in_window = 0

            # D) Parada limpa sincronizada (condição 100% determinística nos 8 ranks -> zero deadlock!)
            if (step % LOG_EVERY_STEPS == 0) or (step % SAVE_EVERY_STEPS == 0):
                elapsed_h = (time.time() - t_session_start) / 3600.0
                local_stop = 1.0 if (
                    os.path.exists(STOP_FLAG_FILE) or (is_main and elapsed_h >= MAX_SESSION_HOURS)
                ) else 0.0
                stop_t = xla_all_reduce_sum(
                    torch.tensor(local_stop, dtype=torch.float32, device=device), scale=1.0
                )
                xla_sync()
                if stop_t.item() >= 0.5:
                    if is_main:
                        if elapsed_h >= MAX_SESSION_HOURS:
                            log(f"\n⏰ Limite seguro de {MAX_SESSION_HOURS:.1f}h atingido! Encerrando e sincronizando...")
                        else:
                            log(f"\n⏸️ Sinal de parada recebido no step {step:,}! Encerrando e sincronizando...")
                    break
    finally:
        prefetcher.stop()

    # 6. Salvamento final + gráfico de loss
    log("\nFinalizando backups e salvando gráfico...")
    if step != ultimo_step_salvo and step > start_step:
        val_loss = evaluate_distributed(raw_gpt, local_val_batches, device, world_size)
        ultimo_val_loss = val_loss
        if is_main:
            val_steps.append(step)
            val_losses.append(val_loss)
            log(f"--> Validation Loss final: {val_loss:.4f} (PPL: {math.exp(min(val_loss, 20)):.2f})")
        salvar_checkpoint_completo(step, val_perda=ultimo_val_loss)

    if is_main:
        uploader.wait()
        if train_steps:
            plt.figure(figsize=(10, 5))
            plt.plot(train_steps, losses, label="Training Loss")
            if val_losses:
                plt.plot(val_steps, val_losses, color="r", marker="o", linestyle="--", label="Validation Loss")
            plt.xlabel("Steps")
            plt.ylabel("Loss")
            plt.title(
                f"W.A.R. TPU v5e-8 Training ({step:,} steps / {step * TOKENS_PER_STEP / 1e9:.2f}B tokens)"
            )
            plt.legend()
            plt.grid(True)
            plt.savefig(plot_path, dpi=150, bbox_inches="tight")
            uploader.upload_async([(plot_path, os.path.basename(plot_path))])
            uploader.wait()
        log("✅ Tudo salvo e sincronizado no Volume war-pesos da Modal!")

    xla_rendezvous("all_done")


# ==========================================================
# 10. ENTRADA PRINCIPAL (PRÉ-CACHE + LAUNCH NOS 8 CHIPS)
# ==========================================================
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(PLOT_OUT_DIR, exist_ok=True)
    if os.path.exists(STOP_FLAG_FILE):
        os.remove(STOP_FLAG_FILE)

    def _handle_stop(signum, frame):
        print(f"\n⏸️ Sinal {signum} recebido — criando flag de parada limpa para os 8 chips TPU...", flush=True)
        try:
            with open(STOP_FLAG_FILE, "w", encoding="utf-8") as f:
                f.write(str(signum))
        except Exception:
            pass

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    # Baixa backup da Modal e pré-cacheia o tokenizador ANTES de spawnar os 8 processos!
    baixar_backup_modal_se_preciso(log_fn=lambda m: print(m, flush=True))
    print("📦 Pré-carregando tokenizador Qwen2.5-1.5B no cache local...", flush=True)
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", use_fast=True)

    if HAS_XLA:
        print("🚀 Lançando workers PyTorch/XLA em todos os chips da TPU v5e-8...", flush=True)
        if hasattr(torch_xla, "launch"):
            torch_xla.launch(train_worker, args=())
        else:
            xmp.spawn(train_worker, args=(), nprocs=None)
    else:
        print("ℹ️ torch_xla não instalado neste ambiente; executando worker único em CPU.", flush=True)
        train_worker(0)


if __name__ == "__main__":
    main()
