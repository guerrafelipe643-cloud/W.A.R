import argparse
import gc
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer


CHECKPOINT_PATH = "models/WAR_receptor.pt"

TOKENIZER_NAME = "Qwen/Qwen2.5-1.5B"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PRECISION = "bf16"

D_MODEL = 1536
CONTEXT_LENGTH = 2048
N_HEADS = 12
N_BLOCKS = 20
VOCAB_SIZE = 151665
NUM_THREADS = max(1, min(6, (os.cpu_count() or 4)))

SYSTEM_PROMPT_EN = (
    "You are W.A.R., a helpful, honest, and concise AI assistant created by A.Dynamics."
)
SYSTEM_PROMPT_BILINGUAL = (
    "Você é o W.A.R., um assistente de IA open-source, claro, honesto e prestativo "
    "criado por Felipe (A.Dynamics). Responda no mesmo idioma do usuário."
)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class RoPE(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
        )
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)

        self.register_buffer("cos", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, q, k, start_pos=0):
        seq_len = q.shape[2]
        cos = self.cos[:, :, start_pos : start_pos + seq_len, :].to(q.dtype)
        sin = self.sin[:, :, start_pos : start_pos + seq_len, :].to(q.dtype)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        return q, k


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.w1 = nn.Linear(d_model, 4096, bias=False)
        self.w2 = nn.Linear(4096, d_model, bias=False)
        self.w3 = nn.Linear(d_model, 4096, bias=False)

    def forward(self, x):
        return self.w2(self.w1(x) * F.silu(self.w3(x)))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.rope = RoPE(self.d_head, max_seq_len=context_length)

    def forward(self, x, layer_cache=None, start_pos=0):
        B, T, C = x.shape

        Q = self.q_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(x).reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)

        Q, K = self.rope(Q, K, start_pos=start_pos)

        if layer_cache is not None:
            k_cache, v_cache = layer_cache
            end_pos = start_pos + T
            k_cache[:, :, start_pos:end_pos, :] = K
            v_cache[:, :, start_pos:end_pos, :] = V
            K_att = k_cache[:, :, :end_pos, :]
            V_att = v_cache[:, :, :end_pos, :]
        else:
            K_att, V_att = K, V

        if T > 1 and start_pos > 0:
            total_len = K_att.shape[2]
            q_pos = torch.arange(start_pos, start_pos + T, device=x.device)[:, None]
            k_pos = torch.arange(total_len, device=x.device)[None, :]
            attn_mask = k_pos <= q_pos
            out = F.scaled_dot_product_attention(Q, K_att, V_att, attn_mask=attn_mask)
        else:
            out = F.scaled_dot_product_attention(
                Q, K_att, V_att, is_causal=(T > 1)
            )

        out = out.transpose(1, 2).contiguous().reshape(B, T, C)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, context_length):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.mha = MultiHeadAttention(d_model, n_heads, context_length)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model)

    def forward(self, x, layer_cache=None, start_pos=0):
        x = x + self.mha(self.ln1(x), layer_cache=layer_cache, start_pos=start_pos)
        x = x + self.ffn(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(
        self,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_blocks=N_BLOCKS,
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.n_blocks = n_blocks
        self.vocab_size = vocab_size
        self.context_length = context_length

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, context_length)
            for _ in range(n_blocks)
        ])
        self.ln_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.lm_head.weight = self.token_emb.weight

    def init_kv_cache(self, max_len, device, dtype=None, batch_size=1):
        if dtype is None:
            dtype = self.token_emb.weight.dtype
        return [
            (
                torch.empty((batch_size, self.n_heads, max_len, self.d_head), dtype=dtype, device=device),
                torch.empty((batch_size, self.n_heads, max_len, self.d_head), dtype=dtype, device=device),
            )
            for _ in range(self.n_blocks)
        ]

    def forward(self, tokens, kv_cache=None, start_pos=0, return_all_logits=False, logits_from=None):
        x = self.token_emb(tokens)
        for i, block in enumerate(self.blocks):
            layer_cache = kv_cache[i] if kv_cache is not None else None
            x = block(x, layer_cache=layer_cache, start_pos=start_pos)
        x = self.ln_f(x)
        if logits_from is not None:
            return self.lm_head(x[:, logits_from:, :])
        if return_all_logits:
            return self.lm_head(x)
        return self.lm_head(x[:, -1:, :])


def get_special_token_ids(tokenizer):
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 151643
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    if im_start_id is None or im_start_id == tokenizer.unk_token_id:
        im_start_id = 151644
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if im_end_id is None or im_end_id == tokenizer.unk_token_id:
        im_end_id = 151645
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    return eos_id, im_start_id, im_end_id, nl_ids


def encode_chatml(tokenizer, messages, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True):
    ids = []
    for msg in messages:
        ids.append(im_start_id)
        ids.extend(tokenizer.encode(f"{msg['role']}\n", add_special_tokens=False))
        ids.extend(tokenizer.encode(msg["content"], add_special_tokens=False))
        ids.append(im_end_id)
        ids.extend(nl_ids)
    if add_assistant_prefix:
        ids.append(im_start_id)
        ids.extend(tokenizer.encode("assistant\n", add_special_tokens=False))
    return ids


def common_prefix_len(a, b):
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def load_war_model(
    checkpoint_path=CHECKPOINT_PATH,
    precision=PRECISION,
    device=DEVICE,
    num_threads=NUM_THREADS,
    verbose=True,
):
    precision = precision.lower()
    if precision not in ("fp32", "bf16", "fp16", "int8"):
        raise ValueError(f"Invalid precision: {precision}. Use fp32, bf16, fp16 or int8.")

    device = torch.device(device)
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        precision = "fp16"

    if device.type == "cpu":
        torch.set_num_threads(num_threads)
        try:
            torch.set_num_interop_threads(2)
        except RuntimeError:
            pass

    if verbose:
        print(f"Loading W.A.R. | Device: {device} | Threads: {num_threads} | PyTorch: {torch.__version__}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)

    model = GPT(D_MODEL, N_HEADS, N_BLOCKS, VOCAB_SIZE, CONTEXT_LENGTH)
    model.eval()

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

    meta = {}
    if isinstance(checkpoint, dict):
        for key in ("step", "val_loss", "sft_step", "chat_format", "lang", "pt_pretrain_steps", "sft_mode"):
            if key in checkpoint:
                meta[key] = checkpoint[key]
        if "loader_state_dict" in checkpoint and isinstance(checkpoint["loader_state_dict"], dict):
            if "docs_seen" in checkpoint["loader_state_dict"]:
                meta["docs_seen"] = checkpoint["loader_state_dict"]["docs_seen"]

    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )

    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k.replace("_orig_mod.", "", 1): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=True)
    del checkpoint, state_dict
    gc.collect()

    model.lm_head.weight = model.token_emb.weight

    if precision == "bf16":
        model = model.to(dtype=torch.bfloat16, device=device)
        model.lm_head.weight = model.token_emb.weight
    elif precision == "fp16":
        model = model.to(dtype=torch.float16, device=device)
        model.lm_head.weight = model.token_emb.weight
    elif precision == "int8":
        if device.type != "cpu":
            raise ValueError("Dynamic int8 is only supported on CPU.")
        model.blocks = torch.ao.quantization.quantize_dynamic(
            model.blocks,
            {nn.Linear},
            dtype=torch.qint8,
            inplace=True,
        )
    else:
        model = model.to(device=device)

    gc.collect()
    model.eval()

    if verbose:
        parts = [f"W.A.R. ready | Mode: {precision.upper()} + KV-Cache"]
        if "step" in meta:
            parts.append(f"Step: {meta['step']:,}")
        if "sft_step" in meta:
            parts.append(f"SFT: {meta['sft_step']:,}")
        if "val_loss" in meta:
            parts.append(f"Val Loss: {meta['val_loss']:.4f} (PPL: {math.exp(meta['val_loss']):.2f})")
        print(" | ".join(parts))

    return model, tokenizer, meta


def filter_logits(logits, top_k=40, top_p=0.9, min_p=0.05):
    if min_p is not None and min_p > 0.0:
        probs = torch.softmax(logits, dim=-1)
        max_prob = probs.max(dim=-1, keepdim=True).values
        logits = logits.masked_fill(probs < (min_p * max_prob), float("-inf"))

    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        threshold = torch.topk(logits, k).values[:, -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)

        remove = cumulative_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False

        indices_to_remove = torch.zeros_like(logits, dtype=torch.bool)
        indices_to_remove.scatter_(1, sorted_indices, remove)
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    return logits


def _blocked_ngram_tokens(generated, n):
    if n <= 1 or len(generated) < n - 1:
        return set()
    prefix = tuple(generated[-(n - 1) :])
    blocked = set()
    for i in range(len(generated) - n + 1):
        if tuple(generated[i : i + n - 1]) == prefix:
            blocked.add(generated[i + n - 1])
    return blocked


@torch.inference_mode()
def inspecionar_top5_ids(model, tokenizer, tokens, label, k=5, device=DEVICE):
    if not tokens:
        print("Empty prompt.")
        return

    tokens = tokens[-CONTEXT_LENGTH:]
    idx = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    logits = model(idx)[:, -1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()

    entropy_bits = -(probs * log_probs).sum(dim=-1).item() / math.log(2)
    top_probs, top_ids = torch.topk(probs[0], k)

    print(f"\n[TOP-{k}] Next token after {label} (Entropy: {entropy_bits:.2f} bits):")
    for p, tid in zip(top_probs, top_ids):
        tok_str = tokenizer.decode([tid.item()], skip_special_tokens=False)
        print(f"  {repr(tok_str):22s} (id={tid.item():6d}) -> {p.item() * 100:6.2f}%")
    print("-" * 60)


@torch.inference_mode()
def inspecionar_top5(model, tokenizer, prompt, k=5, device=DEVICE):
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    inspecionar_top5_ids(model, tokenizer, tokens, repr(prompt), k=k, device=device)


@torch.inference_mode()
def calcular_perplexidade(model, tokenizer, texto, device=DEVICE):
    tokens = tokenizer.encode(texto, add_special_tokens=False)
    if len(tokens) < 2:
        print("Need at least 2 tokens to compute perplexity.")
        return None

    tokens = tokens[-CONTEXT_LENGTH:]
    idx = torch.tensor(tokens[:-1], dtype=torch.long, device=device).unsqueeze(0)
    targets = torch.tensor(tokens[1:], dtype=torch.long, device=device)

    logits = model(idx, return_all_logits=True)[0].float()
    nll = F.cross_entropy(logits, targets, reduction="mean").item()
    ppl = math.exp(min(nll, 50.0))

    print(f"\n[PPL] {len(tokens)} tokens | NLL: {nll:.4f} | Perplexity: {ppl:.2f}")
    print("-" * 60)
    return nll, ppl


@torch.inference_mode()
def gerar_from_ids(
    model,
    tokenizer,
    desired_ids,
    kv_cache=None,
    cached_ids=None,
    stop_ids=None,
    max_tokens=200,
    temperature=0.25,
    top_k=40,
    top_p=0.9,
    min_p=0.05,
    rep_penalty=1.15,
    rep_window=64,
    no_repeat_ngram=0,
    seed=None,
    device=DEVICE,
    stream=True,
    prefix_text="",
):
    if temperature < 0:
        raise ValueError("temperature must be >= 0 (use 0 for greedy).")
    if rep_penalty <= 0:
        raise ValueError("rep_penalty must be > 0.")
    if not desired_ids:
        return "", cached_ids if cached_ids is not None else []
    if max(desired_ids) >= VOCAB_SIZE:
        raise ValueError("Tokenizer produced a token ID outside checkpoint vocabulary.")

    if len(desired_ids) >= CONTEXT_LENGTH:
        desired_ids = desired_ids[-(CONTEXT_LENGTH - 1) :]

    if stop_ids is None:
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 151643
        stop_ids = (eos_id,)

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    if kv_cache is None:
        max_cache_len = min(CONTEXT_LENGTH, len(desired_ids) + max_tokens)
        kv_cache = model.init_kv_cache(max_cache_len, device=device)
        start_pos = 0
        delta_ids = list(desired_ids)
    else:
        prev = cached_ids if cached_ids is not None else []
        common = min(common_prefix_len(prev, desired_ids), len(desired_ids) - 1)
        start_pos = common
        delta_ids = list(desired_ids[common:])

    idx = torch.tensor(delta_ids, dtype=torch.long, device=device).unsqueeze(0)

    if stream and prefix_text:
        print(prefix_text, end="", flush=True)

    t_prefill_start = time.perf_counter()
    logits = model(idx, kv_cache=kv_cache, start_pos=start_pos)[:, -1, :].float()
    t_prefill = time.perf_counter() - t_prefill_start

    new_cached_ids = list(desired_ids)
    cur_pos = len(new_cached_ids)
    generated = []
    prev_text = ""
    next_token = None

    t_decode_start = time.perf_counter()

    for step in range(max_tokens):
        if step > 0:
            if cur_pos >= CONTEXT_LENGTH:
                break
            logits = model(next_token, kv_cache=kv_cache, start_pos=cur_pos)[:, -1, :].float()
            new_cached_ids.append(generated[-1])
            cur_pos += 1

        if rep_penalty != 1.0 and generated:
            recent = generated[-rep_window:] if rep_window > 0 else generated
            unique_tokens = torch.tensor(list(set(recent)), dtype=torch.long, device=device)
            selected = logits[0, unique_tokens]
            selected = torch.where(
                selected < 0,
                selected * rep_penalty,
                selected / rep_penalty,
            )
            logits[0, unique_tokens] = selected

        if no_repeat_ngram > 1 and generated:
            blocked = _blocked_ngram_tokens(generated, no_repeat_ngram)
            if blocked:
                logits[0, list(blocked)] = float("-inf")

        if temperature == 0.0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            logits = filter_logits(logits, top_k=top_k, top_p=top_p, min_p=min_p)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1, generator=generator)

        token_id = next_token.item()
        if token_id in stop_ids:
            break

        generated.append(token_id)

        if stream:
            full_text = tokenizer.decode(generated, skip_special_tokens=True)
            if not full_text.endswith("\ufffd"):
                delta = full_text[len(prev_text) :]
                if delta:
                    print(delta, end="", flush=True)
                    prev_text = full_text

    final_text = tokenizer.decode(generated, skip_special_tokens=True) if generated else ""
    if stream:
        if len(final_text) > len(prev_text):
            print(final_text[len(prev_text) :], end="", flush=True)

        t_decode = time.perf_counter() - t_decode_start
        speed = len(generated) / t_decode if t_decode > 0 else 0.0
        print("\n")
        print(
            f"[INFO] {len(generated)} tokens | "
            f"Prefill({len(delta_ids)}t): {t_prefill:.2f}s | "
            f"Decode: {t_decode:.2f}s ({speed:.2f} tok/s) | "
            f"ctx {cur_pos}/{CONTEXT_LENGTH}"
        )
        print("-" * 60)

    return final_text, new_cached_ids


@torch.inference_mode()
def gerar_texto(
    model,
    tokenizer,
    prompt,
    max_tokens=80,
    temperature=0.65,
    top_k=40,
    top_p=0.9,
    min_p=0.05,
    rep_penalty=1.15,
    rep_window=64,
    no_repeat_ngram=0,
    seed=None,
    device=DEVICE,
    stream=True,
    stop_ids=None,
):
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if not tokens:
        if stream:
            print("Empty prompt.")
        return ""

    text, _ = gerar_from_ids(
        model=model,
        tokenizer=tokenizer,
        desired_ids=tokens,
        kv_cache=None,
        cached_ids=None,
        stop_ids=stop_ids,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        rep_penalty=rep_penalty,
        rep_window=rep_window,
        no_repeat_ngram=no_repeat_ngram,
        seed=seed,
        device=device,
        stream=stream,
        prefix_text=f"[WAR]: {prompt}" if stream else "",
    )
    return text


def main():
    parser = argparse.ArgumentParser(description="Interactive inference terminal for W.A.R.")
    parser.add_argument("--ckpt", default=CHECKPOINT_PATH, help="Path to .pt checkpoint")
    parser.add_argument(
        "--mode",
        default=PRECISION,
        choices=["bf16", "fp16", "fp32", "int8"],
        help="Inference precision (default: bf16)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Execution device (default: auto)",
    )
    parser.add_argument("--threads", type=int, default=NUM_THREADS, help="CPU threads")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--chat", action="store_true", help="Force ChatML mode (SFT)")
    mode_group.add_argument("--raw", action="store_true", help="Force raw completion mode (Base)")
    parser.add_argument("--system", default=None, help="Custom system prompt in ChatML mode")
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    model, tokenizer, meta = load_war_model(
        checkpoint_path=args.ckpt,
        precision=args.mode,
        device=device,
        num_threads=args.threads,
        verbose=True,
    )

    eos_id, im_start_id, im_end_id, nl_ids = get_special_token_ids(tokenizer)

    ckpt_name = os.path.basename(os.path.realpath(args.ckpt)).lower()
    chatml_detected = (
        meta.get("chat_format") == "chatml"
        or meta.get("sft_step", 0) > 0
        or "sft" in ckpt_name
    )
    is_bilingual = (
        "pt" in str(meta.get("lang", "")).lower()
        or meta.get("pt_pretrain_steps", 0) > 0
        or "pt" in ckpt_name
    )

    if args.chat:
        chat_mode = True
    elif args.raw:
        chat_mode = False
    else:
        chat_mode = chatml_detected

    system_prompt = (
        args.system
        if args.system is not None
        else (SYSTEM_PROMPT_BILINGUAL if is_bilingual else SYSTEM_PROMPT_EN)
    )

    cfg = {
        "max_tokens": 200 if chat_mode else 100,
        "temperature": 0.25 if chat_mode else 0.65,
        "top_k": 40,
        "top_p": 0.9,
        "min_p": 0.05,
        "rep_penalty": 1.15,
        "rep_window": 64,
        "no_repeat_ngram": 0,
        "seed": None,
    }

    history = [{"role": "system", "content": system_prompt}]
    session_kv_cache = model.init_kv_cache(CONTEXT_LENGTH, device=device)
    cached_ids = []

    mode_label = "ChatML (SFT)" if chat_mode else "Raw (Base)"
    print(f"\n<W.A.R. | {mode_label}>")
    print(
        "Commands: /chat | /raw | /reset | /system <txt> | /top5 <txt> | /ppl <txt> | "
        "/greedy | /temp <n> | /minp <n> | /pen <n> | /ngram <n> | /max <n> | /seed <n|none> | /config | /quit"
    )
    if chat_mode:
        print("Tip: /top5 Question || Answer prefix")

    while True:
        try:
            prompt_label = "\nYou: " if chat_mode else "\nPrompt: "
            entrada = input(prompt_label)
            cmd = entrada.strip()

            if not cmd:
                continue

            if cmd.lower() in ("/quit", "/exit"):
                print("Bye.")
                break

            if cmd.lower() == "/config":
                print("[CONFIG]", {"chat_mode": chat_mode, "system_prompt": system_prompt, **cfg})
                continue

            if cmd.lower() == "/reset":
                history = [{"role": "system", "content": system_prompt}]
                cached_ids = []
                print("History cleared.")
                continue

            if cmd.lower() == "/chat":
                chat_mode = True
                history = [{"role": "system", "content": system_prompt}]
                cached_ids = []
                cfg["temperature"] = 0.25
                cfg["max_tokens"] = 200
                print("ChatML mode enabled (temp=0.25, max_tokens=200).")
                continue

            if cmd.lower() == "/raw":
                chat_mode = False
                cached_ids = []
                cfg["temperature"] = 0.65
                cfg["max_tokens"] = 100
                print("Raw mode enabled (temp=0.65, max_tokens=100).")
                continue

            if cmd.lower().startswith("/system "):
                system_prompt = entrada[8:].strip()
                history = [{"role": "system", "content": system_prompt}]
                cached_ids = []
                print(f"System prompt updated: {system_prompt!r}")
                continue

            if cmd.lower() == "/greedy":
                if cfg["temperature"] == 0.0:
                    cfg["temperature"] = 0.25 if chat_mode else 0.65
                    cfg["rep_penalty"] = 1.15
                    print(f"Sampling enabled (temp={cfg['temperature']}, min_p={cfg['min_p']}, pen={cfg['rep_penalty']})")
                else:
                    cfg["temperature"] = 0.0
                    cfg["rep_penalty"] = 1.0
                    print("Greedy mode enabled (temp=0.0, rep_penalty=1.0)")
                continue

            if cmd.lower().startswith("/top5 "):
                texto = entrada[6:].replace("\\n", "\n")
                if chat_mode:
                    if "||" in texto:
                        user_part, assistant_prefix = texto.split("||", 1)
                        probe_msgs = history + [{"role": "user", "content": user_part.strip()}]
                        probe_ids = encode_chatml(
                            tokenizer, probe_msgs, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True
                        )
                        probe_ids.extend(tokenizer.encode(assistant_prefix.lstrip(), add_special_tokens=False))
                        label = f"ChatML({user_part.strip()!r} -> {assistant_prefix.lstrip()!r})"
                    else:
                        probe_msgs = history + [{"role": "user", "content": texto.strip()}]
                        probe_ids = encode_chatml(
                            tokenizer, probe_msgs, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True
                        )
                        label = f"ChatML({texto.strip()!r})"
                    inspecionar_top5_ids(model, tokenizer, probe_ids, label, device=device)
                else:
                    inspecionar_top5(model, tokenizer, texto, device=device)
                continue

            if cmd.lower().startswith("/ppl "):
                texto = entrada[5:].replace("\\n", "\n")
                calcular_perplexidade(model, tokenizer, texto, device=device)
                continue

            if cmd.lower().startswith("/temp "):
                cfg["temperature"] = float(cmd.split()[1])
                print(f"temperature = {cfg['temperature']}")
                continue

            if cmd.lower().startswith("/minp "):
                cfg["min_p"] = float(cmd.split()[1])
                print(f"min_p = {cfg['min_p']}")
                continue

            if cmd.lower().startswith("/pen "):
                cfg["rep_penalty"] = float(cmd.split()[1])
                print(f"rep_penalty = {cfg['rep_penalty']}")
                continue

            if cmd.lower().startswith("/ngram "):
                cfg["no_repeat_ngram"] = int(cmd.split()[1])
                print(f"no_repeat_ngram = {cfg['no_repeat_ngram']}")
                continue

            if cmd.lower().startswith("/max "):
                cfg["max_tokens"] = int(cmd.split()[1])
                print(f"max_tokens = {cfg['max_tokens']}")
                continue

            if cmd.lower().startswith("/seed "):
                val = cmd.split()[1].lower()
                cfg["seed"] = None if val in ("none", "off") else int(val)
                print(f"seed = {cfg['seed']}")
                continue

            prompt_formatado = entrada.replace("\\n", "\n")

            if chat_mode:
                history.append({"role": "user", "content": prompt_formatado})
                desired_ids = encode_chatml(
                    tokenizer, history, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True
                )
                max_prompt_tokens = max(64, CONTEXT_LENGTH - min(cfg["max_tokens"], 256))
                while len(desired_ids) > max_prompt_tokens and len(history) > 2:
                    history.pop(1)
                    if len(history) > 2 and history[1]["role"] == "assistant":
                        history.pop(1)
                    desired_ids = encode_chatml(
                        tokenizer, history, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True
                    )

                final_text, cached_ids = gerar_from_ids(
                    model=model,
                    tokenizer=tokenizer,
                    desired_ids=desired_ids,
                    kv_cache=session_kv_cache,
                    cached_ids=cached_ids,
                    stop_ids=(im_end_id, eos_id),
                    device=device,
                    stream=True,
                    prefix_text="W.A.R.: ",
                    **cfg,
                )
                if final_text.strip():
                    history.append({"role": "assistant", "content": final_text.strip()})
                else:
                    history.pop()
            else:
                tokens = tokenizer.encode(prompt_formatado, add_special_tokens=False)
                if not tokens:
                    continue
                cached_ids = []
                gerar_from_ids(
                    model=model,
                    tokenizer=tokenizer,
                    desired_ids=tokens,
                    kv_cache=session_kv_cache,
                    cached_ids=[],
                    stop_ids=(eos_id,),
                    device=device,
                    stream=True,
                    prefix_text=f"[WAR]: {prompt_formatado}",
                    **cfg,
                )

        except EOFError:
            break

        except KeyboardInterrupt:
            print("\nInterrupted.")
            break

        except Exception as e:
            print("\n[ERROR]", repr(e))


if __name__ == "__main__":
    main()
