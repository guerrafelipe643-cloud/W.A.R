import argparse
import gc
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer


CHECKPOINT_PATH = "models/WAR_receptor.pt"

TOKENIZER_NAME = "Qwen/Qwen2.5-1.5B"
DEVICE = torch.device("cpu")

PRECISION = "bf16"

D_MODEL = 1536
CONTEXT_LENGTH = 2048
N_HEADS = 12
N_BLOCKS = 20
VOCAB_SIZE = 151665
NUM_THREADS = 6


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


def load_war_model(
    checkpoint_path=CHECKPOINT_PATH,
    precision=PRECISION,
    device=DEVICE,
    num_threads=NUM_THREADS,
    verbose=True,
):
    precision = precision.lower()
    if precision not in ("fp32", "bf16", "fp16", "int8"):
        raise ValueError(f"Precisão inválida: {precision}. Use fp32, bf16, fp16 ou int8.")

    torch.set_num_threads(num_threads)
    try:
        torch.set_num_interop_threads(2)
    except RuntimeError:
        pass

    if verbose:
        print("🚀 Inicializando W.A.R.")
        print(f"Dispositivo: {device} | Threads: {num_threads} | PyTorch: {torch.__version__}")
        print("\nCarregando tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=True)

    if verbose:
        print(f"Tokens do tokenizer: {len(tokenizer)} | EOS: {tokenizer.eos_token_id}")
        print("\nConstruindo arquitetura e lendo checkpoint...")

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
        for key in ("step", "val_loss"):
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
        if verbose:
            print("⚠️  Aplicando INT8 dinâmico (rápido, mas KL ~0.32 — prefira bf16/fp16 para qualidade).")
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
        print("\n✅ W.A.R. carregado!")
        if "step" in meta:
            print(f"Checkpoint Step: {meta['step']:,}")
        if "val_loss" in meta:
            print(f"Checkpoint Val Loss: {meta['val_loss']:.4f} (PPL: {math.exp(meta['val_loss']):.2f})")
        print(f"Modo: {precision.upper()} + KV-Cache | Contexto máximo: {CONTEXT_LENGTH}")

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
def inspecionar_top5(model, tokenizer, prompt, k=5, device=DEVICE):
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if not tokens:
        print("Prompt vazio.")
        return

    tokens = tokens[-CONTEXT_LENGTH:]
    idx = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)
    logits = model(idx)[:, -1, :].float()
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()

    entropy_bits = -(probs * log_probs).sum(dim=-1).item() / math.log(2)
    top_probs, top_ids = torch.topk(probs[0], k)

    print(f"\n[TOP-{k}] Próximo token após {repr(prompt)} (Entropia: {entropy_bits:.2f} bits):")
    for p, tid in zip(top_probs, top_ids):
        tok_str = tokenizer.decode([tid.item()])
        print(f"  {repr(tok_str):20s} -> {p.item() * 100:6.2f}%")
    print("-" * 60)


@torch.inference_mode()
def calcular_perplexidade(model, tokenizer, texto, device=DEVICE):
    tokens = tokenizer.encode(texto, add_special_tokens=False)
    if len(tokens) < 2:
        print("Precisa de pelo menos 2 tokens para calcular perplexidade.")
        return None

    tokens = tokens[-CONTEXT_LENGTH:]
    idx = torch.tensor(tokens[:-1], dtype=torch.long, device=device).unsqueeze(0)
    targets = torch.tensor(tokens[1:], dtype=torch.long, device=device)

    logits = model(idx, return_all_logits=True)[0].float()
    nll = F.cross_entropy(logits, targets, reduction="mean").item()
    ppl = math.exp(min(nll, 50.0))

    print(f"\n[PPL] {len(tokens)} tokens | NLL: {nll:.4f} | Perplexidade: {ppl:.2f}")
    print("-" * 60)
    return nll, ppl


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
):
    if temperature < 0:
        raise ValueError("Temperature não pode ser negativa (use 0 para greedy).")
    if rep_penalty <= 0:
        raise ValueError("rep_penalty precisa ser positiva.")

    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if not tokens:
        if stream:
            print("Prompt vazio.")
        return ""

    if max(tokens) >= VOCAB_SIZE:
        raise ValueError("O tokenizer produziu um ID fora do vocabulário do checkpoint.")

    if len(tokens) > CONTEXT_LENGTH:
        tokens = tokens[-CONTEXT_LENGTH:]

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

    prompt_len = len(tokens)
    max_cache_len = min(CONTEXT_LENGTH, prompt_len + max_tokens)
    kv_cache = model.init_kv_cache(max_cache_len, device=device)
    eos_id = tokenizer.eos_token_id

    idx = torch.tensor(tokens, dtype=torch.long, device=device).unsqueeze(0)

    if stream:
        print(f"[WAR]: {prompt}", end="", flush=True)

    t_prefill_start = time.perf_counter()
    logits = model(idx, kv_cache=kv_cache, start_pos=0)[:, -1, :].float()
    t_prefill = time.perf_counter() - t_prefill_start

    cur_pos = prompt_len
    generated = []
    prev_text = ""
    next_token = None

    t_decode_start = time.perf_counter()

    for step in range(max_tokens):
        if step > 0:
            if cur_pos >= CONTEXT_LENGTH:
                break
            logits = model(next_token, kv_cache=kv_cache, start_pos=cur_pos)[:, -1, :].float()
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
        if token_id == eos_id:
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
            f"Prefill: {t_prefill:.2f}s | "
            f"Decode: {t_decode:.2f}s ({speed:.2f} tok/s)"
        )
        print("-" * 60)

    return final_text


def main():
    parser = argparse.ArgumentParser(description="Terminal interativo de inferência do W.A.R.")
    parser.add_argument("--ckpt", default=CHECKPOINT_PATH, help="Caminho do checkpoint .pt")
    parser.add_argument(
        "--mode",
        default=PRECISION,
        choices=["bf16", "fp16", "fp32", "int8"],
        help="Precisão na CPU (padrão: bf16)",
    )
    parser.add_argument("--threads", type=int, default=NUM_THREADS, help="Núcleos físicos da CPU")
    args = parser.parse_args()

    model, tokenizer, _ = load_war_model(
        checkpoint_path=args.ckpt,
        precision=args.mode,
        device=DEVICE,
        num_threads=args.threads,
        verbose=True,
    )

    cfg = {
        "max_tokens": 80,
        "temperature": 0.65,
        "top_k": 40,
        "top_p": 0.9,
        "min_p": 0.05,
        "rep_penalty": 1.15,
        "rep_window": 64,
        "no_repeat_ngram": 0,
        "seed": None,
    }

    print("\n<W.A.R (chat-test)>")
    print(
        "Comandos: /top5 <texto> | /ppl <texto> | /greedy | /temp <n> | "
        "/minp <n> | /pen <n> | /ngram <n> | /max <n> | /seed <n|none> | /config | /quit"
    )
    print("Dica: use \\n no prompt para quebra de linha (ex: def fib(n):\\n    )")

    while True:
        try:
            entrada = input("\ndigite o prompt: ")
            cmd = entrada.strip()

            if not cmd:
                continue

            if cmd.lower() == "/quit":
                print("Encerrando W.A.R.")
                break

            if cmd.lower() == "/config":
                print("[CONFIG]", cfg)
                continue

            if cmd.lower() == "/greedy":
                if cfg["temperature"] == 0.0:
                    cfg["temperature"] = 0.65
                    cfg["rep_penalty"] = 1.15
                    print("🎲 Modo amostragem ativado (temp=0.65, min_p=0.05, rep_penalty=1.15)")
                else:
                    cfg["temperature"] = 0.0
                    cfg["rep_penalty"] = 1.0
                    print("🎯 Modo greedy puro ativado (temp=0.0, rep_penalty=1.0)")
                continue

            if cmd.lower().startswith("/top5 "):
                texto = entrada[6:].replace("\\n", "\n")
                inspecionar_top5(model, tokenizer, texto, device=DEVICE)
                continue

            if cmd.lower().startswith("/ppl "):
                texto = entrada[5:].replace("\\n", "\n")
                calcular_perplexidade(model, tokenizer, texto, device=DEVICE)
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
            gerar_texto(model, tokenizer, prompt_formatado, device=DEVICE, **cfg)

        except KeyboardInterrupt:
            print("\nInterrompido.")
            break

        except Exception as e:
            print("\n[ERRO]", repr(e))


if __name__ == "__main__":
    main()
