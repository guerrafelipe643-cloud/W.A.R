import argparse
import ctypes
import glob
import math
import os
import time
from pathlib import Path

from tokenizers import Tokenizer

ENGINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = ENGINE_DIR.parent
LIB_PATH = ENGINE_DIR / "libwar_engine.so"
DEFAULT_BIN_CANDIDATES = [
    REPO_ROOT / "models" / "war_q8_34800_pt_sft.bin",
    ENGINE_DIR / "war_q8.bin",
]
DEFAULT_BIN = next((p for p in DEFAULT_BIN_CANDIDATES if p.exists()), DEFAULT_BIN_CANDIDATES[0])
DEFAULT_THREADS = max(1, min(8, os.cpu_count() or 4))

SYSTEM_PROMPT_EN = (
    "You are W.A.R., a helpful, honest, and concise AI assistant created by A.Dynamics."
)
SYSTEM_PROMPT_BILINGUAL = (
    "Você é o W.A.R., um assistente de IA open-source, claro, honesto e prestativo "
    "criado por Felipe (A.Dynamics). Responda no mesmo idioma do usuário."
)


class WarHeader(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("d_model", ctypes.c_int32),
        ("n_heads", ctypes.c_int32),
        ("n_blocks", ctypes.c_int32),
        ("hidden_dim", ctypes.c_int32),
        ("vocab_size", ctypes.c_int32),
        ("context_length", ctypes.c_int32),
        ("group_size", ctypes.c_int32),
        ("step", ctypes.c_int32),
        ("val_loss", ctypes.c_float),
        ("rope_base", ctypes.c_float),
        ("rms_eps", ctypes.c_float),
        ("reserved", ctypes.c_uint32 * 3),
    ]


def load_c_library():
    if not LIB_PATH.exists():
        raise FileNotFoundError(
            f"Biblioteca compilada nao encontrada em {LIB_PATH}.\n"
            "Compile o motor C primeiro com: make -C engine"
        )
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.war_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.war_load.restype = ctypes.c_void_p
    lib.war_free.argtypes = [ctypes.c_void_p]
    lib.war_free.restype = None
    lib.war_get_header.argtypes = [ctypes.c_void_p]
    lib.war_get_header.restype = WarHeader
    lib.war_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.war_forward_token.restype = ctypes.POINTER(ctypes.c_float)
    lib.war_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    lib.war_prefill.restype = ctypes.POINTER(ctypes.c_float)
    lib.war_sample.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.war_sample.restype = ctypes.c_int
    return lib


def load_qwen_tokenizer():
    local_candidates = [
        ENGINE_DIR / "tokenizer.json",
        REPO_ROOT / "models" / "tokenizer.json",
    ]
    for cand in local_candidates:
        if cand.exists():
            return Tokenizer.from_file(str(cand))

    pattern = os.path.expanduser(
        "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/*/tokenizer.json"
    )
    matches = sorted(glob.glob(pattern))
    if matches:
        return Tokenizer.from_file(matches[-1])

    print("Baixando tokenizer.json de Qwen/Qwen2.5-1.5B (~7 MB, apenas na primeira vez)...")
    return Tokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")


def encode_chatml(tok, messages, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True):
    ids = []
    for msg in messages:
        ids.append(im_start_id)
        ids.extend(tok.encode(f"{msg['role']}\n", add_special_tokens=False).ids)
        ids.extend(tok.encode(msg["content"], add_special_tokens=False).ids)
        ids.append(im_end_id)
        ids.extend(nl_ids)
    if add_assistant_prefix:
        ids.append(im_start_id)
        ids.extend(tok.encode("assistant\n", add_special_tokens=False).ids)
    return ids


def common_prefix_len(a, b):
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def inspect_top_k(lib, model, hdr, tok, ids, label, k=5):
    """Calcula e imprime as Top-K probabilidades e entropia (bits) sem usar PyTorch."""
    if not ids:
        print("Texto vazio para /top5.")
        return
    if len(ids) >= hdr.context_length:
        ids = ids[-(hdr.context_length - 1) :]

    arr = (ctypes.c_int * len(ids))(*ids)
    logits_ptr = lib.war_prefill(model, arr, len(ids), 0)
    if not logits_ptr:
        print("Erro no prefill para /top5.")
        return

    vocab = hdr.vocab_size
    logits = [logits_ptr[i] for i in range(vocab)]
    max_l = max(logits)
    exps = [math.exp(v - max_l) for v in logits]
    sum_e = sum(exps)
    probs = [e / sum_e for e in exps]

    entropy_bits = -sum(p * math.log2(p) for p in probs if p > 1e-12)
    top_ids = sorted(range(vocab), key=probs.__getitem__, reverse=True)[:k]

    print(f"\n[TOP-{k}] Próximo token após {label} (Entropia: {entropy_bits:.2f} bits):")
    for tid in top_ids:
        piece = tok.decode([tid], skip_special_tokens=False)
        print(f"  {piece!r:22s} (id={tid:6d}) -> {probs[tid] * 100:6.2f}%")
    print("-" * 60)


def parse_args():
    parser = argparse.ArgumentParser(description="Chat interativo do W.A.R. no motor C Q8_0.")
    parser.add_argument("bin_path", nargs="?", default=str(DEFAULT_BIN))
    parser.add_argument("threads", nargs="?", type=int, default=DEFAULT_THREADS)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--chat", action="store_true", help="Forca modo ChatML (SFT)")
    mode_group.add_argument("--raw", action="store_true", help="Forca modo texto puro (base)")
    parser.add_argument("--system", default=None, help="System prompt no modo ChatML")
    return parser.parse_args()


def main():
    args = parse_args()
    bin_path = args.bin_path
    threads = args.threads

    if not os.path.exists(bin_path):
        raise FileNotFoundError(
            f"Arquivo de pesos nao encontrado: {bin_path}\n"
            "Baixe os pesos Q8_0 bilingues (859 MB) com:\n"
            "  curl -L -o models/war_q8_34800_pt_sft.bin "
            "https://huggingface.co/FelipeWarOFC/WAR/resolve/main/war_q8_34800_pt_sft.bin"
        )

    t0 = time.perf_counter()
    tok = load_qwen_tokenizer()
    token_to_id = getattr(tok, "token_to_id", None)
    eos_id = token_to_id("<|endoftext|>") if callable(token_to_id) else None
    if eos_id is None:
        eos_id = 151643
    im_start_id = token_to_id("<|im_start|>") if callable(token_to_id) else None
    if im_start_id is None:
        im_start_id = 151644
    im_end_id = token_to_id("<|im_end|>") if callable(token_to_id) else None
    if im_end_id is None:
        im_end_id = 151645
    nl_ids = tok.encode("\n", add_special_tokens=False).ids

    lib = load_c_library()
    model = lib.war_load(bin_path.encode("utf-8"), 2048, threads)
    if not model:
        raise RuntimeError(f"Falha ao carregar {bin_path}")
    hdr = lib.war_get_header(model)
    dt_boot = time.perf_counter() - t0

    real_name = os.path.basename(os.path.realpath(bin_path)).lower()
    chatml_detected = (hdr.reserved[0] == 1) or ("sft" in real_name)
    sft_step = hdr.reserved[1]
    is_bilingual = (hdr.reserved[2] == 1) or ("pt" in real_name)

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

    mode_label = "ChatML (SFT)" if chat_mode else "Raw (Base)"
    sft_str = f" | SFT: {sft_step:,}" if sft_step > 0 else ""
    lang_str = " | PT-BR+EN" if is_bilingual else ""

    print(f"W.A.R. C Engine pronto em {dt_boot:.2f}s! (ZERO PyTorch no runtime!)")
    print(
        f"   Base Step: {hdr.step:,}{sft_str}{lang_str} | Val Loss: {hdr.val_loss:.4f} | "
        f"Modo: {mode_label} | Q8_0 AVX2+FMA | Threads: {threads}"
    )
    print(
        "Comandos: /top5 <txt> | /reset | /chat | /raw | /system <txt> | /greedy | "
        "/temp <n> | /minp <n> | /pen <n> | /max <n> | /seed <n|none> | /quit"
    )
    if chat_mode:
        print("Dica /top5 no ChatML: /top5 Pergunta || Prefixo da resposta")

    cfg = {
        "max_tokens": 200 if chat_mode else 100,
        "temperature": 0.25 if chat_mode else 0.65,
        "top_k": 40,
        "top_p": 0.9,
        "min_p": 0.05,
        "rep_penalty": 1.15,
        "seed": None,
    }

    history = [{"role": "system", "content": system_prompt}]
    cached_ids = []

    try:
        while True:
            prompt_label = "\nVocê: " if chat_mode else "\ndigite o prompt: "
            try:
                entrada = input(prompt_label)
            except EOFError:
                break

            cmd = entrada.strip()
            if not cmd:
                continue
            if cmd.lower() in ("/quit", "/exit"):
                break
            if cmd.lower() == "/reset":
                history = [{"role": "system", "content": system_prompt}]
                cached_ids = []
                print("Histórico zerado.")
                continue
            if cmd.lower() == "/chat":
                chat_mode = True
                history = [{"role": "system", "content": system_prompt}]
                cached_ids = []
                cfg["temperature"] = 0.25
                cfg["max_tokens"] = 200
                print("Modo ChatML (SFT multi-turno) ativado (temp=0.25, pen=1.15).")
                continue
            if cmd.lower() == "/raw":
                chat_mode = False
                cached_ids = []
                cfg["temperature"] = 0.65
                cfg["max_tokens"] = 100
                print("Modo Raw (base completions) ativado (temp=0.65, pen=1.15).")
                continue
            if cmd.lower().startswith("/system "):
                system_prompt = entrada[8:].strip()
                history = [{"role": "system", "content": system_prompt}]
                cached_ids = []
                print(f"System prompt atualizado e histórico zerado: {system_prompt!r}")
                continue
            if cmd.lower().startswith("/top5 "):
                texto = entrada[6:].replace("\\n", "\n")
                # /top5 sobrescreve o KV-cache em C, então zeramos cached_ids para sincronizar
                cached_ids = []
                if chat_mode:
                    if "||" in texto:
                        user_part, assistant_prefix = texto.split("||", 1)
                        user_part = user_part.strip()
                        assistant_prefix = assistant_prefix.lstrip()
                        probe_msgs = history + [{"role": "user", "content": user_part}]
                        probe_ids = encode_chatml(
                            tok, probe_msgs, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True
                        )
                        probe_ids.extend(tok.encode(assistant_prefix, add_special_tokens=False).ids)
                        label = f"ChatML({user_part!r} -> {assistant_prefix!r})"
                    else:
                        probe_msgs = history + [{"role": "user", "content": texto.strip()}]
                        probe_ids = encode_chatml(
                            tok, probe_msgs, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True
                        )
                        label = f"ChatML({texto.strip()!r})"
                else:
                    probe_ids = tok.encode(texto, add_special_tokens=False).ids
                    label = repr(texto)
                inspect_top_k(lib, model, hdr, tok, probe_ids, label, k=5)
                continue
            if cmd.lower() == "/greedy":
                if cfg["temperature"] == 0.0:
                    cfg["temperature"] = 0.25 if chat_mode else 0.65
                    print(
                        f"Amostragem ativada (temp={cfg['temperature']}, "
                        f"min_p={cfg['min_p']}, pen={cfg['rep_penalty']})"
                    )
                else:
                    cfg["temperature"] = 0.0
                    print(
                        f"Greedy ativado (temp=0.0, pen={cfg['rep_penalty']}; "
                        "use /pen 1.0 se quiser sem penalidade de repetição)"
                    )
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
            if cmd.lower().startswith("/max "):
                cfg["max_tokens"] = int(cmd.split()[1])
                print(f"max_tokens = {cfg['max_tokens']}")
                continue
            if cmd.lower().startswith("/seed "):
                val = cmd.split()[1].lower()
                cfg["seed"] = None if val in ("none", "off") else int(val)
                print(f"seed = {cfg['seed']}")
                continue

            prompt = entrada.replace("\\n", "\n")

            if chat_mode:
                history.append({"role": "user", "content": prompt})
                desired_ids = encode_chatml(
                    tok, history, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True
                )
                # Remove os turnos mais antigos se o contexto ficar apertado
                max_prompt_tokens = max(64, hdr.context_length - min(cfg["max_tokens"], 256))
                while len(desired_ids) > max_prompt_tokens and len(history) > 2:
                    history.pop(1)
                    if len(history) > 2 and history[1]["role"] == "assistant":
                        history.pop(1)
                    desired_ids = encode_chatml(
                        tok, history, im_start_id, im_end_id, nl_ids, add_assistant_prefix=True
                    )
                if len(desired_ids) >= hdr.context_length:
                    desired_ids = desired_ids[-(hdr.context_length - 1) :]

                # Reaproveita o prefixo que já está no KV-cache em C
                common = min(common_prefix_len(cached_ids, desired_ids), len(desired_ids) - 1)
                delta_ids = desired_ids[common:]
                start_pos = common
                stop_ids = (im_end_id, eos_id)
            else:
                desired_ids = tok.encode(prompt, add_special_tokens=False).ids
                if not desired_ids:
                    continue
                if len(desired_ids) >= hdr.context_length:
                    desired_ids = desired_ids[-(hdr.context_length - 1) :]
                delta_ids = desired_ids
                start_pos = 0
                cached_ids = []
                stop_ids = (eos_id,)

            arr = (ctypes.c_int * len(delta_ids))(*delta_ids)
            t_pre = time.perf_counter()
            logits = lib.war_prefill(model, arr, len(delta_ids), start_pos)
            t_pre = time.perf_counter() - t_pre

            if not logits:
                print("Erro no prefill (contexto excedido). Use /reset.")
                if chat_mode:
                    history.pop()
                cached_ids = []
                continue

            cached_ids = list(desired_ids)
            pos = len(cached_ids)

            if chat_mode:
                print("W.A.R.: ", end="", flush=True)
            else:
                print(f"[WAR-C]: {prompt}", end="", flush=True)

            seed_val = cfg["seed"] if cfg["seed"] is not None else (time.time_ns() & 0xFFFFFFFFFFFFFFFF)
            rng = ctypes.c_uint64(seed_val)
            generated = []
            prev_text = ""

            t_dec = time.perf_counter()
            for step in range(cfg["max_tokens"]):
                if step > 0:
                    if pos >= hdr.context_length:
                        break
                    last_tok = generated[-1]
                    logits = lib.war_forward_token(model, last_tok, pos, 1)
                    if not logits:
                        break
                    cached_ids.append(last_tok)
                    pos += 1

                recent = generated[-64:]
                rec_arr = (ctypes.c_int * len(recent))(*recent) if recent else None

                nxt = lib.war_sample(
                    model,
                    logits,
                    rec_arr,
                    len(recent),
                    cfg["temperature"],
                    cfg["top_k"],
                    cfg["top_p"],
                    cfg["min_p"],
                    cfg["rep_penalty"],
                    ctypes.byref(rng),
                )
                if nxt in stop_ids:
                    break
                generated.append(nxt)

                full = tok.decode(generated, skip_special_tokens=True)
                if not full.endswith("\ufffd"):
                    delta = full[len(prev_text) :]
                    if delta:
                        print(delta, end="", flush=True)
                        prev_text = full

            final = tok.decode(generated, skip_special_tokens=True) if generated else ""
            if len(final) > len(prev_text):
                print(final[len(prev_text) :], end="", flush=True)

            if chat_mode:
                if final.strip():
                    history.append({"role": "assistant", "content": final.strip()})
                else:
                    history.pop()

            t_dec = time.perf_counter() - t_dec
            speed = len(generated) / t_dec if t_dec > 0 else 0.0
            cache_info = f" | ctx {pos}/{hdr.context_length}" if chat_mode else ""
            print(
                f"\n\n[C-ENGINE] {len(generated)} tokens | "
                f"Prefill({len(delta_ids)}t): {t_pre:.2f}s | Decode: {t_dec:.2f}s ({speed:.2f} tok/s){cache_info}"
            )
            print("-" * 60)
    except KeyboardInterrupt:
        print("\nInterrompido.")
    finally:
        lib.war_free(model)


if __name__ == "__main__":
    main()
