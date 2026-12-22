import argparse
import gc
import os
import struct
import time
import numpy as np
import torch

WAR_MAGIC = 0x38524157  # "WAR8"
WAR_VERSION = 1
WAR_QK = 32


def write_aligned(f, data_bytes):
    pos = f.tell()
    pad = (-pos) & 63
    if pad:
        f.write(b"\x00" * pad)
    f.write(data_bytes)


def write_f32(f, tensor):
    arr = tensor.detach().float().contiguous().numpy()
    write_aligned(f, arr.tobytes())


def write_q8(f, tensor):
    """Quantiza matriz [rows, cols] em Q8_0 (blocos de 32 pesos, simetrico)."""
    arr = tensor.detach().float().contiguous().numpy()
    rows, cols = arr.shape
    assert cols % WAR_QK == 0, f"cols={cols} precisa ser multiplo de {WAR_QK}"

    blocks = arr.reshape(rows, cols // WAR_QK, WAR_QK)
    amax = np.max(np.abs(blocks), axis=-1)  # [rows, cols/32]
    scales = (amax / 127.0).astype(np.float32)

    inv_scales = np.where(scales > 0.0, 1.0 / scales, 0.0).astype(np.float32)
    qs = np.rint(blocks * inv_scales[..., None]).clip(-127, 127).astype(np.int8)

    write_aligned(f, scales.tobytes())
    write_aligned(f, qs.reshape(rows, cols).tobytes())


def export_checkpoint(ckpt_path, out_path):
    t0 = time.perf_counter()
    print(f"Lendo checkpoint (mmap): {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)

    step = int(ck.get("step", 0)) if isinstance(ck, dict) else 0
    val_loss = float(ck.get("val_loss", 0.0)) if isinstance(ck, dict) else 0.0
    sft_step = int(ck.get("sft_step", 0)) if isinstance(ck, dict) else 0
    chat_format = str(ck.get("chat_format", "")).lower() if isinstance(ck, dict) else ""
    chat_format_id = 1 if chat_format == "chatml" else 0
    lang = str(ck.get("lang", "")).lower() if isinstance(ck, dict) else ""
    lang_id = 1 if "pt" in lang else 0
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck

    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}

    vocab_size, d_model = sd["token_emb.weight"].shape
    hidden_dim = sd["blocks.0.ffn.w1.weight"].shape[0]
    n_blocks = 0
    while f"blocks.{n_blocks}.ln1.weight" in sd:
        n_blocks += 1

    n_heads = 12
    context_length = 2048
    rope_base = 10000.0
    rms_eps = 1e-6

    sft_info = f" | SFT={sft_step:,} ({chat_format})" if sft_step > 0 or chat_format_id else ""
    lang_info = f" | lang={lang}" if lang else ""
    print(
        f"Arquitetura: step={step:,}{sft_info}{lang_info} | val_loss={val_loss:.4f} | "
        f"L={n_blocks}, D={d_model}, H={n_heads}, F={hidden_dim}, V={vocab_size}"
    )

    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        header = struct.pack(
            "<IIiiiiiiiifffIII",
            WAR_MAGIC,
            WAR_VERSION,
            d_model,
            n_heads,
            n_blocks,
            hidden_dim,
            vocab_size,
            context_length,
            WAR_QK,
            step,
            val_loss,
            rope_base,
            rms_eps,
            chat_format_id,
            sft_step,
            lang_id,
        )
        assert len(header) == 64
        f.write(header)

        print("   Quantizando token_emb / lm_head (Weight Tying)...")
        write_q8(f, sd["token_emb.weight"])

        for l in range(n_blocks):
            if l % 5 == 0 or l == n_blocks - 1:
                print(f"   Quantizando bloco {l + 1}/{n_blocks}...")
            p = f"blocks.{l}"
            write_f32(f, sd[f"{p}.ln1.weight"])
            write_q8(f, sd[f"{p}.mha.q_proj.weight"])
            write_f32(f, sd[f"{p}.mha.q_proj.bias"])
            write_q8(f, sd[f"{p}.mha.k_proj.weight"])
            write_f32(f, sd[f"{p}.mha.k_proj.bias"])
            write_q8(f, sd[f"{p}.mha.v_proj.weight"])
            write_f32(f, sd[f"{p}.mha.v_proj.bias"])
            write_q8(f, sd[f"{p}.mha.out_proj.weight"])
            write_f32(f, sd[f"{p}.mha.out_proj.bias"])

            write_f32(f, sd[f"{p}.ln2.weight"])
            write_q8(f, sd[f"{p}.ffn.w1.weight"])
            write_q8(f, sd[f"{p}.ffn.w2.weight"])
            write_q8(f, sd[f"{p}.ffn.w3.weight"])

        write_f32(f, sd["ln_f.weight"])

    os.replace(tmp_path, out_path)
    del ck, sd
    gc.collect()

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"Exportado em {time.perf_counter() - t0:.2f}s -> {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exporta checkpoint W.A.R. (.pt) para binario Q8_0 (.bin)")
    parser.add_argument(
        "--ckpt",
        default="/home/war/Documents/AI/WAR/checkpoints/WAR_receptor_novo_backup.pt",
    )
    parser.add_argument(
        "--out",
        default="/home/war/aprendendo_c/war_engine/war_q8.bin",
    )
    args = parser.parse_args()
    export_checkpoint(args.ckpt, args.out)
