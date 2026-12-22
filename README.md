# W.A.R. — 800M Bilingual LLM From Scratch (PyTorch + Pure C Inference Engine)

**W.A.R.** is an open-source, from-scratch ~800M parameter autoregressive language model (and planned tri-modular safety architecture: Promoter, Receptors, Judge) built by **Felipe (A.Dynamics)**.

Right now, the first trained Receptor (`799.37M` parameters) is available — pre-trained from scratch on **4.56 billion tokens** (`FineWeb-Edu`, step `34,800`) and post-trained with bilingual **PT-BR / EN** ChatML SFT. It ships with both:
- A **zero-PyTorch C11 inference engine** (`engine/`) using **Q8_0 quantization**, **AVX2 + FMA**, **OpenMP**, `mmap`, and an incremental **KV-cache** (~35–40 tok/s on a 6-core Ryzen 5 5600GT CPU, < 1 GB RAM).
- A **pure PyTorch inference & training pipeline** (`forward/` and `training/`) for Colab, Kaggle T4x2, Kaggle TPU v5e-8, and Modal.

---

## Quickstart — Run Locally on CPU (~38 tok/s, No PyTorch Needed)

Works on Linux (x86_64 with AVX2+FMA, or scalar fallback on other CPUs). Requirements: `gcc` or `clang` with OpenMP, `make`, `curl`, and Python 3.

```bash
# 1. Clone the repository
git clone https://github.com/guerrafelipe643-cloud/W.A.R.git
cd W.A.R

# 2. Compile the C inference engine (builds engine/libwar_engine.so)
make -C engine

# 3. Download the bilingual Q8_0 weights (~859 MB) from Hugging Face
curl -L -o models/war_q8_34800_pt_sft.bin \
  https://huggingface.co/FelipeWarOFC/WAR/resolve/main/war_q8_34800_pt_sft.bin

# 4. Install only the tokenizer library (no PyTorch!) and start chatting
python3 -m venv .venv
source .venv/bin/activate
pip install tokenizers
python3 engine/war_chat.py models/war_q8_34800_pt_sft.bin
```

> On the first run, `war_chat.py` automatically downloads only the Qwen2.5 `tokenizer.json` (~7 MB).

### Example Output (CPU Only, Ryzen 5 5600GT)

```text
Você: Qual a capital da França?
W.A.R.: A capital da França é Paris.

[C-ENGINE] 8 tokens | Prefill(17t): 0.08s | Decode: 0.21s (38.62 tok/s) | ctx 115/2048
------------------------------------------------------------

Você: What is the capital of Japan?
W.A.R.: The capital of Japan is Tokyo.

[C-ENGINE] 7 tokens | Prefill(17t): 0.08s | Decode: 0.18s (39.88 tok/s) | ctx 139/2048
```

---

## Alternative — Run with PyTorch (CPU or CUDA GPU)

If you want to run the BF16 `.pt` checkpoint directly in PyTorch:

```bash
curl -L -o models/WAR_receptor_pt_sft_bf16.pt \
  https://huggingface.co/FelipeWarOFC/WAR/resolve/main/WAR_receptor_pt_sft_bf16.pt

python3 -m venv .venv
source .venv/bin/activate
pip install torch transformers
python3 forward/W.A.R-tests.py --ckpt models/WAR_receptor_pt_sft_bf16.pt
```

To convert any `.pt` checkpoint into a Q8_0 `.bin` file for the C engine:

```bash
python3 engine/export_war.py models/WAR_receptor_pt_sft_bf16.pt models/war_q8_34800_pt_sft.bin
```

---

## Interactive Chat Commands

Both `engine/war_chat.py` and `forward/W.A.R-tests.py` auto-detect ChatML SFT vs. raw base checkpoints and support multi-turn KV-cache reuse plus live controls:

| Command | Description |
| :--- | :--- |
| `/reset` | Clear conversation history and KV-cache |
| `/chat` / `/raw` | Switch between ChatML assistant mode and raw text completion |
| `/system <text>` | Set a custom system prompt |
| `/top5 <text>` | Inspect the top-5 next-token probabilities and entropy (in bits) |
| `/greedy` | Toggle greedy decoding (`temp=0.0`) vs. sampling |
| `/temp <n>` | Set sampling temperature (e.g. `/temp 0.25`) |
| `/minp <n>` | Set min-p threshold (e.g. `/minp 0.05`) |
| `/pen <n>` | Set repetition penalty (e.g. `/pen 1.15`) |
| `/max <n>` | Set max generated tokens per turn |
| `/seed <n\|none>` | Fix or randomize RNG seed |
| `/quit` | Exit |

---

## Architecture & How It Works

W.A.R. is a decoder-only Transformer written directly in pure PyTorch (no Hugging Face `AutoModel` wrappers):

```text
Input Token IDs (Qwen2.5 BPE, vocab 151,665)
  -> Token Embedding (151,665 x 1,536, weight-tied with LM Head)
  -> 20x TransformerBlock:
       x = x + MultiHeadAttention(RMSNorm(x))   # 12 heads, d_head=128, RoPE
       x = x + SwiGLUFFN(RMSNorm(x))            # 1,536 -> 4,096 -> 1,536
  -> Final RMSNorm
  -> Tied Linear LM Head -> Logits (151,665)
```

### Hyperparameters

| Parameter | Value |
| :--- | :--- |
| Unique parameters | `799.37M` |
| Architecture | Decoder-only Transformer (Pre-RMSNorm, RoPE, SwiGLU, Weight Tying) |
| `d_model` | `1536` |
| `n_blocks` (layers) | `20` |
| `n_heads` / `d_head` | `12` / `128` |
| `SwiGLU hidden_dim` | `4096` |
| `context_length` | `2048` |
| Tokenizer | `Qwen/Qwen2.5-1.5B` (`151,665` tokens) |
| Pre-training | `FineWeb-Edu` (`4.56B` tokens so far, step `34,800`, WSD schedule) |
| Post-training | Bilingual PT-BR + EN mini-pretrain + ChatML multi-turn SFT |
| C Engine format | `Q8_0` block quantization (group size 32), `mmap` + AVX2/FMA + OpenMP |

### How the C Engine Works (`engine/war_engine.c`)

- Weights are stored in a 64-byte-aligned binary format (`Q8_0`: 32 `int8` weights + 1 `fp32` scale per block) and mapped straight into memory with `mmap()` — startup takes ~0.1s.
- During prefill and decode, activations are quantized on-the-fly per 32-element block and multiplied against weight blocks using AVX2+FMA SIMD kernels parallelized across CPU cores with OpenMP.
- An incremental KV-cache keeps past turns in memory, so follow-up messages only prefill the new tokens.

---

## Repository Structure

```text
W.A.R/
├── engine/                       # Zero-PyTorch C11 inference engine (Q8_0 + AVX2 + OpenMP)
│   ├── war_engine.c / .h         # Core Transformer forward pass, KV-cache, sampler
│   ├── war_chat.py               # Interactive ChatML / raw CLI over ctypes
│   ├── export_war.py             # Converts .pt checkpoints -> Q8_0 .bin
│   ├── war_bench.c               # Standalone C throughput benchmark
│   └── Makefile                  # Builds libwar_engine.so and war_bench (clang or gcc)
├── forward/
│   └── W.A.R-tests.py            # Pure PyTorch interactive inference (bf16/fp16/fp32/int8)
├── training/                     # From-scratch pre-training & bilingual SFT scripts
│   ├── war_pretrain_colab.py     # Single-GPU A100/L4 WSD pre-training
│   ├── war_pretrain_t4x2.py      # Kaggle 2x T4 DDP + AdamW8bit + fast chunked CE
│   ├── war_pretrain_tpu_v5e8.py  # Kaggle TPU v5e-8 PyTorch/XLA distributed training
│   ├── war_pretrain_modal.py     # Modal A100 cloud training
│   ├── war_sft_en.py             # English ChatML SFT
│   └── war_sft_bilingual_ptbr.py # Bilingual PT-BR + EN adaptation & SFT
└── models/
    └── WEIGHTS.txt               # Direct download links to Hugging Face Hub
```

---

## Current Status & Honest Limitations

- Only the first **Receptor** module (~800M params) is trained so far (the Promoter safety router and Judge verifier are planned next stages of the tri-modular architecture).
- At **4.56B pre-training tokens**, the model is still under-trained compared to production LLMs (trained on trillions of tokens). It handles basic bilingual PT-BR/EN questions and short multi-turn chat well, but it will still hallucinate on obscure facts, complex math, or long reasoning — training is ongoing on free/student compute (Kaggle / Colab / Modal).

---

## License

MIT License — see [LICENSE](LICENSE).
