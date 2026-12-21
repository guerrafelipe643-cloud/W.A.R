# W.A.R. — Tri-Modular LLM & Safety Architecture (~800M, Pure PyTorch)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/PyTorch-Pure%20From%20Scratch-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![Parameters](https://img.shields.io/badge/Receptor%20Base-~799M%20Params-0f172a.svg)](#model-specifications)
[![Tokens Trained](https://img.shields.io/badge/Pre--Training-4.56B%20Tokens%20(In%20Progress)-ea580c.svg)](#benchmarks--scaling-results)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FelipeWarOFC-FFD21E.svg)](https://huggingface.co/FelipeWarOFC)

> **Language:** [English](#overview) | [Português (Resumo)](#resumo-em-português)

---

## Overview

**W.A.R.** (*A.Dynamics* open-source research project) is a **tri-modular language and safety architecture** built in **pure PyTorch** without high-level model wrappers (`AutoModelForCausalLM`, `trl`, `peft`).

Instead of treating safety and factuality as external prompt-level afterthoughts, W.A.R. separates generation and verification into three cooperating modules:

```text
                           [ User Input Prompt ]
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. PROMOTER (Bidirectional Transformer Encoder — WARPromoterRouter)     │
│    • Inspects full prompt context (non-causal attention + mean pooling) │
│    • Detects prompt injections & routes safe queries to a Receptor      │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                           If Safe & Routed
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. SPECIALIZED RECEPTORS (~799M Params Autoregressive Decoder — GPT)    │
│    • L=20, D=1536, H=12 (d_head=128), F=4096                            │
│    • RMSNorm + RoPE + SwiGLU + Weight Tying + Qwen2.5 Tokenizer (151k)  │
│    • Pre-trained from scratch on FineWeb / FineWeb-Edu (4.56B tokens)   │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                             Candidate Output
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. JUDGE (Bidirectional Hallucination Verifier — WARClassifier)         │
│    • Evaluates (Prompt + Candidate Answer) for factual consistency      │
│    • Target dataset: HaluEval + grounded verification tasks             │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │
                                     ▼
                          [ Verified Final Output ]
```

---

## Model Specifications (Current Base Receptor)

| Component | Specification |
| :--- | :--- |
| **Architecture** | Pre-Norm Autoregressive Transformer Decoder (Pure PyTorch) |
| **Total Parameters** | **~799M** (~566M Transformer blocks + ~233M tied embeddings) |
| **Layers (`n_blocks`)** | 20 |
| **Hidden Size (`d_model`)** | 1,536 |
| **Attention Heads (`n_heads`)** | 12 (`d_head = 128`) with RoPE (`base = 10000`) |
| **FFN (`SwiGLU` `hidden_dim`)** | 4,096 |
| **Normalization** | `RMSNorm` (`eps = 1e-6`) |
| **Tokenizer / Vocab** | `Qwen/Qwen2.5-1.5B` (`vocab_size = 151,665`, Weight Tying) |
| **Context Length** | 2,048 tokens |
| **Training Schedule** | WSD (*Warmup-Stable-Decay*), `131,072` tokens/step |
| **Current Progress** | **Step 34,800 (~4.56B tokens, ~28% Chinchilla-optimal)** — pre-cooldown |

---

## Benchmarks & Scaling Results

![W.A.R. Benchmarks](benchmarks/war_benchmarks.png)

### Zero-Shot Comparison vs. Classic Open Baselines

Even while still heavily undertrained (**4.56B tokens = ~28% of Chinchilla-optimal** for 800M, and prior to the final learning-rate cooldown), the W.A.R. Base/SFT Receptor already outperforms classic small foundation models trained on 2× to 65× more tokens:

| Model | Creator | Training Tokens | PIQA | HellaSwag (AccNorm) | ARC-Easy | LAMBADA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Pythia-70M | EleutherAI | 300B | 59.5% | ~27.0% | 37.4% | 18.5% |
| GPT-2 Small (124M) | OpenAI | ~10B | 62.5% | 31.1% | 43.8% | 32.6% |
| Pythia-160M | EleutherAI | 300B | 62.7% | ~30.0% | 43.5% | 32.8% |
| OPT-125M | Meta | 180B | 62.4% | 31.6% | 42.8% | 38.8% |
| **W.A.R. 800M (Step 34.8k)** | **A.Dynamics** | **4.56B** | **65.0%** *(67.5% raw)* | **37.0%** | **46.0%** *(51.5% raw)* | **37.0%** |
| *GPT-2 Medium (355M)* *(next target)* | *OpenAI* | *~10B* | *~67.0%* | *~36–38%* | *~51–53%* | *~45–48%* |

### Checkpoint Evaluation Progression

All full JSON evaluation reports are committed in [`benchmarks/results/`](benchmarks/results/):

| Checkpoint | WikiText-2 PPL | LAMBADA | HellaSwag (Norm) | PIQA (Norm) | ARC-Easy (Norm) | BoolQ | In-Context | Factual Probe (Mean P) | Overall (0–10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 30,600 (Base) | 25.29 | 37.0% | 34.5% | 63.5% | 43.0% | 49.5% | 83.3% (6.59) | 85.0% (25.9%) | 3.39 |
| Step 33,200 (Base) | **24.51** | 35.0% | 35.0% | **66.0%** | 40.5% | 49.5% | 83.3% (6.65) | 75.0% (27.9%) | 3.39 |
| Step 34,000 (Base) | 25.44 | 33.0% | 35.0% | **66.0%** | 42.0% | 52.0% | 83.3% (6.23) | **90.0%** (27.3%) | 3.39 |
| Step 34,800 (Base) | 25.11 | 34.5% | 33.5% | 64.0% | 45.5% | **55.5%** | **91.7%** (7.13) | 75.0% (29.9%) | 3.44 |
| Step 34,800 (SFT EN) | 26.39 | **37.0%** | 34.5% | 64.0% | 44.5% | 45.5% | **91.7%** (7.43) | 85.0% (38.3%) | 3.52 |
| Step 34,800 (PT+EN SFT) | 26.18 | **37.0%** | **37.0%** | 65.0% | **46.0%** | 51.5% | **91.7%** (**7.53**) | 85.0% (**43.4%**) | **3.58** |

> **Methodological Transparency & Current Limitations:**
> - Benchmarks are evaluated zero-shot via exact log-likelihood on fixed `n=200` subsets (`seed=42`, standard error `±3.4%`) to allow fast local tracking across checkpoints without a dedicated GPU.
> - Because the model is currently at only 4.56B tokens (~28% Chinchilla) and has not yet undergone its final LR cooldown, harder reasoning benchmarks (**WinoGrande 47%**, **MMLU subset 28.5%**) remain near random chance.
> - Early Portuguese (PT-BR) continual-pretraining experiments used only ~23M PT tokens + Alpaca-style SFT, which exposed strong overfitting on repeated factual templates and weak casual PT-BR fluency — confirming that true bilingual capability requires mixing PT-BR directly into multi-billion-token pre-training and using natural conversational SFT data.

---

## Repository Structure

```text
W.A.R/
├── W.A.R.py                           # Core tri-modular PyTorch architecture (Promoter, Receptor, Judge)
├── training/
│   ├── war_pretrain_modal.py          # Modal A100 streaming pre-training pipeline (800M + RoPE)
│   ├── war_pretrain_colab.py          # WSD pre-training pipeline (FineWeb-Edu, Liger Fused CE)
│   ├── war_pretrain_tpu_v5e8.py       # PyTorch/XLA distributed pre-training for Kaggle TPU v5e-8
│   ├── war_pretrain_t4x2.py           # DDP + 8-bit AdamW pre-training for Kaggle 2× T4
│   ├── war_sft_en.py                  # ChatML SFT with assistant-only loss masking
│   └── war_sft_bilingual_ptbr.py      # Experimental bilingual PT-BR + EN continual pretrain & SFT
└── benchmarks/
    ├── benchmark_war.py               # Reproducible zero-shot evaluation suite (PyTorch)
    ├── war_benchmarks.png             # Scaling & baseline comparison figure
    └── results/                       # Raw JSON evaluation logs for all checkpoints (30.6k → 34.8k)
```

---

## Roadmap

- [x] Implement core Transformer decoder (`RMSNorm`, `RoPE`, `SwiGLU`, `Weight Tying`) and tri-modular classes (`WARPromoterRouter`, `GPT`, `WARClassifier`) in pure PyTorch
- [x] Pre-train 800M Base Receptor to 4.56B tokens on FineWeb / FineWeb-Edu
- [x] Build reproducible zero-shot benchmark & diagnostic probe suite (outperforming GPT-2 Small / Pythia-160M / OPT-125M)
- [ ] Scale Base Receptor from **4.56B → 16B (Chinchilla) → 40B tokens** (bilingual EN + PT-BR pre-training + WSD cooldown)
- [ ] Clean multi-turn conversational SFT for specialized Receptors (fixing PT-BR casual dialogue & removing factual prompt overfitting)
- [ ] Train and benchmark **Promoter** (`deepset/prompt-injections`) and **Judge** (`HaluEval`) end-to-end
- [ ] Release full open-source weights (MIT) on Hugging Face (`FelipeWarOFC`)

---

## Authorship & Transparency

- **Author:** Felipe Guerra Rodrigues Athaydes (14 years old, Anápolis, Goiás, Brazil — *A.Dynamics*)
- **Development Approach:** The conceptual design of W.A.R., the core PyTorch architecture, and the experimental methodology were built mostly by myself — writing the math and neural network layers manually — with transparent AI assistance used for distributed infrastructure tooling (TPU/DDP scripts, evaluation harness utilities) and debugging.
- **License:** [MIT License](LICENSE)

---

## Resumo em Português

O **W.A.R.** é um projeto open-source (licença MIT) desenvolvido em **PyTorch puro** que propõe uma arquitetura tri-modular de LLM e segurança (**Promoter** contra *prompt injection* → **Receptors** especializados de ~800M parâmetros → **Judge** verificador bidirecional de alucinações).

Com **4,56 bilhões de tokens** treinados até o momento (~28% do mínimo de Chinchilla e ainda sem *cooldown* final), o Receptor Base já supera baselines clássicos como **GPT-2 Small (124M)**, **Pythia-160M (300B tokens)** e **OPT-125M (180B tokens)** nos benchmarks zero-shot (`PIQA 65%`, `HellaSwag 37%`, `ARC-Easy 46%`, `LAMBADA 37%`, `In-Context 91,7%`). A próxima meta é escalar o pré-treino bilíngue (Inglês + Português) até **15B–40B tokens** e finalizar o treinamento dos módulos **Promoter** e **Judge**, liberando todos os pesos e benchmarks abertamente.
