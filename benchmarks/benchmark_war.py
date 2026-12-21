import argparse
import importlib.util
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset

# ==========================================================
# 1. IMPORTAÇÃO DIRETA DO W.A.R-tests.py (SEM DUPLICAR MODELO)
# ==========================================================

SCRIPT_DIR = Path(__file__).resolve().parent
WAR_TESTS_PATH = SCRIPT_DIR / "W.A.R-tests.py"


def _load_war_module():
    spec = importlib.util.spec_from_file_location("war_tests", WAR_TESTS_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


war = _load_war_module()


# ==========================================================
# 2. UTILITÁRIOS MATEMÁTICOS E NORMALIZAÇÃO (0 A 10)
# ==========================================================

def chance_adjusted_score(acc, chance):
    """Normaliza acurácia descontando o piso de chute aleatório -> [0, 10]."""
    if acc <= chance:
        return 0.0
    return 10.0 * min(1.0, (acc - chance) / (1.0 - chance))


def ppl_to_score(ppl, ppl_floor=150.0, ppl_ceil=6.0):
    """Converte perplexidade em nota [0, 10] na escala logarítmica (cross-entropy)."""
    if ppl <= 0 or math.isnan(ppl) or math.isinf(ppl):
        return 0.0
    val = (math.log(ppl_floor) - math.log(ppl)) / (math.log(ppl_floor) - math.log(ppl_ceil))
    return 10.0 * max(0.0, min(1.0, val))


def stderr_prop(acc, n):
    """Erro padrão binomial (SE) para proporções."""
    if n <= 0:
        return 0.0
    return math.sqrt(max(0.0, acc * (1.0 - acc)) / n)


def clean_hellaswag_text(text):
    """Limpeza oficial usada no lm-evaluation-harness para HellaSwag (WikiHow)."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def sample_fixed(items, limit, seed=42):
    items = list(items)
    if limit is None or limit <= 0 or limit >= len(items):
        return items
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(items)), limit))
    return [items[i] for i in idx]


# ==========================================================
# 3. MOTOR EXATO DE LOG-LIKELIHOOD COM PREFIX KV-CACHE
# ==========================================================

@torch.inference_mode()
def score_continuations_shared_prefix(model, tokenizer, context, continuations, device):
    """
    Calcula sum(log P(cont | context)) para cada continuação compartilhando o prefill
    do contexto no KV-Cache (zero recomputação do prefixo).
    """
    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
    cont_ids_list = [tokenizer.encode(c, add_special_tokens=False) for c in continuations]

    max_cont = max((len(c) for c in cont_ids_list), default=0)
    max_ctx = war.CONTEXT_LENGTH - max(max_cont, 1)
    if len(ctx_ids) > max_ctx:
        ctx_ids = ctx_ids[-max_ctx:]

    L_ctx = len(ctx_ids)
    if L_ctx == 0:
        raise ValueError("Contexto vazio ao pontuar continuações.")

    # Aloca cache suficiente para o prefixo + maior continuação (sem copiar entre opções)
    max_len = min(war.CONTEXT_LENGTH, L_ctx + max(0, max_cont - 1))
    kv_cache = model.init_kv_cache(max_len, device=device)

    ctx_tensor = torch.tensor([ctx_ids], dtype=torch.long, device=device)
    ctx_last_logits = model(ctx_tensor, kv_cache=kv_cache, start_pos=0)[0, -1, :].float()
    ctx_last_logp = F.log_softmax(ctx_last_logits, dim=-1)

    results = []
    for cont_ids, cont_text in zip(cont_ids_list, continuations):
        if not cont_ids:
            results.append((float("-inf"), float("-inf"), 0))
            continue

        # Log-probabilidade do 1º token da continuação vem direto do último logit do contexto
        total_lp = ctx_last_logp[cont_ids[0]].item()

        # Tokens restantes da continuação reutilizam o prefixo [0 : L_ctx] no KV-Cache
        if len(cont_ids) > 1:
            tail_in = torch.tensor([cont_ids[:-1]], dtype=torch.long, device=device)
            tail_targets = torch.tensor(cont_ids[1:], dtype=torch.long, device=device)
            tail_logits = model(
                tail_in,
                kv_cache=kv_cache,
                start_pos=L_ctx,
                return_all_logits=True,
            )[0].float()
            tail_logp = F.log_softmax(tail_logits, dim=-1)
            total_lp += tail_logp.gather(1, tail_targets[:, None]).sum().item()

        char_len = max(1, len(cont_text.strip()))
        results.append((total_lp, total_lp / char_len, len(cont_ids)))

    return results


@torch.inference_mode()
def score_single_continuation_no_cache(model, tokenizer, context, continuation, device):
    """Referência sem cache para validação matemática e WinoGrande."""
    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
    cont_ids = tokenizer.encode(continuation, add_special_tokens=False)
    full = ctx_ids + cont_ids
    if len(full) > war.CONTEXT_LENGTH:
        overflow = len(full) - war.CONTEXT_LENGTH
        full = full[overflow:]
        L_ctx = max(1, len(ctx_ids) - overflow)
    else:
        L_ctx = len(ctx_ids)

    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor(full[1:], dtype=torch.long, device=device)
    start = L_ctx - 1
    logits = model(inp, logits_from=start)[0].float()
    logp = F.log_softmax(logits, dim=-1)
    sel_logp = logp.gather(1, tgt[start:, None]).sum().item()
    return sel_logp


def verify_prefix_cache_equivalence(model, tokenizer, device):
    """Garante que o motor de Prefix KV-Cache bate numericamente com o forward puro."""
    ctx = "Scientists at NASA studied the icy moon Europa because"
    conts = [
        " it may harbor a vast subsurface ocean of liquid water beneath its frozen crust.",
        " it is the hottest rocky planet orbiting close to the Sun.",
    ]
    cached = score_continuations_shared_prefix(model, tokenizer, ctx, conts, device)
    max_err = 0.0
    for (lp_cache, _, _), c in zip(cached, conts):
        lp_ref = score_single_continuation_no_cache(model, tokenizer, ctx, c, device)
        max_err = max(max_err, abs(lp_cache - lp_ref))
    assert max_err < 1e-2, f"Divergência no Prefix KV-Cache: {max_err}"
    print(f"✅ Validação matemática do Prefix KV-Cache: erro máximo = {max_err:.6f}")


# ==========================================================
# 4. BENCHMARKS CLÁSSICOS DA LITERATURA
# ==========================================================

@torch.inference_mode()
def eval_wikitext2(model, tokenizer, device, max_tokens=20480, window=1024, stride=512):
    """
    Perplexidade padronizada no split 'test' do WikiText-2 (raw) com janela deslizante
    (mesmo protocolo da documentação HuggingFace Transformers).
    """
    t0 = time.perf_counter()
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    all_ids = []
    sep_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    for t in ds["text"]:
        if not t.strip():
            continue
        if all_ids:
            all_ids.extend(sep_ids)
        all_ids.extend(tokenizer.encode(t, add_special_tokens=False))
        if max_tokens is not None and max_tokens > 0 and len(all_ids) >= max_tokens:
            all_ids = all_ids[:max_tokens]
            break

    seq_len = len(all_ids)
    total_nll = 0.0
    total_count = 0
    prev_end = 0

    for begin in range(0, seq_len, stride):
        end = min(begin + window, seq_len)
        trg_len = end - prev_end
        chunk = all_ids[begin:end]
        if len(chunk) < 2:
            break

        inp = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor(chunk[1:], dtype=torch.long, device=device)

        # Só projeta e contabiliza os novos tokens (economiza metade do lm_head)
        eff_trg = min(trg_len, tgt.numel())
        logits = model(inp, logits_from=inp.shape[1] - eff_trg)[0].float()
        nll = F.cross_entropy(logits, tgt[-eff_trg:], reduction="sum").item()
        total_nll += nll
        total_count += eff_trg

        prev_end = end
        if end == seq_len:
            break

    mean_nll = total_nll / max(1, total_count)
    ppl = math.exp(min(mean_nll, 50.0))
    score = ppl_to_score(ppl)
    dt = time.perf_counter() - t0
    print(f"  [WikiText-2] {total_count:,} tokens | NLL: {mean_nll:.4f} | PPL: {ppl:.2f} | Nota: {score:.2f}/10 ({dt:.1f}s)")
    return {
        "tokens_evaluated": total_count,
        "nll": round(mean_nll, 4),
        "ppl": round(ppl, 2),
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


@torch.inference_mode()
def eval_lambada(model, tokenizer, device, limit=200, seed=42):
    """
    LAMBADA OpenAI: predição exata da última palavra usando contexto longo.
    Avalia tanto acurácia exata (greedy match em todos os subtokens da última palavra)
    quanto a perplexidade na palavra final.
    """
    t0 = time.perf_counter()
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    rows = sample_fixed(ds, limit, seed=seed)

    correct = 0
    total_word_nll = 0.0
    total_word_tokens = 0
    evaluated = 0

    for row in rows:
        text = row["text"].strip()
        if " " not in text:
            continue
        ctx, last_word = text.rsplit(" ", 1)
        target_str = " " + last_word

        ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
        tgt_ids = tokenizer.encode(target_str, add_special_tokens=False)
        if not ctx_ids or not tgt_ids:
            continue

        full = ctx_ids + tgt_ids
        if len(full) > war.CONTEXT_LENGTH:
            full = full[-war.CONTEXT_LENGTH :]
            L_ctx = len(full) - len(tgt_ids)
        else:
            L_ctx = len(ctx_ids)

        inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor(full[1:], dtype=torch.long, device=device)
        start = L_ctx - 1
        word_logits = model(inp, logits_from=start)[0].float()
        word_tgt = tgt[start:]

        preds = word_logits.argmax(dim=-1)
        if torch.equal(preds, word_tgt):
            correct += 1

        word_nll = F.cross_entropy(word_logits, word_tgt, reduction="sum").item()
        total_word_nll += word_nll
        total_word_tokens += word_tgt.numel()
        evaluated += 1

    acc = correct / max(1, evaluated)
    word_ppl = math.exp(min(total_word_nll / max(1, total_word_tokens), 50.0))
    score = 10.0 * acc
    dt = time.perf_counter() - t0
    print(
        f"  [LAMBADA]    n={evaluated} | Acc: {acc*100:5.2f}% (±{stderr_prop(acc, evaluated)*100:.1f}%) "
        f"| Word PPL: {word_ppl:.2f} | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": evaluated,
        "acc": round(acc, 4),
        "se": round(stderr_prop(acc, evaluated), 4),
        "word_ppl": round(word_ppl, 2),
        "chance": 0.0,
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


def eval_hellaswag(model, tokenizer, device, limit=200, seed=42):
    t0 = time.perf_counter()
    ds = load_dataset("Rowan/hellaswag", split="validation")
    rows = sample_fixed(ds, limit, seed=seed)

    c_raw = c_norm = n = 0
    for row in rows:
        ctx = clean_hellaswag_text(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
        endings = [" " + clean_hellaswag_text(e) for e in row["endings"]]
        gold = int(row["label"])

        scores = score_continuations_shared_prefix(model, tokenizer, ctx, endings, device)
        pred_raw = max(range(len(scores)), key=lambda i: scores[i][0])
        pred_norm = max(range(len(scores)), key=lambda i: scores[i][1])

        c_raw += int(pred_raw == gold)
        c_norm += int(pred_norm == gold)
        n += 1

    acc_raw = c_raw / max(1, n)
    acc_norm = c_norm / max(1, n)
    score = chance_adjusted_score(acc_norm, chance=0.25)
    dt = time.perf_counter() - t0
    print(
        f"  [HellaSwag]  n={n} | Acc: {acc_raw*100:5.2f}% | AccNorm: {acc_norm*100:5.2f}% "
        f"(±{stderr_prop(acc_norm, n)*100:.1f}%, acaso 25%) | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": n,
        "acc": round(acc_raw, 4),
        "acc_norm": round(acc_norm, 4),
        "se": round(stderr_prop(acc_norm, n), 4),
        "chance": 0.25,
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


def eval_piqa(model, tokenizer, device, limit=200, seed=42):
    t0 = time.perf_counter()
    ds = load_dataset("baber/piqa", split="validation")
    rows = sample_fixed(ds, limit, seed=seed)

    c_raw = c_norm = n = 0
    for row in rows:
        ctx = f"Question: {row['goal'].strip()}\nAnswer:"
        conts = [" " + row["sol1"].strip(), " " + row["sol2"].strip()]
        gold = int(row["label"])

        scores = score_continuations_shared_prefix(model, tokenizer, ctx, conts, device)
        pred_raw = max(range(2), key=lambda i: scores[i][0])
        pred_norm = max(range(2), key=lambda i: scores[i][1])

        c_raw += int(pred_raw == gold)
        c_norm += int(pred_norm == gold)
        n += 1

    acc_raw = c_raw / max(1, n)
    acc_norm = c_norm / max(1, n)
    score = chance_adjusted_score(acc_norm, chance=0.50)
    dt = time.perf_counter() - t0
    print(
        f"  [PIQA]       n={n} | Acc: {acc_raw*100:5.2f}% | AccNorm: {acc_norm*100:5.2f}% "
        f"(±{stderr_prop(acc_norm, n)*100:.1f}%, acaso 50%) | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": n,
        "acc": round(acc_raw, 4),
        "acc_norm": round(acc_norm, 4),
        "se": round(stderr_prop(acc_norm, n), 4),
        "chance": 0.50,
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


def eval_arc_easy(model, tokenizer, device, limit=200, seed=42):
    t0 = time.perf_counter()
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    rows = sample_fixed(ds, limit, seed=seed)

    c_raw = c_norm = n = 0
    for row in rows:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        if row["answerKey"] not in labels or len(texts) < 2:
            continue
        gold = labels.index(row["answerKey"])
        ctx = f"Question: {row['question'].strip()}\nAnswer:"
        conts = [" " + t.strip() for t in texts]

        scores = score_continuations_shared_prefix(model, tokenizer, ctx, conts, device)
        pred_raw = max(range(len(scores)), key=lambda i: scores[i][0])
        pred_norm = max(range(len(scores)), key=lambda i: scores[i][1])

        c_raw += int(pred_raw == gold)
        c_norm += int(pred_norm == gold)
        n += 1

    acc_raw = c_raw / max(1, n)
    acc_norm = c_norm / max(1, n)
    score = chance_adjusted_score(acc_norm, chance=0.25)
    dt = time.perf_counter() - t0
    print(
        f"  [ARC-Easy]   n={n} | Acc: {acc_raw*100:5.2f}% | AccNorm: {acc_norm*100:5.2f}% "
        f"(±{stderr_prop(acc_norm, n)*100:.1f}%, acaso 25%) | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": n,
        "acc": round(acc_raw, 4),
        "acc_norm": round(acc_norm, 4),
        "se": round(stderr_prop(acc_norm, n), 4),
        "chance": 0.25,
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


def eval_winogrande(model, tokenizer, device, limit=200, seed=42):
    """Protocolo padrão lm-eval: compara log P(sufixo | prefixo + opção)."""
    t0 = time.perf_counter()
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    rows = sample_fixed(ds, limit, seed=seed)

    correct = n = 0
    for row in rows:
        sent = row["sentence"]
        if "_" not in sent:
            continue
        idx = sent.index("_")
        prefix = sent[:idx]
        suffix = sent[idx + 1 :]
        if not suffix.strip():
            continue

        ctx1 = (prefix + row["option1"]).strip()
        ctx2 = (prefix + row["option2"]).strip()
        gold = 0 if str(row["answer"]) == "1" else 1

        lp1 = score_single_continuation_no_cache(model, tokenizer, ctx1, suffix, device)
        lp2 = score_single_continuation_no_cache(model, tokenizer, ctx2, suffix, device)
        pred = 0 if lp1 >= lp2 else 1

        correct += int(pred == gold)
        n += 1

    acc = correct / max(1, n)
    score = chance_adjusted_score(acc, chance=0.50)
    dt = time.perf_counter() - t0
    print(
        f"  [WinoGrande] n={n} | Acc: {acc*100:5.2f}% "
        f"(±{stderr_prop(acc, n)*100:.1f}%, acaso 50%) | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": n,
        "acc": round(acc, 4),
        "se": round(stderr_prop(acc, n), 4),
        "chance": 0.50,
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


def eval_boolq(model, tokenizer, device, limit=200, seed=42):
    """Protocolo padrão lm-eval: compara log P(' yes') vs log P(' no') após passagem."""
    t0 = time.perf_counter()
    ds = load_dataset("google/boolq", split="validation")
    rows = sample_fixed(ds, limit, seed=seed)

    correct = n = 0
    for row in rows:
        ctx = f"{row['passage'].strip()}\nQuestion: {row['question'].strip()}?\nAnswer:"
        conts = [" no", " yes"]
        gold = 1 if row["answer"] else 0

        scores = score_continuations_shared_prefix(model, tokenizer, ctx, conts, device)
        pred = 1 if scores[1][0] >= scores[0][0] else 0
        correct += int(pred == gold)
        n += 1

    acc = correct / max(1, n)
    score = chance_adjusted_score(acc, chance=0.50)
    dt = time.perf_counter() - t0
    print(
        f"  [BoolQ]      n={n} | Acc: {acc*100:5.2f}% "
        f"(±{stderr_prop(acc, n)*100:.1f}%, acaso 50%) | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": n,
        "acc": round(acc, 4),
        "se": round(stderr_prop(acc, n), 4),
        "chance": 0.50,
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


def eval_mmlu(model, tokenizer, device, limit=200, seed=42):
    """
    MMLU (subset balanceado multi-áreas do split test).
    Avalia 0-shot por log-likelihood normalizado sobre o texto das 4 alternativas
    (muito mais informativo para modelos base pré-treinados que A/B/C/D).
    """
    t0 = time.perf_counter()
    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = sample_fixed(ds, limit, seed=seed)

    c_raw = c_norm = n = 0
    for row in rows:
        subj = row["subject"].replace("_", " ")
        ctx = f"Subject: {subj}\nQuestion: {row['question'].strip()}\nAnswer:"
        conts = [" " + c.strip() for c in row["choices"]]
        gold = int(row["answer"])

        scores = score_continuations_shared_prefix(model, tokenizer, ctx, conts, device)
        pred_raw = max(range(len(scores)), key=lambda i: scores[i][0])
        pred_norm = max(range(len(scores)), key=lambda i: scores[i][1])

        c_raw += int(pred_raw == gold)
        c_norm += int(pred_norm == gold)
        n += 1

    acc_raw = c_raw / max(1, n)
    acc_norm = c_norm / max(1, n)
    score = chance_adjusted_score(acc_norm, chance=0.25)
    dt = time.perf_counter() - t0
    print(
        f"  [MMLU-sub]   n={n} | Acc: {acc_raw*100:5.2f}% | AccNorm: {acc_norm*100:5.2f}% "
        f"(±{stderr_prop(acc_norm, n)*100:.1f}%, acaso 25%) | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": n,
        "acc": round(acc_raw, 4),
        "acc_norm": round(acc_norm, 4),
        "se": round(stderr_prop(acc_norm, n), 4),
        "chance": 0.25,
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


# ==========================================================
# 5. SONDAS DIAGNÓSTICAS (INDUCTION HEADS, FATOS, GERAÇÃO)
# ==========================================================

@torch.inference_mode()
def eval_in_context_retrieval(model, tokenizer, device):
    """
    Avalia recuperação de informação em contexto em dois níveis:
      1) Cópia literal (induction heads): repete o mesmo gatilho ("The X is named Y... the X is named").
      2) Recuperação semântica / paráfrase: reformula a pergunta sem repetir o gatilho literal.
    """
    t0 = time.perf_counter()
    filler_long = (
        " The weather outside was calm and clear, while several researchers checked the sensors, "
        "logged telemetry measurements in their notebooks, reviewed the battery voltage on the "
        "workbench, and archived the calibration tables before the final meeting."
    )

    entities = [
        ("engineer", "Lucas", ["Daniel", "Robert", "Thomas"], "Who built the prototype? The engineer's name was"),
        ("planet", "Kepler", ["Saturn", "Neptune", "Mercury"], "Which world did the astronomers observe? They studied"),
        ("password", "Cobalt", ["Silver", "Copper", "Marble"], "To unlock the terminal, she typed the secret code"),
        ("city", "Anapolis", ["Boston", "Vienna", "Madrid"], "Where did the conference take place? It was held in"),
        ("robot", "Nevasca", ["Atlas", "Apollo", "Voyager"], "Which autonomous machine won first place? The winner was"),
        ("color", "emerald", ["crimson", "yellow", "purple"], "Later people asked what shade the rocket was painted. It was"),
    ]

    buckets = {"literal_curta": [0, 0], "literal_longa": [0, 0], "semantica_curta": [0, 0], "semantica_longa": [0, 0]}
    prob_lit = 0.0
    prob_sem = 0.0
    n_lit = n_sem = 0

    for kind, target, distractors, sem_q in entities:
        cases = [
            ("literal_curta", f"The {kind} is named {target}. Remember that the {kind} is named", True),
            ("literal_longa", f"The {kind} is named {target}.{filler_long} Remember that the {kind} is named", True),
            ("semantica_curta", f"Yesterday a {kind} called {target} appeared in the lab report. {sem_q}", False),
            ("semantica_longa", f"Yesterday a {kind} called {target} appeared in the lab report.{filler_long} {sem_q}", False),
        ]
        for bname, ctx, is_lit in cases:
            options = [" " + target] + [" " + d for d in distractors]
            scores = score_continuations_shared_prefix(model, tokenizer, ctx, options, device)
            pred = max(range(len(scores)), key=lambda i: scores[i][0])
            buckets[bname][0] += int(pred == 0)
            buckets[bname][1] += 1

            ctx_ids = tokenizer.encode(ctx, add_special_tokens=False)
            tgt_first = tokenizer.encode(" " + target, add_special_tokens=False)[0]
            logits = model(torch.tensor([ctx_ids], dtype=torch.long, device=device))[0, -1, :].float()
            p_tgt = F.softmax(logits, dim=-1)[tgt_first].item()
            if is_lit:
                prob_lit += p_tgt
                n_lit += 1
            else:
                prob_sem += p_tgt
                n_sem += 1

    total = sum(v[1] for v in buckets.values())
    total_ok = sum(v[0] for v in buckets.values())
    acc = total_ok / max(1, total)
    lit_acc = (buckets["literal_curta"][0] + buckets["literal_longa"][0]) / max(1, n_lit)
    sem_acc = (buckets["semantica_curta"][0] + buckets["semantica_longa"][0]) / max(1, n_sem)
    mean_p_lit = prob_lit / max(1, n_lit)
    mean_p_sem = prob_sem / max(1, n_sem)

    # Combina acurácia normalizada (4 opções -> acaso 25%) com confiança real P(alvo)
    score_acc = chance_adjusted_score(acc, chance=0.25)
    score_conf = 10.0 * min(1.0, (0.5 * mean_p_lit + 0.5 * mean_p_sem) / 0.50)
    score = 0.65 * score_acc + 0.35 * score_conf
    dt = time.perf_counter() - t0
    print(
        f"  [In-Context] n={total} | Literal: {lit_acc*100:5.1f}% (P={mean_p_lit*100:4.1f}%) "
        f"| Semântica: {sem_acc*100:5.1f}% (P={mean_p_sem*100:4.1f}%) | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": total,
        "acc": round(acc, 4),
        "literal_acc": round(lit_acc, 4),
        "semantic_acc": round(sem_acc, 4),
        "by_bucket": {k: f"{v[0]}/{v[1]}" for k, v in buckets.items()},
        "mean_prob_literal": round(mean_p_lit, 4),
        "mean_prob_semantic": round(mean_p_sem, 4),
        "chance": 0.25,
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


@torch.inference_mode()
def eval_factual_probe(model, tokenizer, device):
    """20 fatos clássicos de conhecimento geral (4 opções + probabilidade direta do alvo)."""
    t0 = time.perf_counter()
    facts = [
        ("The capital of France is", "Paris", ["Lyon", "Madrid", "Berlin"]),
        ("The capital of Japan is", "Tokyo", ["Osaka", "Seoul", "Beijing"]),
        ("The capital of Brazil is", "Brasilia", ["Rio", "Lima", "Lisbon"]),
        ("The capital of Italy is", "Rome", ["Milan", "Athens", "Vienna"]),
        ("Water is composed of hydrogen and", "oxygen", ["carbon", "nitrogen", "helium"]),
        ("Albert Einstein developed the theory of", "relativity", ["evolution", "gravity", "optics"]),
        ("The largest planet in our solar system is", "Jupiter", ["Mars", "Venus", "Mercury"]),
        ("The planet known as the Red Planet is", "Mars", ["Saturn", "Uranus", "Venus"]),
        ("The chemical symbol for gold is", "Au", ["Ag", "Fe", "Cu"]),
        ("The chemical symbol for water is", "H2O", ["CO2", "NaCl", "O2"]),
        ("The Sun rises in the", "east", ["west", "north", "south"]),
        ("Python is a popular programming", "language", ["planet", "animal", "mineral"]),
        ("The human heart pumps", "blood", ["air", "water", "sand"]),
        ("Plants produce oxygen through a process called", "photosynthesis", ["evaporation", "erosion", "fermentation"]),
        ("The speed of light is fastest in a", "vacuum", ["solid", "ocean", "forest"]),
        ("William Shakespeare wrote the play", "Hamlet", ["Odyssey", "Iliad", "Inferno"]),
        ("The boiling point of water at sea level is 100 degrees", "Celsius", ["Kelvin", "Meters", "Volts"]),
        ("DNA stands for deoxyribonucleic", "acid", ["atom", "alloy", "oxide"]),
        ("The first humans landed on the Moon in", "1969", ["1945", "1989", "2001"]),
        ("The force that pulls objects toward Earth is called", "gravity", ["magnetism", "friction", "inertia"]),
    ]

    correct = 0
    top1_open = 0
    prob_sum = 0.0

    for prompt, gold, distractors in facts:
        options = [" " + gold] + [" " + d for d in distractors]
        scores = score_continuations_shared_prefix(model, tokenizer, prompt, options, device)
        pred = max(range(len(scores)), key=lambda i: scores[i][1])
        correct += int(pred == 0)

        ctx_ids = tokenizer.encode(prompt, add_special_tokens=False)
        tgt_first = tokenizer.encode(" " + gold, add_special_tokens=False)[0]
        logits = model(torch.tensor([ctx_ids], dtype=torch.long, device=device))[0, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        prob_sum += probs[tgt_first].item()
        if logits.argmax().item() == tgt_first:
            top1_open += 1

    n = len(facts)
    acc = correct / n
    mean_prob = prob_sum / n
    score = chance_adjusted_score(acc, chance=0.25)
    dt = time.perf_counter() - t0
    print(
        f"  [FatosProbe] n={n} | Acc(4-opt): {acc*100:5.1f}% | Open Top-1: {top1_open}/{n} "
        f"| P(alvo) média: {mean_prob*100:.2f}% | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": n,
        "acc": round(acc, 4),
        "open_top1": top1_open,
        "mean_target_prob": round(mean_prob, 4),
        "chance": 0.25,
        "score_0_10": round(score, 2),
        "seconds": round(dt, 1),
    }


def _text_diversity_metrics(texts):
    d2_list, d3_list, rep4_list = [], [], []
    for txt in texts:
        words = re.findall(r"\w+", txt.lower())
        if len(words) >= 4:
            bg = list(zip(words, words[1:]))
            tg = list(zip(words, words[1:], words[2:]))
            qg = list(zip(words, words[1:], words[2:], words[3:]))
            d2_list.append(len(set(bg)) / len(bg))
            d3_list.append(len(set(tg)) / len(tg))
            rep4_list.append(1.0 - (len(set(qg)) / len(qg)))
    d2 = sum(d2_list) / max(1, len(d2_list))
    d3 = sum(d3_list) / max(1, len(d3_list))
    rep4 = sum(rep4_list) / max(1, len(rep4_list))
    sub_score = 10.0 * max(0.0, min(1.0, 0.5 * min(1.0, d2 / 0.85) + 0.5 * (1.0 - min(1.0, rep4 * 2.5))))
    return d2, d3, rep4, sub_score


def eval_generation_health(model, tokenizer, device):
    """
    Mede objetivamente a saúde da geração em DOIS regimes:
      - Greedy puro (temp=0, rep_penalty=1.0): mede repetição intrínseca do modelo sem ajuda.
      - Sampling padrão (temp=0.65, min_p=0.05, rep_penalty=1.15): mede fluência real de uso.
    """
    t0 = time.perf_counter()
    prompts = [
        "Artificial intelligence is a branch of computer science that",
        "In the year 2099, scientists discovered a liquid ocean beneath the ice of Europa, and",
        "Gravity is one of the four fundamental forces of nature. It",
        "A neural network learns patterns from training data by",
        "Once upon a time in a small coastal town, a young inventor built",
        "Climate change affects global oceans primarily through",
    ]

    greedy_texts, sample_texts, samples = [], [], []

    for i, p in enumerate(prompts):
        g_txt = war.gerar_texto(
            model,
            tokenizer,
            p,
            max_tokens=70,
            temperature=0.0,
            rep_penalty=1.0,
            device=device,
            stream=False,
        )
        s_txt = war.gerar_texto(
            model,
            tokenizer,
            p,
            max_tokens=70,
            temperature=0.65,
            top_k=40,
            top_p=0.9,
            min_p=0.05,
            rep_penalty=1.15,
            rep_window=64,
            seed=100 + i,
            device=device,
            stream=False,
        )
        greedy_texts.append(g_txt)
        sample_texts.append(s_txt)
        samples.append({"prompt": p, "greedy": g_txt.strip(), "sampled": s_txt.strip()})

    gd2, gd3, grep4, g_score = _text_diversity_metrics(greedy_texts)
    sd2, sd3, srep4, s_score = _text_diversity_metrics(sample_texts)
    score = 0.5 * g_score + 0.5 * s_score
    dt = time.perf_counter() - t0
    print(
        f"  [Geração]    n={len(prompts)} | Greedy(D2={gd2*100:.1f}%, R4={grep4*100:.1f}%) "
        f"| Sample(D2={sd2*100:.1f}%, R4={srep4*100:.1f}%) | Nota: {score:.2f}/10 ({dt:.1f}s)"
    )
    return {
        "n": len(prompts),
        "greedy": {"distinct_2": round(gd2, 4), "distinct_3": round(gd3, 4), "rep_4gram": round(grep4, 4), "score_0_10": round(g_score, 2)},
        "sampled": {"distinct_2": round(sd2, 4), "distinct_3": round(sd3, 4), "rep_4gram": round(srep4, 4), "score_0_10": round(s_score, 2)},
        "distinct_2": round(sd2, 4),
        "distinct_3": round(sd3, 4),
        "rep_4gram": round(srep4, 4),
        "score_0_10": round(score, 2),
        "samples": samples,
        "seconds": round(dt, 1),
    }


# ==========================================================
# 6. COMPOSIÇÃO FINAL, TABELA DE REFERÊNCIA E COMPARAÇÃO
# ==========================================================

LITERATURE_REFS = {
    "GPT-2 Small (124M, ~40B tok)":  {"wikitext2_ppl": 29.4, "lambada": 32.6, "hellaswag": 31.1, "piqa": 62.9, "arc_easy": 43.8, "winogrande": 51.6, "boolq": 48.7},
    "Pythia-410M (300B tok)":        {"wikitext2_ppl": 16.5, "lambada": 51.4, "hellaswag": 40.6, "piqa": 67.1, "arc_easy": 52.1, "winogrande": 53.8, "boolq": 60.4},
    "GPT-2 Large (774M, ~40B tok)":  {"wikitext2_ppl": 16.4, "lambada": 47.7, "hellaswag": 45.3, "piqa": 70.3, "arc_easy": 53.2, "winogrande": 55.3, "boolq": 60.5},
    "Pythia-1B (300B tok)":          {"wikitext2_ppl": 13.7, "lambada": 56.2, "hellaswag": 47.2, "piqa": 70.7, "arc_easy": 57.0, "winogrande": 53.6, "boolq": 63.5},
}


def compute_overall_scores(res):
    lm_score = 0.5 * res["wikitext2"]["score_0_10"] + 0.5 * res["lambada"]["score_0_10"]

    lit_keys = ["hellaswag", "piqa", "arc_easy", "winogrande", "boolq", "mmlu"]
    lit_score = sum(res[k]["score_0_10"] for k in lit_keys) / len(lit_keys)

    probe_score = (
        0.45 * res["in_context"]["score_0_10"]
        + 0.35 * res["factual_probe"]["score_0_10"]
        + 0.20 * res["generation_health"]["score_0_10"]
    )

    overall = 0.30 * lm_score + 0.50 * lit_score + 0.20 * probe_score
    return {
        "language_modeling_0_10": round(lm_score, 2),
        "literature_benchmarks_0_10": round(lit_score, 2),
        "diagnostic_probes_0_10": round(probe_score, 2),
        "overall_0_10": round(overall, 2),
    }


def print_summary(report, prev_report=None):
    res = report["benchmarks"]
    ov = report["summary_scores"]
    step = report["meta"].get("step", "?")
    vloss = report["meta"].get("val_loss", None)

    print("\n" + "=" * 78)
    print(f"📊 RELATÓRIO PADRONIZADO W.A.R. — STEP {step} ({report['mode'].upper()})")
    if vloss is not None:
        print(f"   Checkpoint Val Loss: {vloss:.4f} (PPL {math.exp(vloss):.2f}) | Tempo total: {report['total_seconds']:.1f}s")
    print("=" * 78)

    rows = [
        ("WikiText-2 (PPL)", f"PPL {res['wikitext2']['ppl']:.2f}", "log(150→6)", res["wikitext2"]["score_0_10"], "wikitext2"),
        ("LAMBADA OpenAI", f"{res['lambada']['acc']*100:.2f}%", "0.0%", res["lambada"]["score_0_10"], "lambada"),
        ("HellaSwag (AccNorm)", f"{res['hellaswag']['acc_norm']*100:.2f}%", "25.0%", res["hellaswag"]["score_0_10"], "hellaswag"),
        ("PIQA (AccNorm)", f"{res['piqa']['acc_norm']*100:.2f}%", "50.0%", res["piqa"]["score_0_10"], "piqa"),
        ("ARC-Easy (AccNorm)", f"{res['arc_easy']['acc_norm']*100:.2f}%", "25.0%", res["arc_easy"]["score_0_10"], "arc_easy"),
        ("WinoGrande", f"{res['winogrande']['acc']*100:.2f}%", "50.0%", res["winogrande"]["score_0_10"], "winogrande"),
        ("BoolQ", f"{res['boolq']['acc']*100:.2f}%", "50.0%", res["boolq"]["score_0_10"], "boolq"),
        ("MMLU subset (AccNorm)", f"{res['mmlu']['acc_norm']*100:.2f}%", "25.0%", res["mmlu"]["score_0_10"], "mmlu"),
        ("Sonda In-Context", f"{res['in_context']['acc']*100:.1f}%", "25.0%", res["in_context"]["score_0_10"], "in_context"),
        ("Sonda Factual", f"{res['factual_probe']['acc']*100:.1f}%", "25.0%", res["factual_probe"]["score_0_10"], "factual_probe"),
        ("Saúde de Geração", f"D2 {res['generation_health']['distinct_2']*100:.1f}% / R4 {res['generation_health']['rep_4gram']*100:.1f}%", "—", res["generation_health"]["score_0_10"], "generation_health"),
    ]

    header = f"{'Benchmark':24s} | {'Métrica Bruta':18s} | {'Acaso':10s} | {'Nota (0-10)':11s}"
    if prev_report:
        header += " | Delta"
    print(header)
    print("-" * len(header))

    for name, metric, chance_str, sc, key in rows:
        line = f"{name:24s} | {metric:18s} | {chance_str:10s} | {sc:6.2f} / 10"
        if prev_report and key in prev_report.get("benchmarks", {}):
            delta = sc - prev_report["benchmarks"][key]["score_0_10"]
            line += f" | {delta:+.2f}"
        print(line)

    print("-" * len(header))
    print(f"  • Modelagem de Linguagem (30%)  : {ov['language_modeling_0_10']:5.2f} / 10")
    print(f"  • Benchmarks da Literatura (50%): {ov['literature_benchmarks_0_10']:5.2f} / 10")
    print(f"  • Sondas Diagnósticas (20%)     : {ov['diagnostic_probes_0_10']:5.2f} / 10")
    delta_ov = ""
    if prev_report and "summary_scores" in prev_report:
        d = ov["overall_0_10"] - prev_report["summary_scores"]["overall_0_10"]
        delta_ov = f" ({d:+.2f} vs step {prev_report['meta'].get('step', '?')})"
    print(f"  ★ NOTA GERAL NORMALIZADA (0-10) : {ov['overall_0_10']:5.2f} / 10{delta_ov}")
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(description="Suite padronizada de benchmarks (0-10) para o W.A.R.")
    parser.add_argument("--ckpt", default=war.CHECKPOINT_PATH, help="Caminho do checkpoint .pt")
    parser.add_argument("--mode", default="fp32", choices=["fp32", "bf16", "fp16"], help="FP32 é 3x mais rápido em prefill na CPU")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--n", type=int, default=200, help="Amostras por benchmark (padrão: 200; use 0 para split inteiro)")
    parser.add_argument("--wikitext-tokens", type=int, default=20480, help="Tokens do WikiText-2 test (0 para inteiro)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None, help="Arquivo JSON de saída")
    parser.add_argument("--compare", default=None, help="JSON anterior para mostrar o delta")
    args = parser.parse_args()

    t_all = time.perf_counter()
    model, tokenizer, meta = war.load_war_model(
        checkpoint_path=args.ckpt,
        precision=args.mode,
        device=war.DEVICE,
        num_threads=args.threads,
        verbose=True,
    )

    print("\n[0/3] Validando motor de avaliação (Prefix KV-Cache vs Forward puro)...")
    verify_prefix_cache_equivalence(model, tokenizer, war.DEVICE)

    results = {}
    print("\n[1/3] Modelagem de Linguagem (WikiText-2 & LAMBADA)...")
    results["wikitext2"] = eval_wikitext2(model, tokenizer, war.DEVICE, max_tokens=args.wikitext_tokens)
    results["lambada"] = eval_lambada(model, tokenizer, war.DEVICE, limit=args.n, seed=args.seed)

    print("\n[2/3] Benchmarks Padronizados da Literatura (0-shot, Log-Likelihood)...")
    results["hellaswag"] = eval_hellaswag(model, tokenizer, war.DEVICE, limit=args.n, seed=args.seed)
    results["piqa"] = eval_piqa(model, tokenizer, war.DEVICE, limit=args.n, seed=args.seed)
    results["arc_easy"] = eval_arc_easy(model, tokenizer, war.DEVICE, limit=args.n, seed=args.seed)
    results["winogrande"] = eval_winogrande(model, tokenizer, war.DEVICE, limit=args.n, seed=args.seed)
    results["boolq"] = eval_boolq(model, tokenizer, war.DEVICE, limit=args.n, seed=args.seed)
    results["mmlu"] = eval_mmlu(model, tokenizer, war.DEVICE, limit=args.n, seed=args.seed)

    print("\n[3/3] Sondas Diagnósticas (Induction Heads, Fatos & Geração)...")
    results["in_context"] = eval_in_context_retrieval(model, tokenizer, war.DEVICE)
    results["factual_probe"] = eval_factual_probe(model, tokenizer, war.DEVICE)
    results["generation_health"] = eval_generation_health(model, tokenizer, war.DEVICE)

    summary = compute_overall_scores(results)
    total_s = time.perf_counter() - t_all

    report = {
        "checkpoint": str(args.ckpt),
        "mode": args.mode,
        "samples_per_benchmark": args.n,
        "seed": args.seed,
        "meta": meta,
        "benchmarks": results,
        "summary_scores": summary,
        "total_seconds": round(total_s, 1),
    }

    prev_report = None
    if args.compare and os.path.exists(args.compare):
        with open(args.compare, "r", encoding="utf-8") as f:
            prev_report = json.load(f)

    print_summary(report, prev_report=prev_report)

    step_tag = meta.get("step", "unknown")
    out_path = Path(args.out) if args.out else (SCRIPT_DIR / f"benchmark_step_{step_tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Relatório completo salvo em: {out_path}")


if __name__ == "__main__":
    main()
