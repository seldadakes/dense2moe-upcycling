"""Tüm adımlarda ortak kullanılan kodlar: veri, prompt, değerlendirme, eğitim döngüsü."""
import json
import math
import random
import time
from collections import Counter

import torch
import torch.nn.functional as F

LETTERS = "ABCDE"
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# bf16 destekleyen GPU'larda (L4, A100, G4) bf16, T4'te fp16 kullanılır
AMP_DTYPE = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16


# ----------------------------------------------------------------------------- veri
def convert(ex, source="csqa"):
    q = ex["question"] if "question" in ex else ex["question_stem"]   # OpenBookQA: question_stem
    return {"question": q.strip(),
            "choices": [c.strip() for c in ex["choices"]["text"]],
            "answer": list(ex["choices"]["label"]).index(ex["answerKey"]),
            "source": source}


def load_csqa():
    """train (~9241) / dev (500) / test (1221) — 1. adımla birebir aynı bölme."""
    from datasets import load_dataset
    raw = load_dataset("tau/commonsense_qa")
    full_train = [convert(ex) for ex in raw["train"]]
    test = [convert(ex) for ex in raw["validation"]]
    random.Random(SEED).shuffle(full_train)
    return full_train[500:], full_train[:500], test


def load_mix():
    """Çok alanlı karışım: CommonsenseQA + ARC-Easy + OpenBookQA.
    train: üç setin train kısmı (CSQA'dan 500 soru dev için ayrılır, adım 1 ile aynı bölme)
    dev:   CSQA dev (500) + ARC-Easy validation + OpenBookQA validation
    test:  CSQA validation (1221) + ARC-Easy test + OpenBookQA test"""
    from datasets import load_dataset
    csqa_train, csqa_dev, csqa_test = load_csqa()
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy")
    obqa = load_dataset("allenai/openbookqa", "main")

    def conv(split, src):
        out = []
        for ex in split:
            c = convert(ex, src)
            if 2 <= len(c["choices"]) <= len(LETTERS):
                out.append(c)
        return out

    train = csqa_train + conv(arc["train"], "arc_easy") + conv(obqa["train"], "obqa")
    dev = csqa_dev + conv(arc["validation"], "arc_easy") + conv(obqa["validation"], "obqa")
    test = csqa_test + conv(arc["test"], "arc_easy") + conv(obqa["test"], "obqa")
    random.Random(SEED).shuffle(train)
    return train, dev, test


def shuffle_choices(ex, rng):
    order = list(range(len(ex["choices"])))
    rng.shuffle(order)
    return {**ex, "choices": [ex["choices"][j] for j in order],
            "answer": order.index(ex["answer"])}


def letter_dist(answers):
    c = Counter(answers)
    return {L: round(c[i] / max(1, len(answers)), 3) for i, L in enumerate(LETTERS)}


# ----------------------------------------------------------------------------- model
def build_prompt(tok, ex):
    body = f"Question: {ex['question']}\n"
    body += "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(ex["choices"]))
    body += "\nAnswer with only the letter of the correct option."
    return tok.apply_chat_template([{"role": "user", "content": body}],
                                   tokenize=False, add_generation_prompt=True)


def load_model(name, dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(DEVICE)
    return model, tok


def letter_ids(tok):
    ids = []
    for L in LETTERS:
        t = tok.encode(L, add_special_tokens=False)
        assert len(t) == 1, f"{L} tek token değil: {t}"
        ids.append(t[0])
    return ids


def _encode(tok, batch):
    enc = tok([build_prompt(tok, ex) for ex in batch], return_tensors="pt", padding=True)
    ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    return ids, mask, pos


def _last_logits(model, ids, mask, pos):
    try:  # sadece son konumun logit'ini hesapla (bellek tasarrufu)
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1)
    except TypeError:
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos)
    return out.logits[:, -1, :].float()


@torch.no_grad()
def predict(model, tok, data, bs=32, amp=True):
    """amp=False: tam fp32 hesap (eşdeğerlik testinde birebir karşılaştırma için)."""
    was_training = model.training
    model.eval()
    lid = torch.tensor(letter_ids(tok), device=DEVICE)
    preds = []
    for i in range(0, len(data), bs):
        batch = data[i:i + bs]
        ids, mask, pos = _encode(tok, batch)
        with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE == "cuda" and amp)):
            logits = _last_logits(model, ids, mask, pos)
        scores = logits[:, lid]
        n = torch.tensor([len(ex["choices"]) for ex in batch], device=DEVICE)
        invalid = torch.arange(len(LETTERS), device=DEVICE)[None, :] >= n[:, None]
        scores = scores.masked_fill(invalid, float("-inf"))   # olmayan şıkları ele
        preds += scores.argmax(-1).tolist()
    model.train(was_training)
    return preds


def accuracy(preds, data):
    return sum(p == ex["answer"] for p, ex in zip(preds, data)) / len(data)


def full_eval(model, tok, test):
    """Test doğruluğu + tahmin dağılımı + şık karıştırma testi."""
    preds = predict(model, tok, test)
    rng = random.Random(SEED)
    test_shuf = [shuffle_choices(ex, rng) for ex in test]
    preds_shuf = predict(model, tok, test_shuf)
    per_source = {}
    for src in sorted({ex.get("source", "csqa") for ex in test}):
        idx = [i for i, ex in enumerate(test) if ex.get("source", "csqa") == src]
        per_source[src] = sum(preds[i] == test[i]["answer"] for i in idx) / len(idx)
    return {"preds": preds, "preds_shuffled": preds_shuf, "test_acc_by_source": per_source,
            "test_acc": accuracy(preds, test),
            "test_acc_shuffled": accuracy(preds_shuf, test_shuf),
            "pred_dist": letter_dist(preds),
            "gold_dist": letter_dist([ex["answer"] for ex in test])}


# ----------------------------------------------------------------------------- eğitim
def train(model, tok, train_data, dev_data, epochs=2, lr=2e-4, bs=16, grad_accum=1,
          warmup_ratio=0.05, extra_loss_fn=None, extra_loss_coef=0.0, log_every=50,
          shuffle_aug=True, seed=SEED, router_lr=None):
    """requires_grad=True olan parametreleri eğitir (LoRA, router ya da tamamı).
    router_lr: verilirse router katmanları bu öğrenme oranıyla eğitilir.
    extra_loss_fn: MoE adımında yük dengeleme kaybı için kullanılacak (şimdilik None)."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    if router_lr is None:
        groups = [{"params": params, "lr": lr}]
    else:  # router (sıfırdan başlayan katman) için ayrı öğrenme oranı
        groups = [{"params": [p for n, p in named if ".router." not in n], "lr": lr},
                  {"params": [p for n, p in named if ".router." in n], "lr": router_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_data) / (bs * grad_accum))
    total = steps_per_epoch * epochs
    warm = max(1, int(warmup_ratio * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
    use_scaler = DEVICE == "cuda" and AMP_DTYPE == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    lid = letter_ids(tok)

    history, step, micro = [], 0, 0
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    t0 = time.time()
    for ep in range(epochs):
        rng = random.Random(seed + ep)
        data = [shuffle_choices(ex, rng) for ex in train_data] if shuffle_aug else list(train_data)
        rng.shuffle(data)
        run_loss, run_n = 0.0, 0
        for i in range(0, len(data), bs):
            batch = data[i:i + bs]
            ids, mask, pos = _encode(tok, batch)
            target = torch.tensor([lid[ex["answer"]] for ex in batch], device=DEVICE)
            with torch.autocast("cuda", dtype=AMP_DTYPE, enabled=DEVICE == "cuda"):
                logits = _last_logits(model, ids, mask, pos)
            loss = F.cross_entropy(logits, target)
            if extra_loss_fn is not None and extra_loss_coef > 0:
                loss = loss + extra_loss_coef * extra_loss_fn()
            scaler.scale(loss / grad_accum).backward()
            run_loss += loss.item()
            run_n += 1
            micro += 1
            if micro % grad_accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % log_every == 0:
                print(f"  epoch {ep + 1} adım {step}/{total}  kayıp={run_loss / run_n:.4f}  "
                      f"geçen={time.time() - t0:.0f}s", flush=True)
                history.append({"step": step, "loss": run_loss / run_n})
                run_loss, run_n = 0.0, 0
        dev_acc = accuracy(predict(model, tok, dev_data), dev_data)
        print(f"epoch {ep + 1} bitti  dev doğruluğu={dev_acc:.4f}  geçen={time.time() - t0:.0f}s", flush=True)
        history.append({"epoch": ep + 1, "dev_acc": dev_acc})
    info = {"train_time_s": round(time.time() - t0, 1),
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEVICE == "cuda" else None,
            "history": history}
    return info


def count_params(model):
    total = sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
