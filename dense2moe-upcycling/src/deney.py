"""Tek bir deney koşumu: model kur -> (opsiyonel) MoE'ye çevir -> LoRA -> eğit -> değerlendir -> kaydet."""
import gc
import json
import os
import random

import numpy as np
import torch

import moe
import ortak


def run_name(cfg):
    full = cfg.get("method", "lora") == "full"
    tune = f"full_lr{cfg['lr']:g}" if full else f"r{cfg['lora_r']}"
    if cfg["type"] == "dense":
        base = f"dense_{tune}"
    else:
        base = f"moe_e{cfg['num_experts']}k{cfg['top_k']}_aux{cfg['aux_coef']}_{tune}"
    prefix = f"{cfg['data']}_" if cfg.get("data", "csqa") != "csqa" else ""
    return f"{prefix}{base}_ep{cfg['epochs']}_s{cfg['seed']}"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run(cfg, data, out_dir, model_name="Qwen/Qwen2.5-0.5B-Instruct"):
    name = run_name(cfg)
    path = os.path.join(out_dir, name + ".json")
    if os.path.exists(path):
        print(f"[atlandı] {name} zaten var")
        with open(path) as f:
            return json.load(f)
    print(f"\n===== {name} =====")
    train_data, dev_data, test_data = data
    set_seed(cfg["seed"])

    model, tok = ortak.load_model(model_name)
    if cfg["type"] == "moe":
        moe.upcycle(model, num_experts=cfg["num_experts"], top_k=cfg["top_k"])

    if cfg.get("method", "lora") == "full":
        for p in model.parameters():      # tam eğitim: bütün parametreler
            p.requires_grad = True
    else:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05,
            target_modules=["gate_proj", "up_proj", "down_proj"], bias="none"))
        for n, p in model.named_parameters():
            if ".router." in n:
                p.requires_grad = True
    params = moe.count_params(model)
    print(f"toplam={params['total']/1e6:.0f}M aktif={params['active']/1e6:.0f}M eğitilen={params['trainable']/1e6:.2f}M")

    is_moe = cfg["type"] == "moe"
    info = ortak.train(
        model, tok, train_data, dev_data, epochs=cfg["epochs"], lr=cfg["lr"],
        bs=cfg["bs"], grad_accum=cfg.get("grad_accum", 1), seed=cfg["seed"], log_every=200,
        router_lr=cfg.get("router_lr") if is_moe else None,
        extra_loss_fn=(lambda: moe.aux_loss(model)) if is_moe else None,
        extra_loss_coef=cfg.get("aux_coef", 0.0) if is_moe else 0.0)
    ev = ortak.full_eval(model, tok, test_data)
    result = {"name": name, "cfg": cfg, "params": params, **info, **ev}
    if is_moe:
        result["expert_usage"] = moe.routing_stats(model, tok, test_data, ortak._encode)
        sources = sorted({ex.get("source", "csqa") for ex in test_data})
        if len(sources) > 1:   # veri seti bazında uzman kullanımı (uzmanlaşma analizi)
            result["expert_usage_by_source"] = {
                src: moe.routing_stats(model, tok, [ex for ex in test_data if ex.get("source", "csqa") == src], ortak._encode)
                for src in sources}
    if len(ev["test_acc_by_source"]) > 1:
        print("    veri seti bazında:", {k: round(v, 4) for k, v in ev["test_acc_by_source"].items()})
    print(f"--> dev={info['history'][-1]['dev_acc']:.4f}  test={ev['test_acc']:.4f}  "
          f"test(karışık)={ev['test_acc_shuffled']:.4f}  süre={info['train_time_s']/60:.1f}dk  "
          f"bellek={info['peak_mem_gb']}GB")

    os.makedirs(out_dir, exist_ok=True)
    ortak.save_json(result, path)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def mcnemar(preds_a, preds_b, gold):
    """Eşleştirilmiş McNemar testi (süreklilik düzeltmeli).
    b: A doğru & B yanlış, c: A yanlış & B doğru. Dönüş: (b, c, p_değeri)."""
    from math import erf, sqrt
    b = sum(pa == g and pb != g for pa, pb, g in zip(preds_a, preds_b, gold))
    c = sum(pa != g and pb == g for pa, pb, g in zip(preds_a, preds_b, gold))
    if b + c == 0:
        return b, c, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p = 1 - erf(sqrt(chi2 / 2))   # 1 serbestlik dereceli ki-kare -> p
    return b, c, p
