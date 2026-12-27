"""Rapor tabloları ve grafikleri: Drive'daki sonuç dosyalarını okur, tabloları
(CSV + LaTeX) ve figürleri (PDF + PNG) üretir. GPU gerektirmez."""
import glob
import json
import os
import re
from collections import Counter, defaultdict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import deney

# ----------------------------------------------------------------------------- stil
DENSE_C, MOE_C, THIRD_C = "#257de0", "#f47230", "#00b894"   # doğrulanmış kategorik slotlar 1-3
DENSE_M, MOE_M = "o", "s"            # renge ek olarak şekil: gri baskıda da ayırt edilir
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
COL1, COL2 = 3.5, 7.16              # IEEE tek / çift sütun genişliği (inç)

matplotlib.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def tr(x, d=2):
    """Sayıyı Türkçe ondalık ayırıcıyla (virgül) yazar."""
    return f"{x:.{d}f}".replace(".", ",")


_TICK = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


class Rapor:
    def __init__(self, root, out):
        self.root, self.out = root, out
        os.makedirs(out, exist_ok=True)
        self.runs = {}
        for sub, gpu in [("adim4_deneyler", "L4"), ("adim5_deneyler", "A100"), ("adim6_cok_alanli", "L4")]:
            for f in sorted(glob.glob(f"{root}/{sub}/*.json")):
                r = json.load(open(f))
                r["_gpu"] = gpu
                self.runs[r["name"]] = r
        print(f"{len(self.runs)} koşum yüklendi")

    # ------------------------------------------------------------------ yardımcılar
    def group(self, prefix, seeds=(0, 1, 2)):
        return [self.runs[f"{prefix}_s{s}"] for s in seeds if f"{prefix}_s{s}" in self.runs]

    @staticmethod
    def dev(r):
        return r["history"][-1]["dev_acc"]

    @staticmethod
    def balance(r):
        return float(np.array(r["expert_usage"]).max(axis=1).mean())

    @staticmethod
    def ms(xs, digits=2):
        xs = np.array(xs, dtype=float) * 100
        if len(xs) == 0:
            return "–"
        return f"{tr(xs.mean(), digits)} ± {tr(xs.std(ddof=1), digits)}" if len(xs) > 1 else tr(xs[0], digits)

    def save_table(self, df, name, caption):
        df = df.apply(lambda col: col.map(lambda v: tr(v, 1) if isinstance(v, float) else v))
        df.to_csv(f"{self.out}/{name}.csv", index=False, sep=";")   # Türkçe Excel ile uyumlu
        with open(f"{self.out}/{name}.tex", "w") as f:
            f.write(df.to_latex(index=False, escape=True, caption=caption, label=f"tab:{name}"))
        print(f"\n{caption}  ->  {name}.csv / .tex")
        try:
            from IPython.display import display
            display(df)
        except ImportError:
            print(df.to_string(index=False))

    def save_fig(self, fig, name):
        for ax in fig.axes:   # eksen değerlerinde ondalık virgül
            ax.yaxis.set_major_formatter(_TICK)
        fig.savefig(f"{self.out}/{name}.pdf")
        fig.savefig(f"{self.out}/{name}.png", dpi=300)
        print(f"figür kaydedildi -> {name}.pdf / .png")
        plt.show()

    # ------------------------------------------------------------------ tablolar
    def tablo_veri(self, csqa, mix):
        rows = []
        for name, (tr, dv, te) in [("CommonsenseQA (tek alan)", csqa), ("Çok alanlı karışım", mix)]:
            rows.append({"Veri": name, "Eğitim": len(tr), "Dev": len(dv), "Test": len(te)})
        for src in ("csqa", "arc_easy", "obqa"):
            c = [sum(ex.get("source", "csqa") == src for ex in d) for d in mix]
            rows.append({"Veri": f"  karışım içinde: {src}", "Eğitim": c[0], "Dev": c[1], "Test": c[2]})
        self.save_table(pd.DataFrame(rows), "tablo1_veri", "Veri setleri ve bölmeler")

    def tablo_baz(self):
        a1 = json.load(open(f"{self.root}/adim1_sonuclar.json"))
        a3 = json.load(open(f"{self.root}/adim3_moe_e4k2_lora/sonuclar.json"))["equivalence"]
        rows = [
            {"Model / ölçüm": "Rastgele tahmin", "Test doğruluğu (%)": "20,00"},
            {"Model / ölçüm": "Çoğunluk sınıfı", "Test doğruluğu (%)": tr(a1['majority_baseline']*100)},
            {"Model / ölçüm": "Dense zero-shot", "Test doğruluğu (%)": tr(a1['zero_shot_acc']*100)},
            {"Model / ölçüm": "Dense zero-shot, şıklar karıştırılmış", "Test doğruluğu (%)": tr(a1['zero_shot_acc_shuffled']*100)},
            {"Model / ölçüm": "Dense zero-shot (fp32)", "Test doğruluğu (%)": tr(a3['dense_fp32_acc']*100)},
            {"Model / ölçüm": "MoE, dönüşüm sonrası eğitimsiz (fp32)", "Test doğruluğu (%)": tr(a3['moe_fp32_acc']*100)},
            {"Model / ölçüm": "Dönüşümle değişen tahmin sayısı", "Test doğruluğu (%)": f"{a3['changed_preds']} / 1221"},
        ]
        self.save_table(pd.DataFrame(rows), "tablo2_baz_ve_esdegerlik",
                        "Baz çizgileri ve dönüşüm eşdeğerlik testi (CommonsenseQA test, 1.221 soru)")

    MAIN = [  # (etiket, önek, yöntem)
        ("Dense", "dense_r16_ep2", "LoRA r16"),
        ("Dense", "dense_r64_ep2", "LoRA r64"),
        ("MoE 4u top-2, aux 0,01", "moe_e4k2_aux0.01_r16_ep2", "LoRA r16"),
        ("MoE 4u top-2, aux 0,1", "moe_e4k2_aux0.1_r16_ep2", "LoRA r16"),
        ("Dense", "dense_full_lr1e-05_ep2", "Tam eğitim"),
        ("MoE 4u top-2, aux 0,1", "moe_e4k2_aux0.1_full_lr1e-05_ep2", "Tam eğitim"),
    ]

    def tablo_ana(self):
        rows = []
        for label, prefix, method in self.MAIN:
            rs = self.group(prefix)
            if not rs:
                continue
            p = rs[0]["params"]
            rows.append({"Model": label, "Yöntem": method, "n": len(rs),
                         "Toplam (M)": round(p["total"] / 1e6), "Aktif (M)": round(p["active"] / 1e6),
                         "Eğitilen (M)": round(p["trainable"] / 1e6, 1),
                         "Dev (%)": self.ms([self.dev(r) for r in rs]),
                         "Test (%)": self.ms([r["test_acc"] for r in rs]),
                         "Test, karışık şık (%)": self.ms([r["test_acc_shuffled"] for r in rs]),
                         "Bellek (GB)": round(float(np.mean([r["peak_mem_gb"] for r in rs])), 1)})
        self.save_table(pd.DataFrame(rows), "tablo3_ana_karsilastirma",
                        "Ana karşılaştırma, CommonsenseQA (3 seed, ortalama ± std)")

    ABL = [
        ("4u top-2, aux 0", "moe_e4k2_aux0.0_r16_ep2_s0"),
        ("4u top-2, aux 0,01", "moe_e4k2_aux0.01_r16_ep2_s0"),
        ("4u top-2, aux 0,1", "moe_e4k2_aux0.1_r16_ep2_s0"),
        ("2u top-1, aux 0,01", "moe_e2k1_aux0.01_r16_ep2_s0"),
        ("4u top-1, aux 0,01", "moe_e4k1_aux0.01_r16_ep2_s0"),
        ("8u top-1, aux 0,01", "moe_e8k1_aux0.01_r16_ep2_s0"),
        ("8u top-2, aux 0,01", "moe_e8k2_aux0.01_r16_ep2_s0"),
    ]

    def tablo_ablasyon(self):
        rows = []
        d = self.runs.get("dense_r16_ep2_s0")
        if d:
            rows.append({"Ayar": "Dense (referans)", "Toplam (M)": round(d["params"]["total"] / 1e6),
                         "Aktif (M)": round(d["params"]["active"] / 1e6), "Dev (%)": tr(self.dev(d)*100),
                         "Test (%)": tr(d['test_acc']*100), "En büyük uzman payı": "–", "Dengeli": "–",
                         "Süre (dk)": round(d["train_time_s"] / 60, 1), "Bellek (GB)": d["peak_mem_gb"]})
        for label, name in self.ABL:
            r = self.runs.get(name)
            if not r:
                continue
            E = np.array(r["expert_usage"]).shape[1]
            rows.append({"Ayar": label, "Toplam (M)": round(r["params"]["total"] / 1e6),
                         "Aktif (M)": round(r["params"]["active"] / 1e6), "Dev (%)": tr(self.dev(r)*100),
                         "Test (%)": tr(r['test_acc']*100), "En büyük uzman payı": tr(self.balance(r)),
                         "Dengeli": tr(1/E), "Süre (dk)": round(r["train_time_s"] / 60, 1),
                         "Bellek (GB)": r["peak_mem_gb"]})
        self.save_table(pd.DataFrame(rows), "tablo4_ablasyon",
                        "MoE ablasyonları, CommonsenseQA, LoRA r16, seed 0, L4 GPU")

    def tablo_epoch(self):
        rows = []
        for e in (1, 2, 3, 4):
            row = {"Epoch": e}
            for label, prefix in [("Dense", "dense_r16"), ("MoE", "moe_e4k2_aux0.1_r16")]:
                r = self.runs.get(f"{prefix}_ep{e}_s0")
                row[f"{label} dev (%)"] = tr(self.dev(r)*100) if r else "–"
                row[f"{label} test (%)"] = tr(r['test_acc']*100) if r else "–"
            rows.append(row)
        self.save_table(pd.DataFrame(rows), "tablo5_epoch",
                        "Epoch sayısının etkisi, CommonsenseQA, LoRA r16, seed 0")

    def tablo_cok_alan(self):
        rows = []
        for label, prefix in [("Dense", "mix_dense_r16_ep2"), ("MoE 4u top-2, aux 0,1", "mix_moe_e4k2_aux0.1_r16_ep2")]:
            rs = self.group(prefix)
            if not rs:
                continue
            row = {"Model": label, "n": len(rs), "Birleşik (%)": self.ms([r["test_acc"] for r in rs])}
            for src, nm in [("arc_easy", "ARC-Easy"), ("csqa", "CommonsenseQA"), ("obqa", "OpenBookQA")]:
                row[f"{nm} (%)"] = self.ms([r["test_acc_by_source"][src] for r in rs])
            row["Bellek (GB)"] = round(float(np.mean([r["peak_mem_gb"] for r in rs])), 1)
            rows.append(row)
        self.save_table(pd.DataFrame(rows), "tablo6_cok_alanli",
                        "Çok alanlı deney (CSQA + ARC-Easy + OBQA, 4.097 test sorusu, 3 seed)")

    def tablo_mcnemar(self, gold_csqa, gold_mix):
        comps = [
            ("CSQA, LoRA", "dense_r16_ep2", "moe_e4k2_aux0.01_r16_ep2", gold_csqa),
            ("CSQA, LoRA", "dense_r16_ep2", "moe_e4k2_aux0.1_r16_ep2", gold_csqa),
            ("CSQA, eşit eğitilen param.", "dense_r64_ep2", "moe_e4k2_aux0.01_r16_ep2", gold_csqa),
            ("CSQA, tam eğitim", "dense_full_lr1e-05_ep2", "moe_e4k2_aux0.1_full_lr1e-05_ep2", gold_csqa),
            ("Çok alanlı, LoRA", "mix_dense_r16_ep2", "mix_moe_e4k2_aux0.1_r16_ep2", gold_mix),
        ]
        rows = []
        for setting, a, b, gold in comps:
            A, B = self.group(a), self.group(b)
            pairs = [(x, y) for x in A for y in B if x["cfg"]["seed"] == y["cfg"]["seed"]]
            if not pairs:
                continue
            per_seed, diffs = [], []
            for x, y in pairs:
                nb, nc, p = deney.mcnemar(x["preds"], y["preds"], gold)
                per_seed.append(f"s{x['cfg']['seed']}: {nb}/{nc}, p={tr(p, 3)}")
                diffs.append(y["test_acc"] - x["test_acc"])
            nb, nc, p = deney.mcnemar(sum((x["preds"] for x, _ in pairs), []),
                                      sum((y["preds"] for _, y in pairs), []), gold * len(pairs))
            rows.append({"Ayar": setting, "Dense": a, "MoE": b,
                         "Fark MoE−Dense (puan)": ("+" if np.mean(diffs) >= 0 else "") + tr(np.mean(diffs)*100),
                         "Seed bazında b/c, p": "; ".join(per_seed),
                         "Birleşik b/c": f"{nb}/{nc}", "Birleşik p": tr(p, 3),
                         "Sonuç": ("MoE anlamlı iyi" if nc > nb else "Dense anlamlı iyi") if p < 0.05 else "Anlamlı fark yok"})
        self.save_table(pd.DataFrame(rows), "tablo7_mcnemar",
                        "Eşleştirilmiş McNemar testleri (b: yalnız dense doğru, c: yalnız MoE doğru)")

    # ------------------------------------------------------------------ figürler
    def _dot(self, ax, x, vals, color, marker, label=None):
        v = np.array(vals) * 100
        ax.scatter(np.full(len(v), x) + np.linspace(-0.06, 0.06, len(v)), v, s=10, color=color,
                   alpha=0.45, marker=marker, linewidths=0, zorder=2)
        ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt=marker, color=color,
                    ms=6, capsize=3, elinewidth=1.2, mec="white", mew=1.0, zorder=3, label=label)

    def fig_ana(self, zero_shot):
        fig, axes = plt.subplots(1, 2, figsize=(COL2, 2.6), gridspec_kw={"width_ratios": [1, 1.3]})
        ax = axes[0]
        groups = [("LoRA r16", "dense_r16_ep2", "moe_e4k2_aux0.1_r16_ep2"),
                  ("Tam eğitim", "dense_full_lr1e-05_ep2", "moe_e4k2_aux0.1_full_lr1e-05_ep2")]
        for i, (g, d, m) in enumerate(groups):
            self._dot(ax, i - 0.15, [r["test_acc"] for r in self.group(d)], DENSE_C, DENSE_M, "Dense" if i == 0 else None)
            self._dot(ax, i + 0.15, [r["test_acc"] for r in self.group(m)], MOE_C, MOE_M, "MoE (4u, top-2, aux 0,1)" if i == 0 else None)
        ax.axhline(zero_shot * 100, color=INK2, ls="--", lw=0.8)
        ax.text(1.45, zero_shot * 100 + 0.4, f"zero-shot {tr(zero_shot*100, 1)}", color=INK2, fontsize=6.5, ha="right")
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g for g, _, _ in groups]); ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel("Test doğruluğu (%)"); ax.set_title("(a) CommonsenseQA", loc="left")
        ax.grid(axis="x", visible=False)

        ax = axes[1]
        cats = [("Birleşik", None), ("ARC-Easy", "arc_easy"), ("CSQA", "csqa"), ("OBQA", "obqa")]
        D, M = self.group("mix_dense_r16_ep2"), self.group("mix_moe_e4k2_aux0.1_r16_ep2")
        for i, (nm, src) in enumerate(cats):
            get = (lambda r: r["test_acc"]) if src is None else (lambda r, s=src: r["test_acc_by_source"][s])
            self._dot(ax, i - 0.15, [get(r) for r in D], DENSE_C, DENSE_M)
            self._dot(ax, i + 0.15, [get(r) for r in M], MOE_C, MOE_M)
        ax.set_xticks(range(len(cats))); ax.set_xticklabels([c for c, _ in cats]); ax.set_xlim(-0.5, 3.5)
        ax.set_title("(b) Çok alanlı karışım", loc="left"); ax.grid(axis="x", visible=False)
        fig.text(0.5, -0.03, "Büyük işaret: 3 seed ortalaması ± std; küçük soluk işaretler: tek tek seed'ler.",
                 ha="center", fontsize=6.5, color=INK2)
        plt.tight_layout(rect=(0, 0, 1, 0.93))
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
        self.save_fig(fig, "fig1_ana_karsilastirma")

    def fig_aux(self):
        aux = [0.0, 0.01, 0.1]
        names = {0.0: "moe_e4k2_aux0.0_r16_ep2", 0.01: "moe_e4k2_aux0.01_r16_ep2", 0.1: "moe_e4k2_aux0.1_r16_ep2"}
        fig, axes = plt.subplots(1, 2, figsize=(COL1 * 1.6, 2.2))
        xs = range(len(aux))
        for ax, key, ylabel, title in [
                (axes[0], "bal", "Katman başına en büyük\nuzman payı (ort.)", "(a) Yük dengesi"),
                (axes[1], "acc", "Test doğruluğu (%)", "(b) Doğruluk")]:
            means, stds = [], []
            for a in aux:
                rs = self.group(names[a])
                v = [self.balance(r) for r in rs] if key == "bal" else [r["test_acc"] * 100 for r in rs]
                means.append(np.mean(v)); stds.append(np.std(v, ddof=1) if len(v) > 1 else 0)
                ax.scatter([aux.index(a)] * len(v), v, s=10, color=MOE_C, alpha=0.45, marker=MOE_M, linewidths=0)
            ax.errorbar(xs, means, yerr=stds, fmt="s-", color=MOE_C, ms=5, capsize=3, lw=1.5, mec="white", mew=0.8)
            ax.set_xticks(list(xs)); ax.set_xticklabels(["0", "0,01", "0,1"]); ax.set_xlabel("Yük dengeleme katsayısı")
            ax.set_ylabel(ylabel); ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)
        axes[0].axhline(0.25, color=INK2, ls="--", lw=0.8)
        axes[0].text(2.1, 0.255, "dengeli = 0,25", color=INK2, fontsize=6.5, ha="right", va="bottom")
        d = [r["test_acc"] * 100 for r in self.group("dense_r16_ep2")]
        axes[1].axhline(np.mean(d), color=DENSE_C, ls="--", lw=0.8)
        axes[1].text(0.08, np.mean(d) - 0.06, f"dense ort. {tr(np.mean(d), 1)}", color=INK2, fontsize=6.5, ha="left", va="top")
        fig.text(0.5, -0.05, "MoE 4u top-2, LoRA r16, CommonsenseQA. aux 0: tek seed; 0,01 ve 0,1: 3 seed (ort. ± std).",
                 ha="center", fontsize=6.5, color=INK2)
        plt.tight_layout()
        self.save_fig(fig, "fig2_yuk_dengeleme")

    def fig_epoch(self):
        fig, axes = plt.subplots(1, 2, figsize=(COL1 * 1.6, 2.2), sharey=True)
        for prefix, label, c, mk in [("dense_r16", "Dense", DENSE_C, DENSE_M),
                                     ("moe_e4k2_aux0.1_r16", "MoE (aux 0,1)", MOE_C, MOE_M)]:
            eps = [e for e in (1, 2, 3, 4) if f"{prefix}_ep{e}_s0" in self.runs]
            rs = [self.runs[f"{prefix}_ep{e}_s0"] for e in eps]
            axes[0].plot(eps, [self.dev(r) * 100 for r in rs], marker=mk, color=c, lw=1.5, ms=5, mec="white", label=label)
            axes[1].plot(eps, [r["test_acc"] * 100 for r in rs], marker=mk, color=c, lw=1.5, ms=5, mec="white", label=label)
        for ax, t in zip(axes, ["(a) Dev", "(b) Test"]):
            ax.set_title(t, loc="left"); ax.set_xlabel("Epoch"); ax.set_xticks([1, 2, 3, 4])
        axes[0].set_ylabel("Doğruluk (%)"); axes[1].legend(loc="lower left")
        fig.text(0.5, -0.05, "CommonsenseQA, LoRA r16, seed 0.", ha="center", fontsize=6.5, color=INK2)
        plt.tight_layout()
        self.save_fig(fig, "fig3_epoch")

    def fig_heatmap(self):
        panels = [("(a) LoRA, aux 0", "moe_e4k2_aux0.0_r16_ep2_s0"),
                  ("(b) LoRA, aux 0,1", "moe_e4k2_aux0.1_r16_ep2_s0"),
                  ("(c) Tam eğitim, aux 0,1", "moe_e4k2_aux0.1_full_lr1e-05_ep2_s0")]
        panels = [(t, n) for t, n in panels if n in self.runs]
        fig, axes = plt.subplots(1, len(panels), figsize=(COL1 * 1.6, 3.2), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (t, n) in zip(axes, panels):
            u = np.array(self.runs[n]["expert_usage"])
            im = ax.imshow(u, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
            ax.set_title(f"{t}\nen büyük pay ort. {tr(u.max(1).mean())}", loc="left", fontsize=7)
            ax.set_xticks(range(u.shape[1])); ax.set_xlabel("Uzman"); ax.grid(False)
        axes[0].set_ylabel("Katman")
        cb = fig.colorbar(im, ax=axes, fraction=0.04, pad=0.03)
        cb.set_label("1. tercih oranı"); cb.outline.set_visible(False)
        self.save_fig(fig, "fig4_uzman_kullanimi")

    def fig_uzmanlasma(self):
        r = self.runs.get("mix_moe_e4k2_aux0.1_r16_ep2_s0")
        if not r:
            return
        def js(p, q):
            p, q = np.asarray(p) + 1e-12, np.asarray(q) + 1e-12
            m = (p + q) / 2
            return 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))
        use = {s: np.array(v) for s, v in r["expert_usage_by_source"].items()}
        names = {"arc_easy": "ARC-Easy", "csqa": "CSQA", "obqa": "OBQA"}
        pairs = [("arc_easy", "csqa"), ("arc_easy", "obqa"), ("csqa", "obqa")]
        L = use["csqa"].shape[0]
        fig, ax = plt.subplots(figsize=(COL1, 2.9))
        for (a, b), c, mk in zip(pairs, [DENSE_C, MOE_C, THIRD_C], ["o", "s", "^"]):
            v = [js(use[a][l], use[b][l]) for l in range(L)]
            ax.plot(range(L), v, marker=mk, ms=3.5, lw=1.2, color=c, mec="white", mew=0.5,
                    label=f"{names[a]} – {names[b]} (ort. {tr(np.mean(v), 4)})")
        ax.set_xlabel("Katman"); ax.set_ylabel("JS ıraksaması (bit)")
        ax.set_ylim(bottom=0)
        ax.set_title("Uzman kullanımının veri setleri arası farkı (0 = aynı, 1 = tamamen farklı)", loc="left", fontsize=7)
        plt.tight_layout(rect=(0, 0.2, 1, 1))
        fig.legend(*ax.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1)
        self.save_fig(fig, "fig5_uzmanlasma")

    def fig_tahmin_dagilimi(self):
        a1 = json.load(open(f"{self.root}/adim1_sonuclar.json"))
        n = sum(a1["pred_dist"].values())
        zs = [a1["pred_dist"][L] / n * 100 for L in "ABCDE"]
        gold = [a1["gold_dist"][L] * 100 for L in "ABCDE"]
        d = self.runs.get("dense_r16_ep2_s0")
        after = [d["pred_dist"][L] * 100 for L in "ABCDE"] if d else None
        fig, ax = plt.subplots(figsize=(COL1, 2.1))
        x = np.arange(5)
        w = 0.26
        ax.bar(x - w, gold, w * 0.92, color="#b5b5b5", label="Gerçek cevaplar")
        ax.bar(x, zs, w * 0.92, color=DENSE_C, label="Zero-shot tahminler")
        if after:
            ax.bar(x + w, after, w * 0.92, color=MOE_C, label="Eğitim sonrası (dense LoRA)", hatch="////", edgecolor="white", lw=0)
        b_i = 1
        ax.text(b_i, zs[b_i] + 0.6, tr(zs[b_i], 1), ha="center", fontsize=6.5, color=INK)
        ax.set_xticks(x); ax.set_xticklabels(list("ABCDE")); ax.set_ylabel("Oran (%)")
        ax.set_ylim(0, max(zs) * 1.2); ax.grid(axis="x", visible=False); ax.legend(loc="upper right")
        ax.set_title("Şık harflerinin dağılımı (CommonsenseQA test)", loc="left", fontsize=7)
        plt.tight_layout()
        self.save_fig(fig, "fig6_tahmin_dagilimi")
