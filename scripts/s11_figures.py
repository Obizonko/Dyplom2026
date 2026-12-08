"""Рисунки для тексту диплома з результатів S8-S9 (без нових обчислень, лише читання CSV і прогнозів).

Запуск:  python -I scripts/s11_figures.py [--eval-dir results/v11/eval_s08] [--out results/11_final/figures]
Рисунки:
  forest_P1_ru.png, forest_P1_all.png   macro-F1 усіх моделей на P1 з двома 95% ДІ (товста лінія: бутстреп по повідомленнях, тонка: по каналах)
  h2_diffs.png                          різниця macro-F1 sage_full мінус sage_nosem за порогами 0,975, 0,985, 0,99 (російськомовний зріз і всі 412)
  alpha_hist.png                        розподіл α гейта на 412 золотих: за класом і за явністю наративу (якщо є results/v11/09_fusion)
Усі числа беруться з results/v11/eval_s08/*.csv і results/v11/09_fusion/predictions.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

NAMES = {"majority": "мажоритарний клас", "lang_rule": "правило «ru = наратив»", "channel_prior": "канальний пріор", "tfidf": "TF-IDF + LogReg",
         "bge_lr": "bge-m3 + LogReg", "xlmr": "XLM-R", "lgbm_emb": "LightGBM: ембединги", "lgbm_graph": "LightGBM: граф", "lgbm_graph_noprior": "LightGBM: граф без пріору",
         "lgbm_both": "LightGBM: ембединги + граф", "sage_full": "GraphSAGE", "sage_notext": "GraphSAGE без тексту", "sage_nosem": "GraphSAGE без семантичних ребер",
         "rgcn_full": "R-GCN", "rgcn_notext": "R-GCN без тексту", "hgt_full": "HGT", "hgt_notext": "HGT без тексту", "gate_full": "гейтований гібрид",
         "concat_full": "конкатенація", "stack_full": "stacking"}
SHOW = ["majority", "lang_rule", "channel_prior", "tfidf", "bge_lr", "xlmr", "lgbm_emb", "lgbm_graph", "lgbm_both", "sage_notext", "sage_full", "rgcn_full",
        "hgt_full", "gate_full", "concat_full", "stack_full"]
BLUE, GREY = "#1f6f8b", "#8a96a3"


def style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})
    return plt


def forest(metrics: pd.DataFrame, protocol: str, sl: str, out: Path, title: str):
    plt = style()
    t = metrics[(metrics["protocol"] == protocol) & (metrics["slice"] == sl) & (metrics["metric"] == "macro_f1") & metrics["model"].isin(SHOW)]
    if t.empty:
        return
    t = t.set_index("model").reindex([m for m in SHOW if m in set(t["model"])])
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(t) + 1.2))
    y = np.arange(len(t))[::-1]
    for yy, (m, r) in zip(y, t.iterrows()):
        col = GREY if m in ("majority", "lang_rule", "channel_prior") else BLUE
        ax.plot([r["msg_lo"], r["msg_hi"]], [yy + 0.09, yy + 0.09], color=col, lw=3.0, solid_capstyle="butt")
        ax.plot([r["ch_lo"], r["ch_hi"]], [yy - 0.11, yy - 0.11], color=col, lw=1.2, alpha=0.9)
        ax.plot([r["point"]], [yy], "o", color="black", ms=3.5, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES.get(m, m) for m in t.index])
    ax.set_xlabel("macro-F1 (точка; товста лінія: ДІ по повідомленнях, тонка: ДІ по каналах)")
    ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def h2_fig(h2: pd.DataFrame, out: Path):
    plt = style()
    t = h2[(h2["family"] == "sage")]
    if t.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, (sl, name) in zip(axes, (("ru", "російськомовні (199)"), ("all", "усі 412"))):
        d = t[t["slice"] == sl].reset_index(drop=True)
        x = np.arange(len(d))
        for xx, r in zip(x, d.itertuples()):
            ax.plot([xx - 0.08] * 2, [r.msg_lo, r.msg_hi], color=BLUE, lw=3, solid_capstyle="butt")
            ax.plot([xx + 0.08] * 2, [r.ch_lo, r.ch_hi], color=BLUE, lw=1.2)
            ax.plot([xx], [r.diff], "o", color="black", ms=4, zorder=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["поріг " + str(v) for v in d["threshold"]])
        ax.set_title(name, fontsize=9, loc="left")
    axes[0].set_ylabel("Δ macro-F1: з семантичними ребрами мінус без")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def alpha_fig(out: Path):
    from narr import text_eval as te
    from narr.splits import make_key

    d = ROOT / "results" / "v11" / "09_fusion" / "predictions"
    fs = sorted(d.glob("gate_full__P1__s*.parquet")) if d.exists() else []
    if not fs:
        return
    pr = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    pr["key"] = make_key(pr["channel_id"], pr["message_id"])
    a = pr.groupby("key")["alpha"].mean()
    s5 = ROOT / "results" / "05_protocol"
    g = te.make_gold_table(pd.read_csv(s5 / "gold_membership.csv"), pd.read_csv(s5 / "implicit_labeling.csv"), pd.read_csv(s5 / "implicit_auto_b.csv"))
    g["alpha"] = g["key"].map(a)
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    bins = np.linspace(0, 1, 26)
    for lab, col, nm in ((1, BLUE, "наративні"), (0, GREY, "ненаративні")):
        axes[0].hist(g.loc[g["y"] == lab, "alpha"].dropna(), bins=bins, alpha=0.7, color=col, label=nm)
    axes[0].set_xlabel("α (частка текстової гілки)")
    axes[0].set_ylabel("повідомлень")
    axes[0].legend(frameon=False)
    ru = g[(g["lang"] == "ru") & (g["y"] == 1)]
    for flag, col, nm in ((True, GREY, "явні"), (False, BLUE, "неявні")):
        axes[1].hist(ru.loc[ru["expl"] == flag, "alpha"].dropna(), bins=bins, alpha=0.7, color=col, label=nm)
    axes[1].set_xlabel("α, російськомовні наративні")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=str(ROOT / "results" / "v11" / "eval_s08"))
    ap.add_argument("--out", default=str(ROOT / "results" / "11_final" / "figures"))
    args = ap.parse_args(argv)
    ev, out = Path(args.eval_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(ev / "metrics.csv")
    forest(metrics, "P1", "ru", out / "forest_P1_ru.png", "P1, російськомовний зріз (199 повідомлень)")
    forest(metrics, "P1", "all", out / "forest_P1_all.png", "P1, усі 412 золотих")
    if (ev / "h2.csv").exists():
        h2_fig(pd.read_csv(ev / "h2.csv"), out / "h2_diffs.png")
    alpha_fig(out / "alpha_hist.png")
    print("Рисунки:", sorted(p.name for p in out.glob("*.png")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
