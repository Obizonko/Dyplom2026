"""S9: аналіз гейта α на 412 золотих (без нових обчислень, лише прогнози з results/v11/09_fusion).

Запуск:  python -I scripts/s09_analysis.py [--fusion-dir results/v11/09_fusion] [--out results/09_fusion]
α це частка текстової гілки в гейті (z = α t + (1 − α) g): близько 1 модель спирається на текст, близько 0 на граф.
Пише results/09_fusion/: alpha_gold.csv (α на кожне золоте повідомлення, усереднено по seed, і ймовірності), alpha_summary.json (std, перевірка колапсу > 0,05),
alpha_by_group.csv (клас, мова, явний/неявний, мета-наратив), lowest_alpha.csv (10 повідомлень з найменшим α з текстами), alpha_seeds.csv (std α по seed).
Перевірка колапсу за преєстрацією 11.3 п. 6: std α по 412 золотих (усереднено по seed) більше 0,05.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from narr import text_eval as te, textmodels as tm  # noqa: E402
from narr.splits import make_key  # noqa: E402


def load_alpha(fusion_dir: Path, model: str) -> pd.DataFrame:
    fs = sorted((fusion_dir / "predictions").glob(f"{model}__P1__s*.parquet"))
    if not fs:
        raise SystemExit(f"немає прогнозів {model} у {fusion_dir / 'predictions'}")
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d["key"] = make_key(d["channel_id"], d["message_id"])
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fusion-dir", default=str(ROOT / "results" / "v11" / "09_fusion"))
    ap.add_argument("--out", default=str(ROOT / "results" / "09_fusion"))
    ap.add_argument("--model", default="gate_full")
    ap.add_argument("--n-lowest", type=int, default=10)
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s5 = ROOT / "results" / "05_protocol"
    g = te.make_gold_table(pd.read_csv(s5 / "gold_membership.csv"), pd.read_csv(s5 / "implicit_labeling.csv"), pd.read_csv(s5 / "implicit_auto_b.csv"))
    lab = pd.read_csv(s5 / "implicit_labeling.csv")
    lab["key"] = make_key(lab["channel_id"], lab["message_id"])

    d = load_alpha(Path(args.fusion_dir), args.model)
    if "alpha" not in d.columns:
        raise SystemExit("у прогнозах немає колонки alpha")
    per_seed = d.groupby("seed")["alpha"].agg(mean="mean", std="std").reset_index()
    per_seed.to_csv(out / "alpha_seeds.csv", index=False)
    a = d.groupby("key").agg(alpha=("alpha", "mean"), p=("p", "mean"), n_seeds=("seed", "nunique")).reset_index()
    t = g.merge(a, on="key", how="left").merge(lab[["key", "meta_label", "narrative_label", "channel_username"]], on="key", how="left")
    t.drop(columns=[c for c in ("channel_username_x",) if c in t.columns]).to_csv(out / "alpha_gold.csv", index=False)
    summ = {"model": args.model, "n": int(t["alpha"].notna().sum()), "alpha_mean": float(t["alpha"].mean()), "alpha_std": float(t["alpha"].std()),
            "alpha_min": float(t["alpha"].min()), "alpha_max": float(t["alpha"].max()), "alpha_q05": float(t["alpha"].quantile(0.05)), "alpha_q95": float(t["alpha"].quantile(0.95)),
            "std_by_seed_mean_of_stds": float(per_seed["std"].mean()), "n_seeds": int(per_seed.shape[0]), "collapse_threshold": 0.05,
            "gate_collapsed": bool(t["alpha"].std() <= 0.05)}
    (out / "alpha_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = []

    def add(name, m):
        x = t.loc[m, "alpha"].dropna()
        if len(x):
            rows.append({"group": name, "n": int(len(x)), "alpha_mean": float(x.mean()), "alpha_median": float(x.median()), "alpha_std": float(x.std()) if len(x) > 1 else float("nan")})

    add("усі", t["alpha"].notna())
    for lab_, nm in ((1, "наративні"), (0, "ненаративні")):
        add(nm, t["y"] == lab_)
    for lg in ("ru", "uk"):
        add(f"мова {lg}", t["lang"] == lg)
        add(f"мова {lg}, наративні", (t["lang"] == lg) & (t["y"] == 1))
    ru = (t["lang"] == "ru") & (t["y"] == 1)
    add("ru, наративні, явні", ru & (t["expl"] == "explicit"))
    add("ru, наративні, неявні", ru & (t["expl"] == "implicit"))
    add("ru, наративні, неясні", ru & (t["expl"] == "unclear"))
    for ml, part in t[t["y"] == 1].groupby("meta_label", dropna=True):
        add(f"мета-наратив: {ml}", t["key"].isin(part["key"]))
    pd.DataFrame(rows).to_csv(out / "alpha_by_group.csv", index=False)

    low = t.dropna(subset=["alpha"]).sort_values("alpha").head(args.n_lowest).copy()
    texts = tm.load_texts(args.raw_dir, low["key"].to_numpy()) if len(low) else {}
    low["text"] = low["key"].map(texts)
    low[["key", "alpha", "p", "y", "lang", "expl", "meta_label", "narrative_label", "channel_username", "text"]].to_csv(out / "lowest_alpha.csv", index=False)
    print(json.dumps(summ, ensure_ascii=False))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
