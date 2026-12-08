"""S11: зведені таблиці всіх моделей (P1-P3, два ДІ), Холм для H1-H3, вибірка помилок найкращої моделі для ручної категоризації.

Запуск:  python -I scripts/s11_final.py [--n-errors 30]
Читає results/v11/eval_s08 (метрики, H1, H2, відбір за валідацією), results/10_cascades/h3.json і прогнози results/v11/*/predictions.
Пише results/11_final/*: summary_P{1,2,3}_{all,ru}.csv, holm_final.csv, errors_fp.csv, errors_fn.csv (колонка category заповнюється вручну в error_categories.csv),
tables.md. «Найкраща модель» для розбору помилок обирається за зваженим валідаційним macro-F1 серед текстових і гібридних кандидатів (не за золотими).
Помилки: n найбільш упевнених (за |p − 0,5|) хибнопозитивних і хибнонегативних на P1 (усі 412), прогноз усереднено по seed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import v11_eval as ve  # noqa: E402
from narr import text_eval as te, textmodels as tm  # noqa: E402
from narr.io import write_run_json  # noqa: E402


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


def holm(p: dict, alpha: float = 0.05) -> pd.DataFrame:
    items = sorted(p.items(), key=lambda kv: kv[1])
    rows, stop = [], False
    for i, (k, v) in enumerate(items):
        thr = alpha / (len(items) - i)
        rej = bool(v <= thr) and not stop
        stop = stop or not rej
        rows.append({"hypothesis": k, "p": v, "holm_threshold": thr, "rejected": rej})
    return pd.DataFrame(rows).sort_values("hypothesis")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-errors", type=int, default=30)
    ap.add_argument("--eval-dir", default=str(ROOT / "results" / "v11" / "eval_s08"))
    ap.add_argument("--out", default=str(ROOT / "results" / "11_final"))
    args = ap.parse_args(argv)
    out, ev = Path(args.out), Path(args.eval_dir)
    out.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(ev / "metrics.csv")
    lines = []
    for pr in ("P1", "P2", "P3"):
        for sl in ("all", "ru"):
            t = metrics[(metrics["protocol"] == pr) & (metrics["slice"] == sl)]
            if t.empty:
                continue
            w = t.pivot(index="model", columns="metric", values="point")
            lo = t[t["metric"] == "macro_f1"].set_index("model")
            tab = pd.DataFrame({"macro_f1": w["macro_f1"], "msg_lo": lo["msg_lo"], "msg_hi": lo["msg_hi"], "ch_lo": lo["ch_lo"], "ch_hi": lo["ch_hi"],
                                "mcc": w["mcc"], "roc_auc": w["roc_auc"], "pr_auc": w["pr_auc"], "specificity": w["specificity"], "n": lo["n"], "n_seeds": lo["n_seeds"]})
            tab = tab.sort_values("macro_f1", ascending=False)
            tab.to_csv(out / f"summary_{pr}_{sl}.csv")
            lines += [f"### {pr}, {'усі' if sl == 'all' else 'російськомовні'} (n = {int(tab['n'].iloc[0])})", "",
                      "| Модель | macro-F1 | ДІ повідомл. | ДІ канали | MCC | ROC-AUC | PR-AUC | Специфічність | seed |", "|---|---|---|---|---|---|---|---|---|"]
            for m, r in tab.iterrows():
                lines.append(f"| {m} | {fmt(r['macro_f1'])} | [{fmt(r['msg_lo'])}; {fmt(r['msg_hi'])}] | [{fmt(r['ch_lo'])}; {fmt(r['ch_hi'])}] | {fmt(r['mcc'])} | "
                             f"{fmt(r['roc_auc'])} | {fmt(r['pr_auc'])} | {fmt(r['specificity'])} | {int(r['n_seeds'])} |")
            lines.append("")

    # ---- Холм для H1, H2, H3
    h1 = pd.read_csv(ev / "h1.csv")
    h2 = pd.read_csv(ev / "h2.csv")
    p = {"H1": float(h1[(h1["set"] == "основне (за валідацією)") & (h1["definition"] == "a")]["imp_p"].iloc[0]),
         "H2": float(h2[(h2["family"] == "sage") & (h2["slice"] == "ru") & (h2["main"])]["p_max"].iloc[0])}
    h3_path = ROOT / "results" / "10_cascades" / "h3.json"
    if h3_path.exists():
        h3 = json.loads(h3_path.read_text(encoding="utf-8"))
        p["H3"] = float(h3["p_for_holm"]) if h3.get("p_for_holm") is not None else 1.0
    hol = holm(p)
    h1v = h1[(h1["set"] == "основне (за валідацією)") & (h1["definition"] == "a")]["verdict_before_holm"].iloc[0]
    h2v = h2[(h2["family"] == "sage") & (h2["slice"] == "ru") & (h2["main"])]["verdict_before_holm"].iloc[0]
    h3v = h3["verdict"] if h3_path.exists() else "не перевірено"
    hol["verdict_before_holm"] = hol["hypothesis"].map({"H1": h1v, "H2": h2v, "H3": h3v})
    hol["confirmed"] = hol["rejected"] & hol["verdict_before_holm"].str.startswith("критерій виконано")
    hol["note"] = hol["hypothesis"].map({"H1": "", "H2": "", "H3": "формально; сигнал значною мірою від мережевих і форвардних ознак (reports/10_cascades.md, розділ 3, преєстрація 11.5)"})
    hol.to_csv(out / "holm_final.csv", index=False)
    lines += ["### Поправка Холма (α = 0,05)", "", hol.round(4).to_string(index=False), ""]

    # ---- помилки найкращої моделі
    sel = pd.read_csv(ev / "valid_selection.csv")
    cand = sel[sel["group"].isin(["text", "hybrid"])].sort_values("valid_macro_f1", ascending=False)
    best = cand["model"].iloc[0]
    s5 = ROOT / "results" / "05_protocol"
    g = te.make_gold_table(pd.read_csv(s5 / "gold_membership.csv"), pd.read_csv(s5 / "implicit_labeling.csv"), pd.read_csv(s5 / "implicit_auto_b.csv"))
    dirs = [ROOT / "results" / "v11" / d for d in ("06_text", "07_lgbm", "08_gnn", "09_fusion") if (ROOT / "results" / "v11" / d / "predictions").exists()]
    pred, _ = ve.load_preds(dirs)
    pm = pred[(pred["protocol"] == "P1") & (pred["model"] == best)].groupby("key", as_index=False)["p"].mean()
    d = g.merge(pm, on="key")
    texts = tm.load_texts(ROOT / "data" / "raw", d["key"].to_numpy())
    d["text"] = d["key"].map(texts)
    lab = pd.read_csv(s5 / "implicit_labeling.csv")
    lab["key"] = tm.make_key(lab["channel_id"], lab["message_id"])
    d = d.merge(lab[["key", "meta_label", "narrative_label", "channel_username"]], on="key", how="left")
    d["conf"] = (d["p"] - 0.5).abs()
    fp = d[(d["y"] == 0) & (d["p"] >= 0.5)].sort_values("conf", ascending=False)
    fn = d[(d["y"] == 1) & (d["p"] < 0.5)].sort_values("conf", ascending=False)
    cols = ["key", "channel_id", "lang", "p", "y", "expl", "meta_label", "narrative_label", "text"]
    fp.head(args.n_errors)[cols].to_csv(out / "errors_fp.csv", index=False)
    fn.head(args.n_errors)[cols].to_csv(out / "errors_fn.csv", index=False)
    pr_ = ve.metrics(d["y"].to_numpy(), d["p"].to_numpy())
    lines += [f"### Найкраща модель за валідацією: {best}", "", f"macro-F1 на 412: {fmt(pr_['macro_f1'])}, хибнопозитивних {len(fp)}, хибнонегативних {len(fn)}; "
              f"у вибірку взято по {args.n_errors} найбільш упевнених помилок (файли errors_fp.csv, errors_fn.csv).", ""]
    cat = out / "error_categories.csv"
    if cat.exists():
        c = pd.read_csv(cat)
        lines += ["### Категорії помилок (ручна розмітка)", "", c.groupby(["type", "category"]).size().rename("n").reset_index().to_string(index=False), ""]
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    write_run_json(out, "scripts/s11_final.py", {"best_model": best, "n_errors": args.n_errors, "n_fp_total": int(len(fp)), "n_fn_total": int(len(fn))})
    print("Найкраща модель:", best, "| FP", len(fp), "FN", len(fn))
    return 0


if __name__ == "__main__":
    sys.exit(main())
