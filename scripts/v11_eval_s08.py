"""Оцінка S8 (GNN) і XLM-R на золотих за преєстрацією 1.1 (розділ 11.1) і 1.2 (11.2), H1 і H2 повторно, поправка Холма.

Запуск:  python -I scripts/v11_eval_s08.py [--n-boot 1000] [--out results/v11/eval_s08]
Читає results/v11/06_text (tfidf, bge_lr, xlmr і їхні перестановки), 07_lgbm, 08_gnn і, якщо є, 09_fusion.
Пише results/v11/eval_s08/*.csv, checks.json, run.json і tables.md (таблиці для звіту reports/v11_s08_xlmr.md).

Правила (ті самі, що в scripts/v11_eval.py): поріг 0,5; основна метрика macro-F1; дві 95% ДІ (бутстреп по повідомленнях і по каналах, 1000, seed 42);
прогнози з кількох seed усереднюються до метрики; «найкраща текстова» і «найкраща гібридна» обираються за зваженим валідаційним macro-F1
(валідація однакова в усіх моделей), не за золотими; критерій H1-H3 виконано, лише коли нижня межа ДІ > 0 за обома бутстрепами.
H2 (11.1 п. 5 і розділ 5 преєстрації): основний поріг семантичних ребер 0,985, знак різниці додатний за 0,975, 0,985 і 0,99.
Поправка Холма на H1, H2, H3 (α = 0,05): p-значення беруться з бутстрепу (двостороннє, за гіршим з двох бутстрепів), H3 ще не перевірена і входить як p = 1.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import v11_eval as ve  # noqa: E402
from narr import text_eval as te, textmodels as tm  # noqa: E402
from narr.evaluate import binary_metrics  # noqa: E402
from narr.io import write_run_json  # noqa: E402
from narr.splits import make_key  # noqa: E402

TEXT = ("tfidf", "bge_lr", "lgbm_emb", "xlmr")
HYBRID = ("lgbm_both", "sage_full", "rgcn_full", "hgt_full", "gate_full", "concat_full", "stack_full")  # гібриди з текстом і графом
GNN_MODELS = ("sage_full", "sage_nosem", "sage_sem975", "sage_sem990", "sage_nofwd", "sage_nocopub", "sage_notext",
              "rgcn_full", "rgcn_notext", "hgt_full", "hgt_notext")
FUSION_MODELS = ("gate_full", "gate_nosem", "gate_nofwd", "gate_nocopub", "gate_notext", "gate_concat", "concat_full", "stack_full")
COMP = ("majority", "lang_rule", "channel_prior")
GRAPH_ONLY = ("lgbm_graph", "lgbm_graph_noprior", "sage_notext", "rgcn_notext", "hgt_notext")  # без тексту повідомлення
SHUF = ("tfidf_shuf", "bge_lr_shuf", "lgbm_graph_shuf", "lgbm_both_shuf", "sage_full_shuf", "xlmr_shuf", "gate_full_shuf")
PROTOCOLS = ("P1", "P2", "P3")
THRESHOLDS = (("0,975", "sage_sem975"), ("0,985", "sage_full"), ("0,99", "sage_sem990"))


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}".replace(".", ",")


def fast_metric(metric: str):
    """macro-F1 або MCC за матрицею помилок (ті самі формули, що в v11_eval.metrics, без ROC-AUC і PR-AUC): у десятки разів швидше для бутстрепу."""
    def f(y, p):
        npos = y.sum()
        if npos == 0 or npos == len(y):
            return None
        pred = p >= 0.5
        pos = y == 1
        tp = float((pred & pos).sum()); fp = float((pred & ~pos).sum()); fn = float((~pred & pos).sum()); tn = float((~pred & ~pos).sum())
        if metric == "macro_f1":
            f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            f1n = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
            return (f1p + f1n) / 2
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return float((tp * tn - fp * fn) / den) if den > 0 else 0.0
    return f


def boot_vals(bt: "ve.Boot", fn, *arrays) -> dict:
    out = {}
    for kind, ids in bt.idx.items():
        vals = [fn(*[a[ix] for a in arrays]) for ix in ids]
        out[kind] = np.array([v for v in vals if v is not None and np.isfinite(v)])
    return out


def summarize(vals: dict) -> dict:
    """ДІ 2,5-97,5% і двостороннє бутстреп-p (з поправкою +1) для кожного з двох бутстрепів."""
    r = {}
    for kind, v in vals.items():
        lo, hi = np.quantile(v, 0.025), np.quantile(v, 0.975)
        p = min(1.0, 2 * (min((v <= 0).sum(), (v >= 0).sum()) + 1) / (len(v) + 1))
        r.update({f"{kind}_lo": float(lo), f"{kind}_hi": float(hi), f"{kind}_p": float(p)})
    r["p_max"] = max(r["message_p"], r["channel_p"])
    return r


def holm(pvals: dict, alpha: float = 0.05) -> dict:
    """Поправка Холма: {назва: (p, поріг, відхилено)}; назви з p = None вважаються p = 1."""
    items = sorted(((k, 1.0 if v is None else v) for k, v in pvals.items()), key=lambda kv: kv[1])
    m, out, stop = len(items), {}, False
    for i, (k, p) in enumerate(items):
        thr = alpha / (m - i)
        rej = (p <= thr) and not stop
        stop = stop or not rej
        out[k] = {"p": p, "threshold": thr, "rejected": bool(rej), "pending": pvals[k] is None}
    return out


def mcnemar(y, pa, pb, thr: float = 0.5) -> dict:
    ca, cb = (pa >= thr) == (y == 1), (pb >= thr) == (y == 1)
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())  # лише A правильна, лише B правильна
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"only_A_correct": b, "only_B_correct": c, "mcnemar_p": float(p)}


def edge_coverage(g: pd.DataFrame) -> pd.DataFrame:
    """Скільки золотих повідомлень мають хоча б одне ребро кожного типу (у повному графі S8)."""
    import pyarrow.parquet as pq

    keys = pd.read_parquet(ROOT / "data" / "interim" / "embeddings" / "bge_m3_index.parquet", columns=["key"])["key"].to_numpy()
    row = pd.Series(np.arange(len(keys)), index=keys)
    sem = pd.read_parquet(ROOT / "data" / "interim" / "features" / "sem_pairs_0975.parquet")
    cp = pd.read_parquet(ROOT / "data" / "interim" / "features" / "copub_pairs.parquet")
    fe = pq.read_table(ROOT / "data" / "raw" / "extracted" / "parquet_set" / "forward_edges.parquet",
                       columns=["logical_src_channel_id", "logical_src_message_id", "logical_dst_channel_id", "logical_dst_message_id"]).to_pandas()
    ks, kd = tm.make_key(fe["logical_src_channel_id"], fe["logical_src_message_id"]), tm.make_key(fe["logical_dst_channel_id"], fe["logical_dst_message_id"])
    ok = pd.Series(ks).isin(row.index).to_numpy() & pd.Series(kd).isin(row.index).to_numpy()
    fi, fj = row.loc[ks[ok]].to_numpy(), row.loc[kd[ok]].to_numpy()
    sets = {"семантика 0,975": np.union1d(*[sem[sem["cos"] >= 0.975 - 1e-9][c].to_numpy() for c in ("i", "j")]),
            "семантика 0,985": np.union1d(*[sem[sem["cos"] >= 0.985 - 1e-9][c].to_numpy() for c in ("i", "j")]),
            "семантика 0,99": np.union1d(*[sem[sem["cos"] >= 0.99 - 1e-9][c].to_numpy() for c in ("i", "j")]),
            "форварди": np.union1d(fi[fi != fj], fj[fi != fj]),
            "co_publication": np.union1d(cp["i"].to_numpy(), cp["j"].to_numpy())}
    gi = row.loc[g["key"]].to_numpy()
    rows = []
    for name, nodes in sets.items():
        has = np.isin(gi, nodes)
        for sl in ("all", "ru"):
            m = te.slice_mask(g, sl)
            for lab, mm in (("усі", m), ("наративні", m & (g["y"].to_numpy() == 1)), ("ненаративні", m & (g["y"].to_numpy() == 0))):
                rows.append({"edge_type": name, "slice": sl, "group": lab, "n": int(mm.sum()), "with_edge": int((has & mm).sum()),
                             "share": float((has & mm).sum() / mm.sum()) if mm.sum() else float("nan")})
    # будь-яке ребро між повідомленнями (без публікації каналом, яку мають усі)
    union = np.unique(np.concatenate([sets["семантика 0,985"], sets["форварди"], sets["co_publication"]]))
    has = np.isin(gi, union)
    for sl in ("all", "ru"):
        m = te.slice_mask(g, sl)
        for lab, mm in (("усі", m), ("наративні", m & (g["y"].to_numpy() == 1)), ("ненаративні", m & (g["y"].to_numpy() == 0))):
            rows.append({"edge_type": "будь-яке (сем. 0,985, форвард, co_pub)", "slice": sl, "group": lab, "n": int(mm.sum()),
                         "with_edge": int((has & mm).sum()), "share": float((has & mm).sum() / mm.sum()) if mm.sum() else float("nan")})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "results" / "v11" / "eval_s08"))
    ap.add_argument("--dirs", default="06_text,07_lgbm,08_gnn,09_fusion")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s5 = ROOT / "results" / "05_protocol"
    g = te.make_gold_table(pd.read_csv(s5 / "gold_membership.csv"), pd.read_csv(s5 / "implicit_labeling.csv"), pd.read_csv(s5 / "implicit_auto_b.csv"))
    gi = g.set_index("key")
    dirs = [ROOT / "results" / "v11" / d for d in args.dirs.split(",") if (ROOT / "results" / "v11" / d / "predictions").exists()]
    pred, units = ve.load_preds(dirs)
    ctrl = pred[pred["model"].isin(SHUF)]
    main_pred = pred[~pred["model"].isin(SHUF) & ~pred["model"].str.endswith("_rewired")]
    pm = main_pred.groupby(["protocol", "model", "key"], as_index=False).agg(p=("p", "mean"), n_seeds=("seed", "nunique"))
    splits = tm.load_splits(ROOT / "splits", PROTOCOLS)
    pm = pd.concat([pm, te.comparator_frame(g, splits)], ignore_index=True)
    present = set(pm["model"])
    print("Моделі:", sorted(present), flush=True)

    boots = {}
    for pr in PROTOCOLS:
        for sl in ("all", "ru"):
            keys = g.loc[(g["in_p2_test"].astype(bool) if pr == "P2" else np.ones(len(g), bool)) & (te.slice_mask(g, sl)), "key"].to_numpy()
            boots[(pr, sl)] = (keys, ve.Boot(gi.loc[keys, "channel_id"].to_numpy(), args.n_boot, args.seed))

    def P(pr, m, keys):
        d = pm[(pm["protocol"] == pr) & (pm["model"] == m)].set_index("key")
        return None if d.empty or not set(keys) <= set(d.index) else d.loc[keys, "p"].to_numpy()

    # ---------------- метрики моделей
    order = [m for m in (*COMP, *TEXT, "lgbm_graph", "lgbm_graph_noprior", "lgbm_both", *GNN_MODELS, *FUSION_MODELS) if m in present]
    rows = []
    for (pr, sl), (keys, bt) in boots.items():
        y = gi.loc[keys, "y"].to_numpy()
        for m in order:
            p = P(pr, m, keys)
            if p is None:
                continue
            pt = ve.metrics(y, p)
            cis = bt.ci_all(y, p)
            for met in ve.METRICS:
                ci = cis[met]
                rows.append({"protocol": pr, "slice": sl, "model": m, "metric": met, "point": pt[met], "msg_lo": ci["message"][0], "msg_hi": ci["message"][1],
                             "ch_lo": ci["channel"][0], "ch_hi": ci["channel"][1], "n": int(len(y)), "n_pos": int(y.sum()),
                             "n_seeds": int(pm[(pm["protocol"] == pr) & (pm["model"] == m)]["n_seeds"].max())})
        print(f"метрики {pr} {sl}: {time.time() - t0:.0f} с", flush=True)
    main_t = pd.DataFrame(rows)
    main_t.to_csv(out / "metrics.csv", index=False)

    # ---------------- вибір найкращої текстової і гібридної за зваженим валідаційним macro-F1 (P1, середнє по seed)
    vt = pd.DataFrame([{"protocol": u["protocol"], "model": u["model"], "seed": u["seed"], "valid_macro_f1": u["valid_macro_f1"]} for u in units
                       if not u["model"].endswith(("_shuf", "_rewired"))])
    sel = vt[vt["protocol"] == "P1"].groupby("model", as_index=False).agg(valid_macro_f1=("valid_macro_f1", "mean"), n_units=("seed", "size"))
    cand_t = sel[sel["model"].isin(TEXT)].sort_values("valid_macro_f1", ascending=False)
    cand_h = sel[sel["model"].isin(HYBRID)].sort_values("valid_macro_f1", ascending=False)
    best_text, best_hyb = cand_t["model"].iloc[0], cand_h["model"].iloc[0]
    sel["role"] = np.where(sel["model"] == best_text, "best_text", np.where(sel["model"] == best_hyb, "best_hybrid", ""))
    sel["group"] = np.where(sel["model"].isin(TEXT), "text", np.where(sel["model"].isin(HYBRID), "hybrid", "other"))
    sel.sort_values(["group", "valid_macro_f1"], ascending=[True, False]).to_csv(out / "valid_selection.csv", index=False)
    print("Найкраща текстова:", best_text, "| найкраща гібридна:", best_hyb, flush=True)

    # ---------------- парні різниці
    def pair_stats(pr, sl, a, b, metric="macro_f1"):
        keys, bt = boots[(pr, sl)]
        y = gi.loc[keys, "y"].to_numpy()
        pa, pb = P(pr, a, keys), P(pr, b, keys)
        if pa is None or pb is None:
            return None
        f = fast_metric(metric)

        def diff(yy, xa, xb):
            fa = f(yy, xa)
            return None if fa is None else fa - f(yy, xb)

        s = summarize(boot_vals(bt, diff, y, pa, pb))
        s.update({"protocol": pr, "slice": sl, "A": a, "B": b, "metric": metric, "diff": diff(y, pa, pb), "n": int(len(y))})
        s.update(mcnemar(y, pa, pb))
        return s

    pairs = [(best_hyb, best_text), ("sage_full", "sage_nosem"), ("sage_sem975", "sage_nosem"), ("sage_sem990", "sage_nosem"),
             ("sage_full", "sage_nofwd"), ("sage_full", "sage_nocopub"), ("sage_full", "sage_notext"), ("rgcn_full", "rgcn_notext"), ("hgt_full", "hgt_notext"),
             ("sage_full", "rgcn_full"), ("sage_full", "hgt_full"), ("sage_full", "lgbm_both"), ("sage_full", "lgbm_emb"), ("sage_notext", "lgbm_graph"),
             ("xlmr", "tfidf"), ("xlmr", "bge_lr"), ("xlmr", "lgbm_emb"), ("xlmr", "lang_rule"), ("sage_full", "tfidf"), ("sage_full", "xlmr"),
             ("sage_full", "lang_rule"), ("gate_full", "sage_full"), ("gate_full", "lgbm_both"), ("gate_full", "concat_full"), ("gate_full", "stack_full"),
             ("gate_full", "gate_nosem"), ("gate_full", "gate_nofwd"), ("gate_full", "gate_nocopub"), ("gate_full", "gate_notext"), ("gate_full", "gate_concat"),
             ("gate_full", best_text)]
    prow = []
    for pr in PROTOCOLS:
        for sl in ("all", "ru"):
            for a, b in dict.fromkeys(pairs):
                for met in ("macro_f1", "mcc"):
                    s = pair_stats(pr, sl, a, b, met)
                    if s:
                        prow.append(s)
    paired = pd.DataFrame(prow)
    paired.to_csv(out / "paired.csv", index=False)
    print(f"парні різниці: {len(paired)} рядків, {time.time() - t0:.0f} с", flush=True)

    # ---------------- H1 за преєстрацією (P1, російськомовний зріз, неявні/явні) для кількох гібридів-кандидатів
    keys, bt = boots[("P1", "ru")]
    gg = gi.loc[keys].reset_index()
    sm = te.subset_masks(gg)
    y = gg["y"].to_numpy()
    h1 = []

    fast_f1 = fast_metric("macro_f1")

    def h1_rows(hyb, txt, tag):
        pa, pb = P("P1", hyb, keys), P("P1", txt, keys)
        if pa is None or pb is None:
            return
        for defn in ("a", "narrow", "wide", "b"):
            mi, me = sm[f"implicit_{defn}"], sm[f"explicit_{defn}"]
            n_imp = int((mi & (y == 1)).sum())

            def d_sub(yy, xa, xb, mm):
                if yy[mm].sum() == 0 or yy[mm].sum() == mm.sum():
                    return None
                return fast_f1(yy[mm], xa[mm]) - fast_f1(yy[mm], xb[mm])

            si = summarize(boot_vals(bt, lambda yy, xa, xb, mm: d_sub(yy, xa, xb, mm), y, pa, pb, mi))
            se = summarize(boot_vals(bt, lambda yy, xa, xb, mm: d_sub(yy, xa, xb, mm), y, pa, pb, me))
            dod = lambda yy, xa, xb, m1, m2: (None if d_sub(yy, xa, xb, m1) is None or d_sub(yy, xa, xb, m2) is None else d_sub(yy, xa, xb, m1) - d_sub(yy, xa, xb, m2))
            sd = summarize(boot_vals(bt, dod, y, pa, pb, mi, me))
            enough = n_imp >= 30
            met = enough and si["message_lo"] > 0 and si["channel_lo"] > 0
            h1.append({"set": tag, "A": hyb, "B": txt, "definition": defn, "n_implicit_pos": n_imp, "n_explicit_pos": int((me & (y == 1)).sum()),
                       "diff_implicit": d_sub(y, pa, pb, mi), "imp_msg_lo": si["message_lo"], "imp_msg_hi": si["message_hi"], "imp_ch_lo": si["channel_lo"],
                       "imp_ch_hi": si["channel_hi"], "imp_p": si["p_max"],
                       "diff_explicit": d_sub(y, pa, pb, me), "exp_msg_lo": se["message_lo"], "exp_msg_hi": se["message_hi"], "exp_ch_lo": se["channel_lo"], "exp_ch_hi": se["channel_hi"],
                       "diff_of_diffs": dod(y, pa, pb, mi, me), "dod_msg_lo": sd["message_lo"], "dod_msg_hi": sd["message_hi"], "dod_ch_lo": sd["channel_lo"], "dod_ch_hi": sd["channel_hi"],
                       "verdict_before_holm": "недостатньо даних" if not enough else ("критерій виконано (до Холма)" if met else "критерій не виконано")})

    h1_rows(best_hyb, best_text, "основне (за валідацією)")
    for hyb in [m for m in HYBRID if m in present and m != best_hyb]:  # розвідувально: кожна гібридна проти тієї ж найкращої текстової
        h1_rows(hyb, best_text, "розвідувально")
    for txt in [m for m in TEXT if m in present and m != best_text]:  # розвідувально: найкраща гібридна проти кожної текстової
        h1_rows(best_hyb, txt, "розвідувально")
    h1 = pd.DataFrame(h1, columns=None if h1 else ["set", "A", "B", "definition", "imp_p", "verdict_before_holm"])
    h1.to_csv(out / "h1.csv", index=False)

    # ---------------- H2 за преєстрацією: sage_full мінус sage_nosem (P1, ru), пороги 0,975 / 0,985 / 0,99
    h2 = []
    for fam, nosem, variants in (("sage", "sage_nosem", THRESHOLDS),
                                 ("gate", "gate_nosem", (("0,985", "gate_full"),))):
        if nosem not in present:
            continue
        for sl in ("ru", "all"):
            sts = {}
            for th, var in variants:
                s = pair_stats("P1", sl, var, nosem)
                if s:
                    s["threshold"] = th
                    sts[th] = s
            if not sts:
                continue
            main_s = sts["0,985"]
            same_sign = all(s["diff"] > 0 for s in sts.values()) if len(sts) == 3 else None
            met = main_s["message_lo"] > 0 and main_s["channel_lo"] > 0 and (same_sign is not False)
            for th, s in sts.items():
                h2.append({"family": fam, "slice": sl, "threshold": th, "A": s["A"], "B": s["B"], "diff": s["diff"], "msg_lo": s["message_lo"], "msg_hi": s["message_hi"],
                           "ch_lo": s["channel_lo"], "ch_hi": s["channel_hi"], "p_max": s["p_max"], "sign_positive": bool(s["diff"] > 0),
                           "mcnemar_p": s["mcnemar_p"], "main": th == "0,985",
                           "verdict_before_holm": ("критерій виконано (до Холма)" if met else "критерій не виконано") if th == "0,985" and sl == "ru" else ""})
    h2 = pd.DataFrame(h2, columns=None if h2 else ["family", "slice", "threshold", "main", "p_max", "verdict_before_holm"])
    h2.to_csv(out / "h2.csv", index=False)

    # ---------------- Холм для H1, H2 (H3 ще не перевірена)
    h1m = h1[(h1["set"] == "основне (за валідацією)") & (h1["definition"] == "a")]
    h2m = h2[(h2["family"] == "sage") & (h2["slice"] == "ru") & (h2["main"])]
    hol = holm({"H1": float(h1m["imp_p"].iloc[0]) if len(h1m) else None, "H2": float(h2m["p_max"].iloc[0]) if len(h2m) else None, "H3": None})
    pd.DataFrame([{"hypothesis": k, **v} for k, v in hol.items()]).to_csv(out / "holm.csv", index=False)
    if len(h1m):
        r = h1m.iloc[0]
        hol["H1"]["criterion_met"] = bool(r["verdict_before_holm"].startswith("критерій виконано") and hol["H1"]["rejected"])
    if len(h2m):
        r = h2m.iloc[0]
        hol["H2"]["criterion_met"] = bool(r["verdict_before_holm"].startswith("критерій виконано") and hol["H2"]["rejected"])
    (out / "holm.json").write_text(json.dumps(hol, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------------- покриття золотих типами ребер
    cov = edge_coverage(g)
    cov.to_csv(out / "edge_coverage.csv", index=False)

    # ---------------- перестановочні контролі: перевірка за 11.1 п. 6 (≥ 20 перестановок: квантилі 2,5-97,5%); для коротких серій (11.2 п. 4) слабша
    crow = []
    yk = gi.loc[g["key"], "y"].to_numpy()
    for m, d in ctrl[ctrl["protocol"] == "P1"].groupby("model"):
        for sd, part in d.groupby("seed"):
            q = part.set_index("key").loc[g["key"], "p"].to_numpy()
            crow.append({"model": m, "perm": int(sd), "mcc": binary_metrics(yk, q)["mcc"], "macro_f1": binary_metrics(yk, q)["macro_f1"]})
    cdf = pd.DataFrame(crow)
    cdf.to_csv(out / "permutations.csv", index=False)
    csum = cdf.groupby("model")["mcc"].agg(n="size", mean="mean", q025=lambda s: s.quantile(0.025), q975=lambda s: s.quantile(0.975),
                                           min="min", max="max", mean_abs=lambda s: s.abs().mean()).reset_index() if len(cdf) else pd.DataFrame()
    if len(csum):
        full = csum["n"] >= 20
        csum["criterion"] = np.where(full, "квантилі 2,5-97,5%", "мінімум-максимум (слабша, 11.2 п. 4)")
        csum["passed"] = np.where(full, (csum["q025"] <= 0) & (0 <= csum["q975"]), (csum["min"] <= 0) & (0 <= csum["max"])) & (csum["mean_abs"] < 0.1)
        csum.to_csv(out / "permutations_summary.csv", index=False)

    # ---------------- перевірки
    def pt(m, pr="P1", sl="all", met="macro_f1"):
        r = main_t[(main_t["model"] == m) & (main_t["protocol"] == pr) & (main_t["slice"] == sl) & (main_t["metric"] == met)]
        return float(r["point"].iloc[0]) if len(r) else float("nan")

    checks = []
    for m in [x for x in (*TEXT, *GNN_MODELS, *FUSION_MODELS) if x in present and x not in GRAPH_ONLY]:
        checks.append({"check": f"{m}: macro-F1 P1 (усі 412) вище за мажоритарний", "hard": True, "passed": bool(pt(m) > pt("majority")), "detail": f"{pt(m):.3f} проти {pt('majority'):.3f}"})
    for _, r in csum.iterrows():
        checks.append({"check": f"{r['model']}: перестановочний контроль ({int(r['n'])} перестановок, {r['criterion']})", "hard": True, "passed": bool(r["passed"]),
                       "detail": f"MCC середнє {r['mean']:.3f}, [{r['q025']:.3f}; {r['q975']:.3f}], мін-макс [{r['min']:.3f}; {r['max']:.3f}], середнє |MCC| {r['mean_abs']:.3f}"})
    for m in [x for x in GRAPH_ONLY if x in present]:
        checks.append({"check": f"{m}: MCC на всіх 412 не вище 0,8 (поріг витоку)", "hard": True, "passed": bool(pt(m, met="mcc") <= 0.8), "detail": f"{pt(m, met='mcc'):.3f}"})
    sd_rows = []
    for (pr, m), d in main_pred.groupby(["protocol", "model"]):
        if pr != "P1":
            continue
        for sd, part in d.groupby("seed"):
            ks = g["key"]
            q = part.set_index("key").loc[ks, "p"].to_numpy()
            sd_rows.append({"protocol": pr, "model": m, "seed": int(sd), "macro_f1": binary_metrics(gi.loc[ks, "y"].to_numpy(), q)["macro_f1"]})
    sdt = pd.DataFrame(sd_rows)
    sdt.to_csv(out / "seeds.csv", index=False)
    for (pr, m), d in sdt.groupby(["protocol", "model"]):
        if len(d) > 1 and m not in ("tfidf", "bge_lr"):
            checks.append({"check": f"{m}: розкид macro-F1 між seed (P1) не більше 0,03", "hard": False, "passed": bool(d["macro_f1"].std(ddof=1) <= 0.03),
                           "detail": f"sd {d['macro_f1'].std(ddof=1):.3f}, seed {len(d)}"})
    (out / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------------- таблиці для звіту
    lines = [f"Найкраща текстова (за зваженим валідаційним macro-F1): {best_text}; найкраща гібридна: {best_hyb}", ""]
    lines += ["### Вибір за валідацією (P1)", "", "| Модель | група | valid macro-F1 | одиниць | роль |", "|---|---|---|---|---|"]
    for _, r in sel.sort_values(["group", "valid_macro_f1"], ascending=[True, False]).iterrows():
        if r["group"] != "other":
            lines.append(f"| {r['model']} | {r['group']} | {fmt(r['valid_macro_f1'], 4)} | {int(r['n_units'])} | {r['role']} |")
    lines.append("")
    for pr in PROTOCOLS:
        for sl in ("all", "ru"):
            t = main_t[(main_t["protocol"] == pr) & (main_t["slice"] == sl)]
            if t.empty:
                continue
            lines += [f"### {pr}, {'усі' if sl == 'all' else 'російськомовні'} (n = {int(t['n'].iloc[0])})", "",
                      "| Модель | macro-F1 | ДІ повідомл. | ДІ канали | MCC | ROC-AUC | PR-AUC | Специфічність |", "|---|---|---|---|---|---|---|---|"]
            for m in order:
                r = t[t["model"] == m].set_index("metric")
                if r.empty:
                    continue
                lines.append(f"| {m} | {fmt(r.loc['macro_f1', 'point'])} | [{fmt(r.loc['macro_f1', 'msg_lo'])}; {fmt(r.loc['macro_f1', 'msg_hi'])}] | "
                             f"[{fmt(r.loc['macro_f1', 'ch_lo'])}; {fmt(r.loc['macro_f1', 'ch_hi'])}] | {fmt(r.loc['mcc', 'point'])} | {fmt(r.loc['roc_auc', 'point'])} | "
                             f"{fmt(r.loc['pr_auc', 'point'])} | {fmt(r.loc['specificity', 'point'])} |")
            lines.append("")
    lines += ["### Парні різниці macro-F1 (P1)", "", "| Зріз | A | B | різниця | ДІ повідомл. | ДІ канали | p (бутстреп, гірше з двох) | Макнемар p |", "|---|---|---|---|---|---|---|---|"]
    for _, r in paired[(paired["protocol"] == "P1") & (paired["metric"] == "macro_f1")].iterrows():
        lines.append(f"| {r['slice']} | {r['A']} | {r['B']} | {fmt(r['diff'])} | [{fmt(r['message_lo'])}; {fmt(r['message_hi'])}] | [{fmt(r['channel_lo'])}; {fmt(r['channel_hi'])}] | "
                     f"{fmt(r['p_max'])} | {fmt(r['mcnemar_p'])} |")
    lines += ["", "### H1 (P1, російськомовний зріз)", "", h1.round(3).to_string(index=False), "",
              "### H2", "", h2.round(3).to_string(index=False), "",
              "### Поправка Холма (H3 ще не перевірена, p = 1)", "", json.dumps(hol, ensure_ascii=False, indent=1), "",
              "### Покриття золотих типами ребер", "", cov.round(3).to_string(index=False), "",
              "### Перестановочні контролі (MCC на 412 золотих)", "", csum.round(3).to_string(index=False), ""]
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    write_run_json(out, "scripts/v11_eval_s08.py", {"n_boot": args.n_boot, "seed": args.seed, "best_text": best_text, "best_hybrid": best_hyb, "dirs": [d.name for d in dirs],
                                                    "seconds": round(time.time() - t0)})
    print(f"Готово за {time.time() - t0:.0f} с; перевірок {len(checks)}, не пройдено: {[c['check'] for c in checks if not c['passed']]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
