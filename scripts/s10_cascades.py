"""S10: кластери-наративи, ознаки каскадів, H3 (преєстрація 5 і 11.4).

Запуск:  python -I scripts/s10_cascades.py [--out results/10_cascades] [--n-boot 1000] [--n-perm 20]
Кроки: UMAP(15D) ембедингів (кеш data/interim/features/umap15.npy) -> HDBSCAN (min_cluster_size 10, 25, 50) і компоненти семантичних копій ->
ознаки каскадів -> мітка кластера (проксі за слабкими мітками) -> LightGBM з CV за групами (домінантний канал) -> PR-AUC з двома ДІ, Mann-Whitney з Холмом, SHAP.
Золоті мітки тут не використовуються взагалі (золоті повідомлення входять до кластерів лише як точки без мітки).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from narr import cascades as cs, textmodels as tm  # noqa: E402
from narr.io import write_run_json  # noqa: E402

SIZES = (10, 25, 50)
MIN_LABELED = 5
LGB = dict(num_leaves=7, n_estimators=200, learning_rate=0.05, min_child_samples=10, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4)


def pr_auc(y, p):
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def oof_lgbm(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seeds=(0, 1, 2, 3, 4), n_splits: int = 5, cols=None) -> np.ndarray:
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold

    Xs = X if cols is None else X[:, cols]
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(Xs, y, groups):
        for sd in seeds:
            m = lgb.LGBMClassifier(random_state=sd, **LGB)
            m.fit(Xs[tr], y[tr])
            p[te] += m.predict_proba(Xs[te])[:, 1] / len(seeds)
    return p


def boot_pr(y, p, groups, n_boot, seed):
    """ДІ PR-AUC: бутстреп по кластерах і по групах (каналах); p-значення: частка вибірок PR-AUC <= частки позитивних."""
    rng = np.random.default_rng(seed)
    n = len(y)
    prev = float(y.mean())
    ug = np.unique(groups)
    by = [np.flatnonzero(groups == g) for g in ug]
    out = {}
    for kind in ("cluster", "group"):
        vals = []
        for _ in range(n_boot):
            ix = rng.integers(0, n, n) if kind == "cluster" else np.concatenate([by[i] for i in rng.integers(0, len(ug), len(ug))])
            if 0 < y[ix].sum() < len(ix):
                vals.append(pr_auc(y[ix], p[ix]))
        v = np.array(vals)
        out[kind] = {"lo": float(np.quantile(v, 0.025)), "hi": float(np.quantile(v, 0.975)), "p_not_above_prev": float(((v <= prev).sum() + 1) / (len(v) + 1))}
    return out


def holm_adjust(p: np.ndarray) -> np.ndarray:
    o = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "10_cascades"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    emb_dir = ROOT / "data" / "interim" / "embeddings"
    index = pd.read_parquet(emb_dir / "bge_m3_index.parquet")
    n = len(index)
    keys = index["key"].to_numpy()
    row = pd.Series(np.arange(n), index=keys)
    E = np.asarray(np.load(emb_dir / "bge_m3_fp16.npy", mmap_mode="r"), dtype=np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    ts = pd.to_datetime(index["date_utc"], utc=True)
    hours = ((ts - ts.min()).dt.total_seconds() / 3600.0).to_numpy()
    channel = index["channel_id"].to_numpy()
    labeled = index["in_labeled"].to_numpy().astype(bool)
    weak = index["narrative_id"].notna().to_numpy() & labeled
    print(f"Повідомлень {n}, розмічених {int(labeled.sum())}, наративних слабких міток {int(weak.sum())}", flush=True)

    import pyarrow.parquet as pq

    fe = pq.read_table(ROOT / "data" / "raw" / "extracted" / "parquet_set" / "forward_edges.parquet",
                       columns=["logical_src_channel_id", "logical_src_message_id", "logical_dst_channel_id", "logical_dst_message_id"]).to_pandas()
    ks, kd = tm.make_key(fe["logical_src_channel_id"], fe["logical_src_message_id"]), tm.make_key(fe["logical_dst_channel_id"], fe["logical_dst_message_id"])
    ok = pd.Series(ks).isin(row.index).to_numpy() & pd.Series(kd).isin(row.index).to_numpy()
    fsrc, fdst = row.loc[ks[ok]].to_numpy(), row.loc[kd[ok]].to_numpy()
    keep = fsrc != fdst
    fsrc, fdst = fsrc[keep], fdst[keep]
    comm = pd.read_csv(ROOT / "results" / "03_network" / "communities.csv")
    community = dict(zip(comm["channel_id"], comm["community_log"]))
    uname = dict(zip(comm["channel_id"], comm["username"]))

    # ---- UMAP 15D (кеш)
    u_path = ROOT / "data" / "interim" / "features" / "umap15.npy"
    if u_path.exists():
        U = np.load(u_path)
    else:
        import umap

        t1 = time.time()
        U = umap.UMAP(n_components=15, n_neighbors=15, min_dist=0.0, metric="cosine", random_state=42).fit_transform(E).astype(np.float32)
        np.save(u_path, U)
        print(f"UMAP 15D: {time.time() - t1:.0f} с", flush=True)

    # ---- кандидати
    sets = {}
    from sklearn.cluster import HDBSCAN

    for m in SIZES:
        t1 = time.time()
        lab = HDBSCAN(min_cluster_size=m).fit_predict(U)
        sets[f"hdbscan_{m}"] = cs.relabel_min_size(lab, 1)
        print(f"HDBSCAN {m}: кластерів {len(set(lab)) - (1 if -1 in lab else 0)}, шум {(lab < 0).mean():.1%}, {time.time() - t1:.0f} с", flush=True)
    sp = pd.read_parquet(ROOT / "data" / "interim" / "features" / "sem_pairs_any_0985.parquet")
    ci_, cj_ = row.loc[sp["key_i"]].to_numpy(), row.loc[sp["key_j"]].to_numpy()
    comp = cs.components(n, ci_, cj_)
    for m in SIZES:
        sets[f"copies_{m}"] = cs.relabel_min_size(comp, m)
    pd.DataFrame({"key": keys, **{k: v for k, v in sets.items()}}).to_parquet(out / "message_clusters.parquet", index=False)  # кластер кожного повідомлення (-1 поза кластерами)
    summary, feats_all = [], {}
    for name, lab in sets.items():
        f = cs.cluster_features(lab, hours, channel, E, fsrc, fdst, community)
        lb = cs.cluster_labels(lab, weak, labeled, MIN_LABELED)
        f = f.join(lb[["n_labeled", "narr_share", "label"]])
        feats_all[name] = f
        f.to_csv(out / f"clusters_{name}.csv")
        summary.append({"set": name, "n_clusters": int(len(f)), "n_in_clusters": int((lab >= 0).sum()), "n_labeled_clusters": int(f["label"].notna().sum()),
                        "n_narrative": int((f["label"] == 1).sum()), "prevalence": float(f["label"].dropna().mean()) if f["label"].notna().any() else float("nan"),
                        "median_size": float(f["size"].median())})
        print(summary[-1], flush=True)
    pd.DataFrame(summary).to_csv(out / "sets_summary.csv", index=False)

    # ---- класифікація, H3
    import lightgbm as lgb
    from scipy.stats import mannwhitneyu

    res, mw_rows, shap_rows = [], [], []
    for name, f in feats_all.items():
        d = f[f["label"].notna()].copy()
        X, y, groups = d[cs.CASCADE_FEATURES].to_numpy(dtype=float), d["label"].to_numpy().astype(int), d["dominant_channel"].to_numpy()
        prev = float(y.mean())
        if y.sum() < 5 or y.sum() > len(y) - 5 or len(np.unique(groups)) < 5:
            res.append({"set": name, "n": int(len(y)), "n_pos": int(y.sum()), "prevalence": prev, "note": "замало кластерів одного з класів"})
            continue
        p = oof_lgbm(X, y, groups)
        ps = oof_lgbm(X, y, groups, seeds=(0,), cols=[cs.CASCADE_FEATURES.index("size")])
        bt = boot_pr(y, p, groups, args.n_boot, args.seed)
        point = pr_auc(y, p)
        perm = [pr_auc(y, oof_lgbm(X, np.random.default_rng(1000 + k).permutation(y), groups, seeds=(0,))) for k in range(args.n_perm)]
        from sklearn.metrics import roc_auc_score

        res.append({"set": name, "n": int(len(y)), "n_pos": int(y.sum()), "prevalence": prev, "pr_auc": point, "roc_auc": float(roc_auc_score(y, p)),
                    "ci_cluster_lo": bt["cluster"]["lo"], "ci_cluster_hi": bt["cluster"]["hi"], "ci_group_lo": bt["group"]["lo"], "ci_group_hi": bt["group"]["hi"],
                    "p_cluster": bt["cluster"]["p_not_above_prev"], "p_group": bt["group"]["p_not_above_prev"],
                    "above_prev_both": bool(bt["cluster"]["lo"] > prev and bt["group"]["lo"] > prev), "pr_auc_size_only": pr_auc(y, ps),
                    "perm_mean": float(np.mean(perm)), "perm_q975": float(np.quantile(perm, 0.975)), "perm_n": int(args.n_perm), "n_groups": int(len(np.unique(groups)))})
        pd.DataFrame({"cluster": d.index, "y": y, "p": p, "group": groups}).to_csv(out / f"oof_{name}.csv", index=False)
        pv = []
        for c in cs.CASCADE_FEATURES:
            a, b = d.loc[d["label"] == 1, c].to_numpy(), d.loc[d["label"] == 0, c].to_numpy()
            r = mannwhitneyu(a, b, alternative="two-sided") if len(a) and len(b) else None
            pv.append(1.0 if r is None else float(r.pvalue))
            mw_rows.append({"set": name, "feature": c, "median_narrative": float(np.median(a)), "median_other": float(np.median(b)), "p": pv[-1]})
        adj = holm_adjust(np.array(pv))
        for k in range(len(cs.CASCADE_FEATURES)):
            mw_rows[-len(cs.CASCADE_FEATURES) + k]["p_holm"] = float(adj[k])
        if name.startswith("hdbscan"):
            import shap

            m_ = lgb.LGBMClassifier(random_state=0, **LGB).fit(X, y)
            sv = shap.TreeExplainer(m_).shap_values(X)
            sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if getattr(sv, "ndim", 2) == 3 else sv)
            for c, v in zip(cs.CASCADE_FEATURES, np.abs(sv).mean(axis=0)):
                shap_rows.append({"set": name, "feature": c, "mean_abs_shap": float(v)})
        print(res[-1], flush=True)
    resdf = pd.DataFrame(res)
    resdf.to_csv(out / "h3_results.csv", index=False)
    pd.DataFrame(mw_rows).to_csv(out / "mannwhitney.csv", index=False)
    pd.DataFrame(shap_rows).to_csv(out / "shap.csv", index=False)

    hd = resdf[resdf["set"].str.startswith("hdbscan") & resdf["pr_auc"].notna()]
    p_h3 = float(max(hd[["p_cluster", "p_group"]].max())) if len(hd) == 3 else None
    met = bool(len(hd) == 3 and hd["above_prev_both"].all())
    h3 = {"sizes": list(SIZES), "criterion_met_before_holm": met, "p_for_holm": p_h3, "verdict": "критерій виконано (до Холма)" if met else "не усталено",
          "per_size": hd[["set", "n", "n_pos", "prevalence", "pr_auc", "ci_cluster_lo", "ci_group_lo", "pr_auc_size_only", "perm_q975"]].to_dict("records")}
    (out / "h3.json").write_text(json.dumps(h3, ensure_ascii=False, indent=1), encoding="utf-8")
    print("H3:", h3["verdict"], flush=True)

    # ---- 20 найбільших кластерів (HDBSCAN 25) з прикладами текстів для опису словами
    f25 = feats_all["hdbscan_25"].sort_values("size", ascending=False).head(20)
    lab25 = sets["hdbscan_25"]
    need = []
    ex = {}
    for c in f25.index:
        idx = np.flatnonzero(lab25 == c)
        cen = E[idx].mean(axis=0)
        near = idx[np.argsort(-(E[idx] @ cen))[:4]]
        ex[c] = near
        need += keys[near].tolist()
    texts = tm.load_texts(ROOT / "data" / "raw", np.array(need))
    rows = []
    for c, r in f25.iterrows():
        top = r["dominant_channel"]
        rows.append({"cluster": c, "size": int(r["size"]), "n_channels": int(r["n_channels"]), "top_channel": uname.get(top, int(top)), "top_channel_share": round(r["top_channel_share"], 3),
                     "n_labeled": int(r["n_labeled"]), "narr_share": None if pd.isna(r["narr_share"]) else round(float(r["narr_share"]), 3),
                     "label": None if pd.isna(r["label"]) else int(r["label"]), "duration_days": round(float(r["duration_days"]), 1),
                     "examples": " || ".join(str(texts.get(k, ""))[:260] for k in keys[ex[c]])})
    pd.DataFrame(rows).to_csv(out / "top20_clusters_hdbscan25.csv", index=False)

    # ---- рисунки
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from narr.viz import C_ACC, C_NEG, C_POS, _style

    _style()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, (_, r) in enumerate(hd.iterrows()):
        ax.errorbar(k, r["pr_auc"], yerr=[[r["pr_auc"] - r["ci_cluster_lo"]], [r["ci_cluster_hi"] - r["pr_auc"]]], fmt="o", color=C_ACC, capsize=4,
                    label="PR-AUC, ДІ по кластерах" if k == 0 else None)
        ax.errorbar(k + 0.12, r["pr_auc"], yerr=[[r["pr_auc"] - r["ci_group_lo"]], [r["ci_group_hi"] - r["pr_auc"]]], fmt="s", color=C_POS, capsize=4,
                    label="ДІ по каналах" if k == 0 else None)
        ax.hlines(r["prevalence"], k - 0.3, k + 0.4, color=C_NEG, ls="--", label="частка позитивних" if k == 0 else None)
    ax.set_xticks(range(len(hd)))
    ax.set_xticklabels([s.replace("hdbscan_", "min_cluster_size ") for s in hd["set"]])
    ax.set(ylabel="PR-AUC (позафолдова)", title="H3: структура каскаду проти частки позитивних кластерів")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "10_h3_pr_auc.png", dpi=150)
    plt.close(fig)

    f = feats_all["hdbscan_25"]
    d = f[f["label"].notna()]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for lab_, col, nm in ((0, C_NEG, "органічні (частка наративних < 0,5)"), (1, C_POS, "наративні (≥ 0,5)")):
        s = d[d["label"] == lab_]
        ax.scatter(s["n_channels"], s["duration_days"], s=np.clip(s["size"] / 4, 6, 200), alpha=0.5, color=col, label=nm)
    ax.set(xscale="log", yscale="symlog", xlabel="каналів у кластері", ylabel="тривалість, діб", title="Кластери HDBSCAN (min_cluster_size 25)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "10_clusters_scatter.png", dpi=150)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, lab_, title in zip(axs, (1, 0), ("наративний кластер (найбільший)", "органічний кластер (найбільший)")):
        c = d[d["label"] == lab_].sort_values("size", ascending=False).index[0]
        idx = np.flatnonzero(lab25 == c)
        order = pd.Series(channel[idx]).rank(method="dense").to_numpy()
        ax.scatter(hours[idx] - hours[idx].min(), order, s=8, color=C_POS if lab_ else C_NEG, alpha=0.6)
        ax.set(xlabel="годин від першого повідомлення", ylabel="канал (порядковий номер)", title=f"{title}: {len(idx)} повідомлень, {int(d.loc[c, 'n_channels'])} каналів")
    fig.tight_layout()
    fig.savefig(out / "figures" / "10_timelines.png", dpi=150)
    plt.close(fig)

    write_run_json(out, "scripts/s10_cascades.py", {"n_boot": args.n_boot, "n_perm": args.n_perm, "sizes": list(SIZES), "min_labeled": MIN_LABELED, "lgbm": LGB,
                                                    "seconds": round(time.time() - t0)})
    print(f"Готово за {time.time() - t0:.0f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
