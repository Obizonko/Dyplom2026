"""S10, розвідувальна чутливість за преєстрацією 11.5: той самий конвеєр H3 на підмножинах ознак без мережевих ознак.

Запуск:  python -I scripts/s10_sensitivity.py [--n-boot 1000] [--n-perm 20]
Читає results/10_cascades/clusters_hdbscan_{10,25,50}.csv (ознаки і мітки кластерів із s10_cascades.py), нічого не кластеризує заново.
Підмножини: all (17 ознак, повторює основний результат як контроль відтворення), B (без share_in_network, n_communities),
C (без share_in_network, n_communities, n_fwd_edges, fwd_edges_per_msg, fwd_depth, fwd_width), D (лише share_in_network).
Параметри класифікатора, CV (GroupKFold за домінантним каналом), 5 seed, бутстрепи і перестановки ті самі, що в s10_cascades.py (імпортуються звідти).
Пише results/10_cascades/sensitivity.csv, sensitivity.json (критерій по підмножинах) і sensitivity_shap_C.csv.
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

import s10_cascades as s10  # noqa: E402
from narr import cascades as cs  # noqa: E402

NET = ["share_in_network", "n_communities"]
NETFWD = NET + ["n_fwd_edges", "fwd_edges_per_msg", "fwd_depth", "fwd_width"]
SUBSETS = {"all": list(cs.CASCADE_FEATURES), "B_без_мережі": [c for c in cs.CASCADE_FEATURES if c not in NET],
           "C_без_мережі_і_форвардів": [c for c in cs.CASCADE_FEATURES if c not in NETFWD], "D_лише_share_in_network": ["share_in_network"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "10_cascades"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    out = Path(args.out)
    rows, shap_rows = [], []
    from sklearn.metrics import roc_auc_score

    for size in s10.SIZES:
        name = f"hdbscan_{size}"
        f = pd.read_csv(out / f"clusters_{name}.csv", index_col="cluster")
        d = f[f["label"].notna()]
        y, groups = d["label"].to_numpy().astype(int), d["dominant_channel"].to_numpy()
        prev = float(y.mean())
        for sub, cols in SUBSETS.items():
            X = d[cols].to_numpy(dtype=float)
            p = s10.oof_lgbm(X, y, groups)
            bt = s10.boot_pr(y, p, groups, args.n_boot, args.seed)
            perm = [s10.pr_auc(y, s10.oof_lgbm(X, np.random.default_rng(1000 + k).permutation(y), groups, seeds=(0,))) for k in range(args.n_perm)]
            rows.append({"set": name, "subset": sub, "n_features": len(cols), "n": int(len(y)), "n_pos": int(y.sum()), "prevalence": prev, "pr_auc": s10.pr_auc(y, p),
                         "roc_auc": float(roc_auc_score(y, p)), "ci_cluster_lo": bt["cluster"]["lo"], "ci_cluster_hi": bt["cluster"]["hi"], "ci_group_lo": bt["group"]["lo"],
                         "ci_group_hi": bt["group"]["hi"], "p_cluster": bt["cluster"]["p_not_above_prev"], "p_group": bt["group"]["p_not_above_prev"],
                         "above_prev_both": bool(bt["cluster"]["lo"] > prev and bt["group"]["lo"] > prev), "perm_mean": float(np.mean(perm)), "perm_q975": float(np.quantile(perm, 0.975))})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            if sub.startswith("C_"):
                import lightgbm as lgb
                import shap

                m_ = lgb.LGBMClassifier(random_state=0, **s10.LGB).fit(X, y)
                sv = shap.TreeExplainer(m_).shap_values(X)
                sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if getattr(sv, "ndim", 2) == 3 else sv)
                for c, v in zip(cols, np.abs(sv).mean(axis=0)):
                    shap_rows.append({"set": name, "feature": c, "mean_abs_shap": float(v)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "sensitivity.csv", index=False)
    pd.DataFrame(shap_rows).to_csv(out / "sensitivity_shap_C.csv", index=False)
    verdict = {sub: bool(g["above_prev_both"].all() and len(g) == len(s10.SIZES)) for sub, g in df.groupby("subset")}
    (out / "sensitivity.json").write_text(json.dumps({"criterion_met_all_three_sizes": verdict, "prereg": "11.5", "exploratory": True}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Критерій на всіх трьох розмірах:", verdict, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
