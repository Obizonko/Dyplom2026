"""S9: гейтований гібрид (текст bge-m3 + GNN), конкатенація, stacking і абляції; за преєстрацією 1.1 і 1.2 (розділи 11.1, 11.3).

Запуск:  python -I scripts/s09_run.py --v11 --out results/v11/09_fusion [--seeds 5] [--n-perm 5] [--arch auto]
Перевірка: python -I scripts/s09_run.py --sanity   (перенавчання на 32 прикладах, втрата майже до нуля)
Варіанти (граф повний = семантика cos 0,985 між каналами, форварди, co_publication, публікація каналом; текстові ознаки вузлів = ембединг bge-m3):
  gate_full      гейт α, повний граф, текстові ознаки вузлів
  gate_nosem / gate_nofwd / gate_nocopub   те саме без одного типу ребер (абляції; gate_nosem це H2 для гейтованого гібрида)
  gate_notext    те саме, але вузли графа без текстових ознак (гілка t лишається)
  concat_full    конкатенація замість гейта (це і порівняння з конкатенацією, і абляція «гейт → конкатенація»)
  stack_full     stacking: логістична регресія на логітах окремо навчених text і graph, підібрана на валідації
`--arch auto`: GNN-гілка це найкраща з GraphSAGE, R-GCN, HGT за зваженим валідаційним macro-F1 у S8 (results/v11/08_gnn/units, P1, повна модель).
Контроль: --n-perm перестановок міток для gate_full (seed 1000 + k). Для кожного тестового повідомлення зберігається α (колонка alpha).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import s08_run  # noqa: E402
from narr import features as ft, fusion, gnn, textmodels as tm  # noqa: E402
from narr.evaluate import weighted_macro_f1  # noqa: E402
from narr.io import ROOT, write_run_json  # noqa: E402

SPECS = {
    "gate_full": dict(mode="gate", text=True, thr=0.985, fwd=True, copub=True),
    "gate_nosem": dict(mode="gate", text=True, thr=None, fwd=True, copub=True),
    "gate_nofwd": dict(mode="gate", text=True, thr=0.985, fwd=False, copub=True),
    "gate_nocopub": dict(mode="gate", text=True, thr=0.985, fwd=True, copub=False),
    "gate_notext": dict(mode="gate", text=False, thr=0.985, fwd=True, copub=True),
    "concat_full": dict(mode="concat", text=True, thr=0.985, fwd=True, copub=True),
    "stack_full": dict(mode="stack", text=True, thr=0.985, fwd=True, copub=True),
}


def best_arch(s08_dir: Path) -> tuple[str, pd.DataFrame]:
    """Найкраща GNN за середнім валідаційним macro-F1 (P1, повні моделі sage_full, rgcn_full, hgt_full), золоті не використовуються."""
    rows = []
    for p in sorted((s08_dir / "units").glob("*.json")):
        u = json.loads(p.read_text(encoding="utf-8"))
        if u["model"] in ("sage_full", "rgcn_full", "hgt_full") and u["protocol"] == "P1":
            rows.append({"model": u["model"], "valid_macro_f1": u["valid_macro_f1"]})
    t = pd.DataFrame(rows).groupby("model", as_index=False).agg(valid_macro_f1=("valid_macro_f1", "mean"), n=("valid_macro_f1", "size"))
    if t.empty:
        raise SystemExit("немає результатів S8 для вибору архітектури (results/v11/08_gnn)")
    return t.sort_values("valid_macro_f1", ascending=False)["model"].iloc[0].split("_")[0], t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=str(ROOT / "data" / "interim" / "embeddings"))
    ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
    ap.add_argument("--out", default=str(ROOT / "results" / "v11" / "09_fusion"))
    ap.add_argument("--s08-dir", default=str(ROOT / "results" / "v11" / "08_gnn"))
    ap.add_argument("--variants", default="gate_full,gate_nosem,gate_nofwd,gate_nocopub,gate_notext,concat_full,stack_full")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--arch", default="auto", choices=["auto", "sage", "rgcn", "hgt"])
    ap.add_argument("--n-perm", type=int, default=0, help="перестановок міток для gate_full")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--v11", action="store_true")
    ap.add_argument("--fwd", default=str(ROOT / "data" / "raw" / "extracted" / "parquet_set" / "forward_edges.parquet"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    t_all = time.time()
    index, keys, E, pairs, chan_ids, cf = s08_run.load_graph_inputs(
        Path(args.emb_dir), ROOT / "data_small" / "channel_flow_edges.csv", ROOT / "results" / "03_network" / "communities.csv",
        ROOT / "data" / "interim" / "features" / "sem_pairs_0975.parquet")
    row = pd.Series(np.arange(len(keys)), index=keys)
    th_map = index.set_index("key")["text_hash"]
    msg_channel = index["channel_id"].to_numpy()
    print(f"Вузли msg {len(keys)}, chan {len(chan_ids)}, семантичних пар {len(pairs)}", flush=True)

    if args.sanity:
        splits = tm.load_splits(args.splits_dir, ("P1",))
        tr = splits[0]["train"]
        pos, neg = tr[tr["weak_narrative"]], tr[~tr["weak_narrative"]]
        sub = pd.concat([pos.sample(16, random_state=0), neg.sample(16, random_state=0)])
        idx = row.loc[sub["key"]].to_numpy()
        y = np.zeros(len(keys), dtype=np.int64)
        y[idx] = sub["weak_narrative"].astype(int).to_numpy()
        data = gnn.build_graph(E, msg_channel, pairs, chan_ids, cf, text=True)
        arch = "sage" if args.arch == "auto" else args.arch
        for mode in ("gate", "concat", "text"):
            r = fusion.train_fusion(data, E, y, idx, idx, {"train": idx}, seed=0, mode=mode, arch=arch, epochs=80, hidden=args.hidden, batch_size=32, patience=80,
                                    p_mod=0.0, log=lambda *_: None)
            h = r["history"]
            print(f"САНІТІ {mode}: втрата {h[0]['train_loss']:.4f} -> {h[-1]['train_loss']:.4f}; valid(=train) macro-F1 {r['valid_macro_f1']:.3f} на епосі {r['epoch']}")
            assert h[-1]["train_loss"] < 0.05 and r["valid_macro_f1"] > 0.99, f"перенавчання на 32 прикладах не вдалося ({mode})"
        print("САНІТІ ПРОЙДЕНО")
        return 0

    arch = args.arch
    if arch == "auto":
        arch, sel = best_arch(Path(args.s08_dir))
        print(f"GNN-гілка: {arch} (вибір за валідацією S8)\n{sel.to_string(index=False)}", flush=True)
    (out / "units").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    splits = tm.load_splits(args.splits_dir, ("P1",))
    for s in splits:
        for part in ("train", "test"):
            s[part]["text_hash"] = s[part]["key"].map(th_map)
    from narr import weights as wt

    cc, pk, _ = wt.load_v11_inputs(ROOT)
    pd.DataFrame(wt.attach_weights(splits, pk, cc, th_map)).to_csv(out / "weights_summary.csv", index=False)
    import pyarrow.parquet as pq

    fe = pq.read_table(args.fwd, columns=["logical_src_channel_id", "logical_src_message_id", "logical_dst_channel_id", "logical_dst_message_id"]).to_pandas()
    ks, kd = tm.make_key(fe["logical_src_channel_id"], fe["logical_src_message_id"]), tm.make_key(fe["logical_dst_channel_id"], fe["logical_dst_message_id"])
    ok = pd.Series(ks).isin(row.index).to_numpy() & pd.Series(kd).isin(row.index).to_numpy()
    fwd = pd.DataFrame({"src": row.loc[ks[ok]].to_numpy(), "dst": row.loc[kd[ok]].to_numpy()})
    fwd = fwd[fwd["src"] != fwd["dst"]].drop_duplicates()
    copub = pd.read_parquet(ROOT / "data" / "interim" / "features" / "copub_pairs.parquet")
    print(f"Форварди {len(fwd)}, co_publication {len(copub)}, GNN-гілка {arch}", flush=True)

    variants = args.variants.split(",")
    for variant in variants:
        sp = SPECS[variant]
        pr_v = None if sp["thr"] is None else pairs[pairs["cos"] >= sp["thr"] - 1e-9]
        data = gnn.build_graph(E, msg_channel, pr_v, chan_ids, cf, text=sp["text"], fwd=fwd if sp["fwd"] else None, copub=copub if sp["copub"] else None)
        jobs = [(variant, sd, None) for sd in range(args.seeds)]
        if args.n_perm and variant == "gate_full":
            jobs += [(variant + "_shuf", k, 1000 + k) for k in range(args.n_perm)]
        for name, sd, shuf in jobs:
            un = tm.unit_name(name, "P1", sd)
            pj, pp = out / "units" / f"{un}.json", out / "predictions" / f"{un}.parquet"
            if pj.exists() and pp.exists():
                print(f"[пропуск] {un}", flush=True)
                continue
            print(f"[{time.strftime('%H:%M:%S')}] {un}", flush=True)
            t0 = time.time()
            preds, per = [], []
            for s in splits:
                tr, te = s["train"].reset_index(drop=True), s["test"].reset_index(drop=True)
                m_va = tr["is_valid"].astype(bool)
                m_tr = ~m_va
                y = np.zeros(len(keys), dtype=np.int64)
                ti = row.loc[tr["key"]].to_numpy()
                yt = tr["weak_narrative"].astype(int).to_numpy()
                y[ti] = yt if shuf is None else np.random.default_rng(shuf).permutation(yt)
                te_idx = row.loc[te["key"]].to_numpy()
                tr_idx, va_idx = ti[m_tr.to_numpy()], ti[m_va.to_numpy()]
                w_all = np.zeros(len(keys), dtype=np.float32)
                w_all[ti] = tr["weight"].to_numpy()
                kw = dict(seed=sd, arch=arch, epochs=args.epochs, hidden=args.hidden, batch_size=args.batch_size, w_all=w_all, log=lambda *_: None)
                alpha = None
                if sp["mode"] == "stack":
                    rt = fusion.train_fusion(None, E, y, tr_idx, va_idx, {"valid": va_idx, "test": te_idx}, mode="text", **kw)
                    rg = fusion.train_fusion(data, E, y, tr_idx, va_idx, {"valid": va_idx, "test": te_idx}, mode="graph", **kw)
                    wv = w_all[va_idx[np.argsort(va_idx)]]
                    yv = y[np.sort(va_idx)]
                    p_test = fusion.stack_fit_predict([rt["probs"]["valid"][1], rg["probs"]["valid"][1]], yv, wv, [rt["probs"]["test"][1], rg["probs"]["test"][1]])
                    ids = rt["probs"]["test"][0]
                    # валідаційна оцінка стекінгу: та сама валідація, на якій підібрано мета-модель (2 параметри)
                    pv = fusion.stack_fit_predict([rt["probs"]["valid"][1], rg["probs"]["valid"][1]], yv, wv, [rt["probs"]["valid"][1], rg["probs"]["valid"][1]])
                    r = {"valid_macro_f1": float(weighted_macro_f1(yv, pv, wv)), "epoch": f"{rt['epoch']}+{rg['epoch']}", "history": [], "base_valid": [rt["valid_macro_f1"], rg["valid_macro_f1"]]}
                else:
                    r = fusion.train_fusion(data, E, y, tr_idx, va_idx, {"test": te_idx}, mode=sp["mode"], **kw)
                    ids, p_test = r["probs"]["test"]
                    if sp["mode"] == "gate":
                        alpha = pd.Series(r["alpha"]["test"][1], index=r["alpha"]["test"][0]).loc[te_idx].to_numpy()
                pm_ = pd.Series(p_test, index=ids).loc[te_idx].to_numpy()
                d = pd.DataFrame({"protocol": "P1", "fold": s["fold"], "model": name, "seed": sd, "channel_id": te["channel_id"].to_numpy(),
                                  "message_id": te["message_id"].to_numpy(), "p": pm_})
                if alpha is not None:
                    d["alpha"] = alpha
                preds.append(d)
                per.append({"fold": s["fold"], "valid_macro_f1": r["valid_macro_f1"], "best_epoch": r["epoch"], "history": r["history"],
                            **({"alpha_mean": float(alpha.mean()), "alpha_std": float(alpha.std())} if alpha is not None else {})})
            pd.concat(preds, ignore_index=True).to_parquet(pp, index=False)
            info = {"model": name, "protocol": "P1", "seed": sd, "shuffle_seed": shuf, "rules": "v1.1", "arch": arch, "batch_size": args.batch_size,
                    "valid_macro_f1": float(np.mean([x["valid_macro_f1"] for x in per])), "splits": per, "seconds": round(time.time() - t0, 1)}
            pj.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  готово за {info['seconds']} с, valid macro-F1 {info['valid_macro_f1']:.4f}", flush=True)
        del data
    write_run_json(out, "scripts/s09_run.py", {"args": vars(args), "arch": arch, "seconds": round(time.time() - t_all)})
    print(f"Готово за {time.time() - t_all:.0f} с")
    return 0


if __name__ == "__main__":
    sys.exit(main())
