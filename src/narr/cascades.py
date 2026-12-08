"""S10: кандидати-наративи (кластери повідомлень) і ознаки каскадів.

Кластер це множина повідомлень, що утворює кандидата у наратив: компонента зв'язності семантичних копій (cos >= 0,985, будь-які канали) або кластер HDBSCAN
на UMAP(15D) ембедингів. Ознаки каскаду не містять міток: лише час, канали, форварди, ембединги, спільноти каналів мережі S3.
Мітка кластера (проксі, обмеження записується): частка наративних слабких міток серед розмічених членів не менша за 0,5, якщо розмічених членів не менше `min_labeled`.
Ознаки рахуються для кожного кластера окремо, повертається таблиця (рядок на кластер).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CASCADE_FEATURES = ["size", "n_channels", "top_channel_share", "ch_1h", "ch_6h", "ch_1h_frac", "ch_6h_frac", "duration_days", "sync_iqr_h",
                    "n_fwd_edges", "fwd_edges_per_msg", "fwd_depth", "fwd_width", "homogeneity", "max_jaccard", "n_communities", "share_in_network"]


def components(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Зв'язні компоненти графа на n вузлах за ребрами (i, j); мітка компоненти для кожного вузла (ізольовані вузли теж отримують власну мітку)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n, n))
    return connected_components(m, directed=False)[1]


def relabel_min_size(labels: np.ndarray, min_size: int) -> np.ndarray:
    """Кластери менші за min_size (і шум -1) отримують -1, решта перенумеровані 0..K-1."""
    out = np.full(len(labels), -1, dtype=np.int64)
    ok = labels >= 0
    vals, counts = np.unique(labels[ok], return_counts=True)
    keep = vals[counts >= min_size]
    mp = {int(v): k for k, v in enumerate(keep)}
    idx = np.flatnonzero(ok)
    out[idx] = [mp.get(int(v), -1) for v in labels[idx]]
    return out


def _fwd_shape(src: np.ndarray, dst: np.ndarray) -> tuple[int, int]:
    """Глибина (найдовший шлях за форвардами всередині кластера, у ребрах) і ширина (найбільше число пересилань одного повідомлення)."""
    if len(src) == 0:
        return 0, 0
    import networkx as nx

    g = nx.DiGraph(list(zip(src.tolist(), dst.tolist())))
    width = max(d for _, d in g.out_degree())
    if not nx.is_directed_acyclic_graph(g):
        g = nx.condensation(g)
    return int(nx.dag_longest_path_length(g)), int(width)


def cluster_features(labels: np.ndarray, hours: np.ndarray, channel: np.ndarray, emb: np.ndarray, fwd_src: np.ndarray, fwd_dst: np.ndarray,
                     community: dict | None = None) -> pd.DataFrame:
    """labels: кластер повідомлення (-1 поза кластерами); hours: час у годинах (float); channel: channel_id; emb: нормовані ембединги (n, d);
    fwd_src, fwd_dst: індекси повідомлень у форвард-ребрах; community: channel_id -> спільнота Leiden S3 (канали поза мережею відсутні)."""
    n = len(labels)
    df = pd.DataFrame({"c": labels, "h": hours, "ch": channel, "i": np.arange(n)})
    df = df[df["c"] >= 0]
    fe = pd.DataFrame({"src": fwd_src, "dst": fwd_dst})
    fe["cs"], fe["cd"] = labels[fe["src"].to_numpy()], labels[fe["dst"].to_numpy()]
    fe = fe[(fe["cs"] >= 0) & (fe["cs"] == fe["cd"])]
    fe_by = {c: g for c, g in fe.groupby("cs")}
    rows, chsets = [], {}
    for c, g in df.groupby("c"):
        h = g["h"].to_numpy()
        t0 = h.min()
        first = g.assign(dt=h - t0)
        ch_counts = g["ch"].value_counts()
        e = fe_by.get(c)
        depth, width = _fwd_shape(e["src"].to_numpy(), e["dst"].to_numpy()) if e is not None else (0, 0)
        x = emb[g["i"].to_numpy()]
        cen = x.mean(axis=0)
        cen /= max(np.linalg.norm(cen), 1e-12)
        chans = set(g["ch"].unique().tolist())
        chsets[c] = chans
        in_net = [community[k] for k in chans if community is not None and k in community]
        rows.append({"cluster": c, "size": len(g), "n_channels": len(chans), "top_channel_share": float(ch_counts.iloc[0] / len(g)),
                     "ch_1h": int(first.loc[first["dt"] <= 1.0, "ch"].nunique()), "ch_6h": int(first.loc[first["dt"] <= 6.0, "ch"].nunique()),
                     "duration_days": float((h.max() - t0) / 24.0), "sync_iqr_h": float(np.subtract(*np.percentile(h, [75, 25]))),
                     "n_fwd_edges": int(len(e)) if e is not None else 0, "fwd_depth": depth, "fwd_width": width,
                     "homogeneity": float((x @ cen).mean()), "n_communities": int(len(set(in_net))),
                     "share_in_network": float(len(in_net) / len(chans)), "dominant_channel": int(ch_counts.index[0])})
    out = pd.DataFrame(rows).set_index("cluster")
    out["ch_1h_frac"] = out["ch_1h"] / out["n_channels"]
    out["ch_6h_frac"] = out["ch_6h"] / out["n_channels"]
    out["fwd_edges_per_msg"] = out["n_fwd_edges"] / out["size"]
    out["max_jaccard"] = max_jaccard(chsets, list(out.index))
    return out


def max_jaccard(chsets: dict, order: list) -> np.ndarray:
    """Для кожного кластера найбільший коефіцієнт Жаккара його набору каналів з набором іншого кластера (повторюваний склад)."""
    from scipy.sparse import csr_matrix

    allch = sorted({c for s in chsets.values() for c in s})
    pos = {c: k for k, c in enumerate(allch)}
    r, cidx = [], []
    for k, c in enumerate(order):
        for ch in chsets[c]:
            r.append(k)
            cidx.append(pos[ch])
    m = csr_matrix((np.ones(len(r), dtype=np.float32), (r, cidx)), shape=(len(order), len(allch)))
    inter = (m @ m.T).toarray()
    sz = np.asarray(m.sum(axis=1)).ravel()
    jac = inter / (sz[:, None] + sz[None, :] - inter)
    np.fill_diagonal(jac, 0.0)
    return jac.max(axis=1) if len(order) > 1 else np.zeros(len(order))


def cluster_labels(labels: np.ndarray, weak_narrative: np.ndarray, labeled: np.ndarray, min_labeled: int = 5, thr: float = 0.5) -> pd.DataFrame:
    """Мітка кластера: частка наративних слабких міток серед розмічених членів. Повертає таблицю (cluster, n_labeled, narr_share, label), label NaN, якщо розмічених менше min_labeled."""
    df = pd.DataFrame({"c": labels, "lab": labeled.astype(bool), "nar": weak_narrative.astype(bool)})
    df = df[(df["c"] >= 0)]
    g = df[df["lab"]].groupby("c")["nar"].agg(n_labeled="size", narr_share="mean")
    allc = pd.Index(sorted(df["c"].unique()), name="c")
    g = g.reindex(allc)
    g["n_labeled"] = g["n_labeled"].fillna(0).astype(int)
    g["label"] = np.where(g["n_labeled"] >= min_labeled, (g["narr_share"] >= thr).astype(float), np.nan)
    g.index.name = "cluster"
    return g
