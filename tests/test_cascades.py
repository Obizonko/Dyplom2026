import numpy as np
import pytest

from narr import cascades as cs


def test_components_and_relabel_min_size():
    lab = cs.components(7, np.array([0, 1, 4]), np.array([1, 2, 5]))
    assert lab[0] == lab[1] == lab[2] and lab[4] == lab[5] and len(set(lab)) == 4
    out = cs.relabel_min_size(lab, 3)
    assert (out[[0, 1, 2]] == 0).all() and (out[[3, 4, 5, 6]] == -1).all()


def make_case():
    # кластер 0: 4 повідомлення в 3 каналах, швидке поширення; кластер 1: 3 повідомлення в одному каналі протягом тижня
    labels = np.array([0, 0, 0, 0, 1, 1, 1, -1])
    hours = np.array([0.0, 0.5, 2.0, 30.0, 0.0, 70.0, 150.0, 5.0])
    channel = np.array([1, 2, 3, 1, 9, 9, 9, 1])
    emb = np.eye(8, dtype=np.float32)[:, :4] + 0.0
    emb = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)
    fs, fd = np.array([0, 1, 4]), np.array([1, 2, 7])  # 0->1->2 у кластері 0; 4->7 перетинає межу кластера і не рахується
    return labels, hours, channel, emb, fs, fd


def test_cluster_features_values():
    labels, hours, channel, emb, fs, fd = make_case()
    f = cs.cluster_features(labels, hours, channel, emb, fs, fd, community={1: 0, 2: 0, 3: 1})
    a, b = f.loc[0], f.loc[1]
    assert a["size"] == 4 and a["n_channels"] == 3 and a["ch_1h"] == 2 and a["ch_6h"] == 3
    assert a["n_fwd_edges"] == 2 and a["fwd_depth"] == 2 and a["fwd_width"] == 1 and a["n_communities"] == 2 and a["share_in_network"] == 1.0
    assert b["n_channels"] == 1 and b["n_fwd_edges"] == 0 and b["fwd_depth"] == 0 and b["share_in_network"] == 0.0
    assert b["homogeneity"] == pytest.approx(1.0) and a["homogeneity"] < 1.0
    assert b["duration_days"] == pytest.approx(150 / 24) and a["sync_iqr_h"] < b["sync_iqr_h"]
    assert a["max_jaccard"] == 0.0 == b["max_jaccard"]  # набори каналів не перетинаються
    assert set(cs.CASCADE_FEATURES) <= set(f.columns)


def test_max_jaccard_overlap():
    j = cs.max_jaccard({0: {1, 2, 3}, 1: {2, 3, 4}, 2: {9}}, [0, 1, 2])
    assert j[0] == pytest.approx(2 / 4) and j[1] == pytest.approx(2 / 4) and j[2] == 0.0


def test_cluster_labels_threshold_and_min_labeled():
    labels = np.array([0] * 6 + [1] * 6 + [2] * 3)
    labeled = np.array([True] * 6 + [True] * 6 + [True] * 3)
    narr = np.array([1, 1, 1, 0, 0, 0] + [1, 0, 0, 0, 0, 0] + [1, 1, 1])
    t = cs.cluster_labels(labels, narr, labeled, min_labeled=5, thr=0.5)
    assert t.loc[0, "label"] == 1.0 and t.loc[1, "label"] == 0.0 and np.isnan(t.loc[2, "label"])
