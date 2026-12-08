import numpy as np
import pandas as pd
import pytest

from narr import fusion


def tiny_graph(n=160, d=16, seed=0):
    from narr import gnn

    rng = np.random.default_rng(seed)
    y = (np.arange(n) % 2).astype(np.int64)
    emb = rng.normal(size=(n, d)).astype(np.float32)
    emb[:, 0] += 3.0 * (2 * y - 1)  # текстовий сигнал
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ch = rng.integers(0, 4, n)
    i = rng.integers(0, n, 300)
    j = rng.integers(0, n, 300)
    pairs = pd.DataFrame({"i": i[i != j], "j": j[i != j]})
    chan_ids = np.arange(4)
    cf = rng.normal(size=(4, 3)).astype(np.float32)
    return gnn.build_graph(emb, ch, pairs, chan_ids, cf, text=True), emb, y


def test_stack_fit_predict_uses_informative_column():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = np.clip(0.5 + 0.4 * (2 * y - 1) + rng.normal(0, 0.05, 400), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, 400)
    w = np.ones(400)
    p = fusion.stack_fit_predict([good, noise], y, w, [good, noise])
    assert ((p >= 0) & (p <= 1)).all()
    assert ((p >= 0.5) == (y == 1)).mean() > 0.95


def test_logit_is_clipped_and_finite():
    out = fusion.logit(np.array([0.0, 1.0, 0.5]))
    assert np.isfinite(out).all() and out[2] == pytest.approx(0.0)


def test_gate_alpha_in_unit_interval_and_concat_has_none():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    data, emb, y = tiny_graph()
    msg_rel = [et[1] for et in data.edge_types if et[0] == "msg" and et[2] == "msg"]
    for mode, has_alpha in (("gate", True), ("concat", False), ("graph", False)):
        m = fusion.make_fusion(emb.shape[1], data["msg"].x.shape[1], data["chan"].x.shape[1], 16, mode=mode, msg_relations=msg_rel, metadata=data.metadata())
        m.eval()
        n = 20
        logits, a = m(data.x_dict, data.edge_index_dict, torch.as_tensor(emb[:n]), n)
        assert logits.shape == (n, 2)
        assert (a is not None) == has_alpha
        if has_alpha:
            assert a.shape == (n,) and bool(((a > 0) & (a < 1)).all())


def test_modality_mask_never_drops_both_and_only_in_training():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    m = fusion.make_fusion(8, 1, 1, 8, mode="gate", p_mod=0.5)
    mt, mg = m.modality_mask(5000, torch.device("cpu"))
    assert float(((mt + mg) == 0).sum()) == 0
    assert 0.2 < float(1 - mt.mean()) < 0.45  # около p, зменшене на випадки «обидві вимкнено»


def test_text_mode_learns_tiny_problem():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    _, emb, y = tiny_graph()
    idx = np.arange(len(y))
    r = fusion.train_fusion(None, emb, y, idx, idx, {"test": idx}, seed=0, mode="text", epochs=40, hidden=16, batch_size=32, patience=40, device="cpu", log=lambda *_: None)
    assert r["history"][-1]["train_loss"] < r["history"][0]["train_loss"]
    assert r["valid_macro_f1"] > 0.9
    ids, p = r["probs"]["test"]
    assert (ids == np.sort(ids)).all() and len(p) == len(y)


def test_gate_mode_trains_and_returns_alpha_for_every_test_node():
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    data, emb, y = tiny_graph()
    idx = np.arange(len(y))
    w = np.ones(len(y), dtype=np.float32)
    r = fusion.train_fusion(data, emb, y, idx[:120], idx[120:], {"test": idx[120:]}, seed=0, mode="gate", epochs=15, hidden=16, batch_size=40, patience=15,
                            device="cpu", log=lambda *_: None, w_all=w)
    ids, a = r["alpha"]["test"]
    assert len(a) == 40 and ((a > 0) & (a < 1)).all()
    assert r["history"][-1]["train_loss"] < r["history"][0]["train_loss"]
