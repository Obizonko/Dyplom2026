"""S9: гейтований гібрид тексту і графа (план S9, преєстрація розділ 7).

t = проєкція ембединга bge-m3 повідомлення; g = вихід GNN (2 шари, ті самі архітектури, що в S8: GraphSAGE, R-GCN, HGT) для того самого вузла.
Гейт: α = σ(W [t; g] + b) (одне число на повідомлення), z = α t + (1 − α) g, далі dropout і лінійна голова на 2 класи.
Modality dropout: у навчанні кожну модальність незалежно обнуляємо з імовірністю p (0,2); якщо обнулилися обидві, лишаємо обидві.
Режими: gate (гейт), concat (z = ReLU(W [t; g]), конкатенація замість гейта), text (лише t), graph (лише g, тобто S8).
Stacking: логістична регресія на логітах окремо навчених text і graph, підібрана на валідації (`stack_fit_predict`).
Навчання, ранні зупинки, ваги пулу і валідація такі самі, як у `gnn.train_gnn` (преєстрація 11.1): втрата sum(w * CE) / sum(w) у партії, без балансування класів,
вибір епохи за зваженим валідаційним macro-F1 слабких міток. Золоті мітки тут не з'являються.
"""
from __future__ import annotations

import time

import numpy as np

from narr.evaluate import weighted_macro_f1
from narr.gnn import make_model


def make_fusion(emb_dim: int, in_msg: int, in_chan: int, hidden: int = 128, dropout: float = 0.3, mode: str = "gate", p_mod: float = 0.2,
                msg_relations=("sem",), arch: str = "sage", metadata=None):
    import torch
    from torch import nn

    class Fusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode, self.p_mod = mode, p_mod
            self.gnn = make_model(in_msg, in_chan, hidden, dropout, 0.0, msg_relations, arch, metadata)
            self.gnn.out = nn.Identity()  # вихід GNN це вектор g розмірності hidden
            self.proj = nn.Sequential(nn.Linear(emb_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
            self.gate = nn.Linear(2 * hidden, 1)
            self.mix = nn.Linear(2 * hidden, hidden)
            self.dp = nn.Dropout(dropout)
            self.cls = nn.Linear(hidden, 2)

        def modality_mask(self, n: int, device):
            keep_t = (torch.rand(n, 1, device=device) >= self.p_mod).float()
            keep_g = (torch.rand(n, 1, device=device) >= self.p_mod).float()
            both_off = (keep_t + keep_g) == 0
            return torch.where(both_off, torch.ones_like(keep_t), keep_t), torch.where(both_off, torch.ones_like(keep_g), keep_g)

        def forward(self, x_dict, ei_dict, emb_target, n_target: int):
            """Повертає (логіти (n_target, 2), α (n_target,) або None)."""
            t = self.proj(emb_target)
            g = self.gnn(x_dict, ei_dict)[:n_target] if self.mode != "text" else None
            if self.mode == "text":
                z, alpha = t, None
            elif self.mode == "graph":
                z, alpha = g, None
            else:
                if self.training and self.p_mod > 0:
                    mt, mg = self.modality_mask(t.shape[0], t.device)
                    t, g = t * mt, g * mg
                if self.mode == "gate":
                    a = torch.sigmoid(self.gate(torch.cat([t, g], dim=1)))
                    z, alpha = a * t + (1 - a) * g, a.squeeze(1)
                else:
                    z, alpha = torch.relu(self.mix(torch.cat([t, g], dim=1))), None
            return self.cls(self.dp(z)), alpha

    return Fusion()


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def stack_fit_predict(valid_cols: list[np.ndarray], y_valid: np.ndarray, w_valid: np.ndarray, test_cols: list[np.ndarray]) -> np.ndarray:
    """Stacking: логістична регресія (без балансування класів, з вагами валідації) на логітах базових моделей, підібрана на валідаційній частині пулу."""
    from sklearn.linear_model import LogisticRegression

    Xv, Xt = np.column_stack([logit(c) for c in valid_cols]), np.column_stack([logit(c) for c in test_cols])
    lr = LogisticRegression(C=1.0, class_weight=None, max_iter=1000)
    lr.fit(Xv, np.asarray(y_valid).astype(int), sample_weight=np.asarray(w_valid, dtype=float))
    return lr.predict_proba(Xt)[:, 1]


def _batches_text(idx: np.ndarray, batch_size: int, rng: np.random.Generator, shuffle: bool):
    order = rng.permutation(len(idx)) if shuffle else np.arange(len(idx))
    for s in range(0, len(idx), batch_size):
        yield idx[order[s:s + batch_size]]


def train_fusion(data, emb: np.ndarray, y_all: np.ndarray, train_idx: np.ndarray, valid_idx: np.ndarray, eval_idx: dict[str, np.ndarray], *, seed: int,
                 mode: str = "gate", arch: str = "sage", epochs: int = 12, hidden: int = 128, lr: float = 2e-3, batch_size: int = 512, num_neighbors=(15, 10),
                 patience: int = 4, p_mod: float = 0.2, device: str | None = None, log=print, w_all: np.ndarray | None = None) -> dict:
    """Навчання з вибором епохи за (зваженим) валідаційним macro-F1. emb: ембединги bge-m3 усіх вузлів msg (одиничні вектори), тримаються на GPU в fp16.
    Повертає {"valid_macro_f1", "epoch", "probs": {назва: (ids, p)}, "alpha": {назва: (ids, α)} (для режиму gate), "history"}; ids відсортовані.
    Режим text не використовує граф (data може бути None)."""
    import torch
    from torch_geometric.loader import NeighborLoader

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    y_t = torch.as_tensor(y_all, dtype=torch.long)
    E_dev = torch.as_tensor(np.asarray(emb, dtype=np.float16 if dev.type == "cuda" else np.float32)).to(dev)
    scale = float(np.sqrt(emb.shape[1]))  # одиничні вектори -> одиниця на координату, як у gnn.build_graph
    weighted = w_all is not None
    w_t = torch.as_tensor(np.asarray(w_all, dtype=np.float32)) if weighted else None
    wc = None
    if not weighted:
        n1 = max(int(y_all[train_idx].sum()), 1)
        n0 = max(int(len(train_idx) - n1), 1)
        wc = torch.as_tensor(np.array([len(train_idx) / (2 * n0), len(train_idx) / (2 * n1)], dtype=np.float32), device=dev)

    if mode == "text":
        model = make_fusion(emb.shape[1], 1, 1, hidden, mode=mode, p_mod=0.0, arch=arch).to(dev)
        in_msg = None
    else:
        msg_rel = [et[1] for et in data.edge_types if et[0] == "msg" and et[2] == "msg"]
        model = make_fusion(emb.shape[1], data["msg"].x.shape[1], data["chan"].x.shape[1], hidden, mode=mode, p_mod=p_mod, msg_relations=msg_rel, arch=arch,
                            metadata=data.metadata()).to(dev)
        data["msg"].y = y_t
        mk = lambda idx, shuffle: NeighborLoader(data, num_neighbors=list(num_neighbors), input_nodes=("msg", torch.as_tensor(idx)), batch_size=batch_size,
                                                 shuffle=shuffle, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    def run_batches(idx, shuffle):
        """Ітератор (ids цілей, x_dict, ei_dict, n_target, мітки) для обох режимів."""
        if mode == "text":
            for b in _batches_text(idx, batch_size, rng, shuffle):
                yield b, None, None, len(b), y_t[b]
        else:
            for b in mk(idx, shuffle):
                n = b["msg"].batch_size
                yield b["msg"].n_id[:n].numpy(), b.x_dict, b.edge_index_dict, n, b["msg"].y[:n]

    def predict(idx):
        model.eval()
        ids, ps, als = [], [], []
        with torch.no_grad():
            for tid, xd, ed, n, _ in run_batches(idx, False):
                if xd is not None:
                    xd, ed = {k: v.to(dev) for k, v in xd.items()}, {k: v.to(dev) for k, v in ed.items()}
                logits, a = model(xd, ed, E_dev[torch.as_tensor(tid, device=dev)].float() * scale, n)
                ps.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
                ids.append(np.asarray(tid))
                if a is not None:
                    als.append(a.float().cpu().numpy())
        ids, ps = np.concatenate(ids), np.concatenate(ps)
        o = np.argsort(ids)
        return ids[o], ps[o], (np.concatenate(als)[o] if als else None)

    best = {"valid_macro_f1": -1.0, "epoch": -1, "probs": {}, "alpha": {}}
    hist, bad = [], 0
    for ep in range(1, epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for tid, xd, ed, n, yb in run_batches(train_idx, True):
            if xd is not None:
                xd, ed = {k: v.to(dev) for k, v in xd.items()}, {k: v.to(dev) for k, v in ed.items()}
            opt.zero_grad(set_to_none=True)
            logits, _ = model(xd, ed, E_dev[torch.as_tensor(tid, device=dev)].float() * scale, n)
            yb = yb.to(dev)
            if weighted:
                wb = w_t[torch.as_tensor(tid)].to(dev)
                loss = (torch.nn.functional.cross_entropy(logits, yb, reduction="none") * wb).sum() / wb.sum().clamp_min(1e-12)
            else:
                loss = torch.nn.functional.cross_entropy(logits, yb, weight=wc)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        ids, pv, _ = predict(valid_idx)
        f1 = weighted_macro_f1(y_all[ids], pv, None if not weighted else np.asarray(w_all)[ids])
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "valid_macro_f1": float(f1), "seconds": round(time.time() - t0, 1)})
        log(f"    епоха {ep}: втрата {hist[-1]['train_loss']:.4f}, valid macro-F1 {f1:.4f}, {hist[-1]['seconds']} с")
        if f1 > best["valid_macro_f1"]:
            probs, alpha = {}, {}
            for k, v in eval_idx.items():
                i2, p2, a2 = predict(v)
                probs[k] = (i2, p2)
                if a2 is not None:
                    alpha[k] = (i2, a2)
            best = {"valid_macro_f1": float(f1), "epoch": ep, "probs": probs, "alpha": alpha}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    del model, opt, E_dev
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {**best, "history": hist}
