"""GNN correction model on the circuit DAG (KD-05) and the same architecture as a graph-free MLP.

Architecture:

1. **Node encoder** — gate features (``graph.NODE_FEATURES``) → hidden vector.
2. **Message passing** (``layers`` layers) — each node averages over its predecessor
   and successor gates on its wires with separate weights; residual connection + LayerNorm.
3. **Pooling** — node mean per qubit wire; mean and max over the whole graph.
4. **Output scorer** — for each candidate bitstring: output features, run features, the
   graph vector and the bit=1 / bit=0 means of the measured wires' vectors → MLP →
   log-ratio correction.

The predicted distribution is built over the candidate set as
``softmax(log(prior + a) + correction)``; the loss is on the distribution (KL, TVD or
both). The last layer is zero-initialised, so training starts from the prior. The prior
is ``readout_fix`` (analytic correction) or ``gbm``; with the latter the network learns
only what the GBM missed (hybrid). The GBM prior on the training set comes from inner
cross-validation (per device, out-of-fold), so the network does not get used to the
GBM's optimistic predictions on its own training data.

With ``use_graph=False`` steps 1–3 are skipped: the same scorer works on summary
features only (MLP). The difference between GNN and MLP is what circuit structure contributes.
"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from app.ml.features import OUTCOME_FEATURES, RUN_FEATURES, RunView
from app.ml.graph import NODE_FEATURES, CircuitGraph, build_graph
from quant_core.distributions import Distribution


# --- batched tensors --------------------------------------------------------


@dataclass
class _Batch:
    x: torch.Tensor
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    node_graph: torch.Tensor
    wire_node: torch.Tensor
    wire_index: torch.Tensor  # global wire index
    wire_graph: torch.Tensor
    num_wires: int
    num_graphs: int
    run_x: torch.Tensor        # (graph, run feature)
    out_x: torch.Tensor        # (candidate, output feature)
    out_graph: torch.Tensor    # (candidate,) which graph it belongs to
    bit_row: torch.Tensor      # (candidate×bit pair,) candidate index
    bit_wire: torch.Tensor     # global wire index
    bit_value: torch.Tensor    # 0/1
    log_prior: torch.Tensor    # log(readout_fix + a)
    target: torch.Tensor       # reference normalised over the candidate set


def _collate(items, stats) -> _Batch:
    """items: (view, graph, prior distribution) triples."""
    xs, es, ed, ng, wn, wi, wg, rx, ox, og, br, bw, bv, lp, tg = ([] for _ in range(15))
    node_off = wire_off = row_off = 0
    for gi, (view, graph, prior_dist) in enumerate(items):
        n = len(graph.x)
        xs.append(graph.x)
        es.append(graph.edge_src + node_off)
        ed.append(graph.edge_dst + node_off)
        ng.append(np.full(n, gi))
        wn.append(graph.wire_node + node_off)
        wi.append(graph.wire_index + wire_off)
        wg.append(np.full(graph.num_wires, gi))
        rx.append(view.run_features)
        m = len(view.candidates)
        ox.append(view.outcome_features)
        og.append(np.full(m, gi))
        nbits = view.run.baseline.num_bits
        for r, key in enumerate(view.candidates):
            for c in range(nbits):
                w = graph.clbit_wire[c] if c < len(graph.clbit_wire) else -1
                if w < 0:
                    continue
                br.append(row_off + r)
                bw.append(wire_off + w)
                bv.append(1.0 if key[nbits - 1 - c] == "1" else 0.0)
        a = view.smoothing
        prior = np.log(np.array([prior_dist.get(k) for k in view.candidates]) + a)
        ref = np.array([view.run.reference.get(k) for k in view.candidates]) + 1e-9
        lp.append(prior)
        tg.append(ref / ref.sum())
        node_off += n
        wire_off += graph.num_wires
        row_off += m

    def T(arrs, dtype=torch.float32):
        return torch.as_tensor(np.concatenate(arrs) if arrs else np.zeros(0), dtype=dtype)

    x = (np.concatenate(xs) - stats["node_mean"]) / stats["node_std"]
    run_x = (np.vstack(rx) - stats["run_mean"]) / stats["run_std"]
    out_x = (np.vstack(ox) - stats["out_mean"]) / stats["out_std"]
    return _Batch(
        x=torch.as_tensor(x, dtype=torch.float32),
        edge_src=T(es, torch.long), edge_dst=T(ed, torch.long), node_graph=T(ng, torch.long),
        wire_node=T(wn, torch.long), wire_index=T(wi, torch.long), wire_graph=T(wg, torch.long),
        num_wires=wire_off, num_graphs=len(items),
        run_x=torch.as_tensor(run_x, dtype=torch.float32),
        out_x=torch.as_tensor(out_x, dtype=torch.float32),
        out_graph=T(og, torch.long),
        bit_row=torch.as_tensor(np.array(br, dtype=np.int64)),
        bit_wire=torch.as_tensor(np.array(bw, dtype=np.int64)),
        bit_value=torch.as_tensor(np.array(bv, dtype=np.float32)),
        log_prior=T(lp), target=T(tg),
    )


def _scatter_mean(src: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    out = torch.zeros(size, src.shape[-1], dtype=src.dtype)
    out.index_add_(0, index, src)
    count = torch.zeros(size, dtype=src.dtype).index_add_(0, index, torch.ones(len(index), dtype=src.dtype))
    return out / count.clamp(min=1).unsqueeze(-1)


def _scatter_max(src: torch.Tensor, index: torch.Tensor, size: int) -> torch.Tensor:
    out = torch.full((size, src.shape[-1]), -1e4, dtype=src.dtype)
    out = out.scatter_reduce(0, index.unsqueeze(-1).expand_as(src), src, reduce="amax", include_self=True)
    return torch.where(out < -1e3, torch.zeros_like(out), out)


def _group_log_softmax(logits: torch.Tensor, group: torch.Tensor, size: int) -> torch.Tensor:
    gmax = torch.full((size,), -1e9).scatter_reduce(0, group, logits, reduce="amax", include_self=True)
    shifted = logits - gmax[group]
    denom = torch.zeros(size).index_add_(0, group, shifted.exp())
    return shifted - denom.log()[group]


# --- model ------------------------------------------------------------------


class _MessageLayer(nn.Module):
    def __init__(self, h: int, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.self_lin = nn.Linear(h, h)
        self.fwd = nn.Linear(h, h, bias=False)   # from predecessors
        self.bwd = nn.Linear(h, h, bias=False)   # from successors
        self.norm = nn.LayerNorm(h)

    def forward(self, h, src, dst):
        n = h.shape[0]
        from_pred = _scatter_mean(h[src], dst, n)
        from_succ = _scatter_mean(h[dst], src, n)
        return self.norm(h + self.drop(torch.relu(self.self_lin(h) + self.fwd(from_pred) + self.bwd(from_succ))))


class CircuitNet(nn.Module):
    def __init__(self, hidden: int = 64, layers: int = 4, use_graph: bool = True, dropout: float = 0.1):
        super().__init__()
        self.use_graph = use_graph
        h = hidden
        self.run_enc = nn.Sequential(nn.Linear(len(RUN_FEATURES), h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        graph_dim = 0
        if use_graph:
            self.node_enc = nn.Sequential(nn.Linear(len(NODE_FEATURES), h), nn.ReLU(), nn.Linear(h, h))
            self.layers = nn.ModuleList(_MessageLayer(h, dropout) for _ in range(layers))
            graph_dim = 4 * h  # graf ortalama + maksimum + bit=1 telleri + bit=0 telleri
        self.scorer = nn.Sequential(
            nn.Linear(len(OUTCOME_FEATURES) + h + graph_dim, h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h, h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h, 1),
        )
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, b: _Batch) -> torch.Tensor:
        """Log-probability per candidate (normalised within each graph)."""
        parts = [b.out_x, self.run_enc(b.run_x)[b.out_graph]]
        if self.use_graph:
            h = self.node_enc(b.x)
            for layer in self.layers:
                h = layer(h, b.edge_src, b.edge_dst)
            g_mean = _scatter_mean(h, b.node_graph, b.num_graphs)
            g_max = _scatter_max(h, b.node_graph, b.num_graphs)
            wire = _scatter_mean(h[b.wire_node], b.wire_index, b.num_wires)
            rows = len(b.out_x)
            w = wire[b.bit_wire]
            ones = _scatter_mean(w * b.bit_value.unsqueeze(-1), b.bit_row, rows)
            zeros = _scatter_mean(w * (1 - b.bit_value).unsqueeze(-1), b.bit_row, rows)
            parts += [g_mean[b.out_graph], g_max[b.out_graph], ones, zeros]
        correction = self.scorer(torch.cat(parts, dim=-1)).squeeze(-1)
        return _group_log_softmax(b.log_prior + correction, b.out_graph, b.num_graphs)


def _loss(log_p: torch.Tensor, b: _Batch, kind: str = "kl") -> torch.Tensor:
    """``kl``: KL(reference ‖ prediction); ``tvd``: ½Σ|p − q| (same as the evaluation metric);
    ``mix``: the sum of both."""
    t = b.target
    out = 0.0
    if kind in ("kl", "mix"):
        per_row = t * (t.log() - log_p)
        out = out + torch.zeros(b.num_graphs).index_add_(0, b.out_graph, per_row).mean()
    if kind in ("tvd", "mix"):
        per_row = 0.5 * (log_p.exp() - t).abs()
        out = out + torch.zeros(b.num_graphs).index_add_(0, b.out_graph, per_row).mean()
    return out


# --- training interface (same as CorrectionModel) --------------------------


@dataclass
class NeuralCorrectionModel:
    use_graph: bool = True
    seed: int = 0
    hidden: int = 64
    layers: int = 4
    epochs: int = 100
    batch_size: int = 32
    lr: float = 2e-3
    weight_decay: float = 1e-3
    dropout: float = 0.1
    patience: int = 15
    loss: str = "mix"
    prior: str = "readout_fix"  # ya da "gbm" (hibrit)
    inner_folds: int = 4
    val_fraction: float = 0.15
    history: list = field(default_factory=list)

    def _graphs(self, views):
        if self.use_graph:
            return [build_graph(v) for v in views]
        empty = CircuitGraph(
            x=np.zeros((0, len(NODE_FEATURES)), np.float32), edge_src=np.zeros(0, np.int64),
            edge_dst=np.zeros(0, np.int64), wire_node=np.zeros(0, np.int64), wire_index=np.zeros(0, np.int64),
            num_wires=0, clbit_wire=np.zeros(0, np.int64),
        )
        return [empty] * len(views)

    def _fit_stats(self, views, graphs):
        def ms(a):
            return a.mean(0), np.where(a.std(0) > 1e-8, a.std(0), 1.0)

        nodes = np.concatenate([g.x for g in graphs]) if any(len(g.x) for g in graphs) else np.zeros((1, len(NODE_FEATURES)))
        self.stats_ = {}
        self.stats_["node_mean"], self.stats_["node_std"] = ms(nodes)
        self.stats_["run_mean"], self.stats_["run_std"] = ms(np.vstack([v.run_features for v in views]))
        self.stats_["out_mean"], self.stats_["out_std"] = ms(np.vstack([v.outcome_features for v in views]))

    def _batches(self, items, shuffle, rng):
        order = list(range(len(items)))
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order), self.batch_size):
            yield _collate([items[j] for j in order[i : i + self.batch_size]], self.stats_)

    def _oof_gbm_prior(self, views):
        from sklearn.model_selection import GroupKFold

        from app.ml.models import CorrectionModel

        groups = np.array([v.run.device_id for v in views])
        k = min(self.inner_folds, len(set(groups)))
        priors: list = [None] * len(views)
        if k < 2:
            preds = CorrectionModel(seed=self.seed).fit(views).predict(views)
            return preds
        for tr_idx, te_idx in GroupKFold(n_splits=k).split(np.zeros(len(views)), groups=groups):
            model = CorrectionModel(seed=self.seed).fit([views[i] for i in tr_idx])
            for i, p in zip(te_idx, model.predict([views[i] for i in te_idx])):
                priors[i] = p
        return priors

    def _priors(self, views, training: bool):
        if self.prior == "readout_fix":
            return [v.fix for v in views]
        if self.prior != "gbm":
            raise ValueError(f"Bilinmeyen önsel: {self.prior}")
        if training:
            from app.ml.models import CorrectionModel

            self.prior_model_ = CorrectionModel(seed=self.seed).fit(views)
            return self._oof_gbm_prior(views)
        return self.prior_model_.predict(views)

    def fit(self, views: list[RunView]) -> "NeuralCorrectionModel":
        torch.manual_seed(self.seed)
        rng = random.Random(self.seed)
        graphs = self._graphs(views)
        self._fit_stats(views, graphs)
        items = list(zip(views, graphs, self._priors(views, training=True)))

        # Per-circuit validation set for early stopping (no circuit on both sides).
        circuits = sorted({v.run.circuit_id for v in views})
        rng.shuffle(circuits)
        val_c = set(circuits[: max(1, int(len(circuits) * self.val_fraction))]) if len(circuits) > 4 else set()
        train = [it for it in items if it[0].run.circuit_id not in val_c]
        val = [it for it in items if it[0].run.circuit_id in val_c]

        self.net_ = CircuitNet(self.hidden, self.layers, self.use_graph, self.dropout)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best, best_state, bad = float("inf"), copy.deepcopy(self.net_.state_dict()), 0
        val_batches = list(self._batches(val, False, rng)) if val else []
        for epoch in range(self.epochs):
            self.net_.train()
            total = 0.0
            for b in self._batches(train, True, rng):
                opt.zero_grad()
                loss = _loss(self.net_(b), b, self.loss)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                opt.step()
                total += loss.item() * b.num_graphs
            train_loss = total / max(len(train), 1)
            if val_batches:
                self.net_.eval()
                with torch.no_grad():
                    val_loss = sum(float(_loss(self.net_(b), b, "tvd")) * b.num_graphs for b in val_batches) / len(val)
            else:
                val_loss = train_loss
            self.history.append({"epoch": epoch, "train_loss": train_loss, "val_tvd": val_loss})
            if val_loss < best - 1e-5:
                best, best_state, bad = val_loss, copy.deepcopy(self.net_.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        return self

    def predict(self, views: list[RunView]) -> list[Distribution]:
        self.net_.eval()
        items = list(zip(views, self._graphs(views), self._priors(views, training=False)))
        out: list[Distribution] = []
        with torch.no_grad():
            for b in self._batches(items, False, random.Random(0)):
                p = self.net_(b).exp().numpy()
                g = b.out_graph.numpy()
                start = len(out)
                for gi in range(b.num_graphs):
                    view = items[start + gi][0]
                    probs = dict(zip(view.candidates, p[g == gi].tolist()))
                    out.append(Distribution.from_probabilities(probs, view.run.baseline.num_bits, cutoff=1e-7))
        return out
