"""Exact (reduced) decision diagrams for binary strategy sets
X = {x in {0,1}^m : A x <= b}  (the DP state graph of the knapsack recursion).

conv(X) is the projection of the unit s-t flow polytope of the DD
(x_j = flow on 1-arcs of layer j), so a DD gives a *compact, exact*
extended formulation of conv(X) -- no cutting planes needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEG = -np.inf


@dataclass
class DD:
    m: int
    n_nodes: int
    root: int
    sink: int
    tail: np.ndarray    # (n_arcs,)
    head: np.ndarray
    layer: np.ndarray   # item index of the arc
    label: np.ndarray   # 0/1

    @property
    def n_arcs(self):
        return len(self.tail)

    def one_arc_matrix(self):
        """T (m x n_arcs) with x = T y."""
        T = np.zeros((self.m, self.n_arcs))
        idx = np.where(self.label == 1)[0]
        T[self.layer[idx], idx] = 1.0
        return T

    def incidence(self):
        """Node-arc incidence N (n_nodes x n_arcs): +1 at tail, -1 at head, so
        a unit root->sink flow satisfies N y = e_root - e_sink."""
        N = np.zeros((self.n_nodes, self.n_arcs))
        N[self.tail, np.arange(self.n_arcs)] = 1.0
        N[self.head, np.arange(self.n_arcs)] = -1.0
        return N

    def decompose(self, y, tol=1e-10):
        """Path decomposition of a flow: list of (prob, x)."""
        y = np.array(y, float)
        out_arcs = [[] for _ in range(self.n_nodes)]
        for a in range(self.n_arcs):
            out_arcs[self.tail[a]].append(a)
        paths = []
        total = sum(y[a] for a in out_arcs[self.root])
        while total > tol:
            v, arcs = self.root, []
            while v != self.sink:
                a = max(out_arcs[v], key=lambda e: y[e])
                arcs.append(a); v = self.head[a]
            f = min(y[a] for a in arcs)
            if f <= tol:
                break
            x = np.zeros(self.m)
            for a in arcs:
                y[a] -= f
                if self.label[a] == 1:
                    x[self.layer[a]] = 1.0
            paths.append((f, x))
            total -= f
        s = sum(f for f, _ in paths)
        return [(f / s, x) for f, x in paths]


def build_dd(A, b, width=None, order=None, fixed=None):
    """Top-down DP with state canonicalisation, then bottom-up reduction.
    width=None: exact DD.  width=W: *relaxed* DD -- when a layer has more
    than W states, contiguous groups (sorted by state) are merged into their
    component-wise minimum (the most permissive state), so every feasible
    path survives and some infeasible ones may be added: an outer
    approximation of X whose flow polytope contains conv(X)."""
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    r, m = A.shape
    # order: item processed at layer j is order[j] (arcs keep the ORIGINAL item index in
    # `layer`, so T, decompose, etc. are unchanged).  fixed: {item: 0/1} -> single forced arc.
    order = np.arange(m) if order is None else np.asarray(order, int)
    fixed = fixed or {}
    A = A[:, order]
    labels = [(fixed[int(order[j])],) if int(order[j]) in fixed else (0, 1) for j in range(m)]
    neg_rem = np.zeros((m + 1, r))   # min possible remaining contribution
    pos_rem = np.zeros((m + 1, r))   # max possible remaining contribution
    for j in range(m - 1, -1, -1):
        if len(labels[j]) == 1:                       # forced arc: its contribution is known
            lo = hi = labels[j][0] * A[:, j]
        else:
            lo, hi = np.minimum(A[:, j], 0), np.maximum(A[:, j], 0)
        neg_rem[j] = neg_rem[j + 1] + lo
        pos_rem[j] = pos_rem[j + 1] + hi

    def canon(s, j):
        s = np.array(s, float)
        if np.any(s + neg_rem[j] > b + 1e-9):
            return None                      # no feasible completion
        s[s + pos_rem[j] <= b + 1e-9] = NEG  # constraint can no longer bind
        return tuple(s)

    layers = [{canon(np.zeros(r), 0): 0}]
    edges = []   # per layer: list of (from_state, to_state, label)
    for j in range(m):
        nxt, E = {}, []
        for s in layers[j]:
            for lab in labels[j]:
                t = np.array(s) + (A[:, j] if lab else 0)
                t = canon(t, j + 1)
                if t is None:
                    continue
                if t not in nxt:
                    nxt[t] = len(nxt)
                E.append((s, t, lab))
        if width is not None and len(nxt) > width:
            states = sorted(nxt, key=lambda t: tuple(-1e300 if v == NEG else v for v in t))
            groups = np.array_split(np.arange(len(states)), width)
            rep = {}
            for grp in groups:
                arr = np.array([states[i] for i in grp], float)
                r_ = tuple(arr.min(axis=0))
                for i in grp:
                    rep[states[i]] = r_
            E = [(s_, rep[t], lab) for s_, t, lab in E]
            nxt = {}
            for v in rep.values():
                if v not in nxt:
                    nxt[v] = len(nxt)
        layers.append(nxt)
        edges.append(E)
    # bottom-up reduction: node id = canonical signature of its children
    sig_id = {}
    node_of = [dict() for _ in range(m + 1)]
    for s in layers[m]:
        node_of[m][s] = 0          # single sink
    sig_id[("sink",)] = 0
    children = [dict() for _ in range(m)]
    for j in range(m):
        for s, t, lab in edges[j]:
            children[j].setdefault(s, [None, None])[lab] = t
    for j in range(m - 1, -1, -1):
        for s, (c0, c1) in children[j].items():
            # with several rows a state can pass every row's completion test separately
            # and still have no feasible completion: such dead ends get no node
            k0 = node_of[j + 1].get(c0) if c0 is not None else None
            k1 = node_of[j + 1].get(c1) if c1 is not None else None
            if k0 is None and k1 is None:
                continue
            sig = (j, k0, k1)
            if sig not in sig_id:
                sig_id[sig] = len(sig_id)
            node_of[j][s] = sig_id[sig]
    # arcs of the reduced DD (dedupe merged nodes)
    tail, head, lay, lab = [], [], [], []
    seen = set()
    for sig, nid in sig_id.items():
        if sig[0] == "sink":
            continue
        j, k0, k1 = sig
        for l, k in ((0, k0), (1, k1)):
            if k is not None and (nid, l) not in seen:
                seen.add((nid, l))
                tail.append(nid); head.append(k); lay.append(j); lab.append(l)
    if next(iter(layers[0])) not in node_of[0]:
        raise ValueError("empty strategy set")
    root = node_of[0][next(iter(layers[0]))]
    return DD(m, len(sig_id), root, 0, np.array(tail), np.array(head),
              order[np.array(lay, int)], np.array(lab))
