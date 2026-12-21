# Tests of head-to-head linking of line item fields: fit_model() links different fields by their first units (heads),
# with the other units of a field in a chain hanging off the head, and the pairwise offsets between fields are sampled
# head to head (consecutive and skipped fields). Synthetic problems only.
#
#   python -m pytest sfrd/lineitems/test_field_heads.py

import itertools

import numpy as np
import pytest

from . import optimization
from .optimization import fit_model, fields_after, fields_before, skipped_fields
from .potentials import (BACKGROUND_LABEL, allowed_pairs, background_offset_distributions, field_heads,
                         pairwise_offset_distributions)


def box(label, x, y):
    return {"label": label, "x": x, "y": y, "w": 0.05, "h": 0.01}


# --- training samples ------------------------------------------------------------------------------------------------

def test_field_heads():
    item = [box("A", 0, 0), box("A", 0.1, 0), box("B", 0.3, 0), box("C", 0.5, 0), box("C", 0.5, 0.02)]
    assert field_heads(item) == [0, 2, 3]
    assert field_heads([]) == []


def test_between_field_samples_are_head_to_head():
    # A has three units, B one, C two. Between fields only the heads (A1, B1, C1) are used, also for the skip A -> C
    a1, a2, a3 = box("A", 0.10, 0.20), box("A", 0.20, 0.20), box("A", 0.10, 0.22)
    b1 = box("B", 0.50, 0.20)
    c1, c2 = box("C", 0.70, 0.20), box("C", 0.70, 0.22)
    item = [a1, a2, a3, b1, c1, c2]
    # one sample per pair: with a negligible mean prior the predictive location is the sample itself
    dists = pairwise_offset_distributions([item])
    assert np.allclose(dists[("A", "B")].mu, [0.40, 0.0])
    assert np.allclose(dists[("A", "C")].mu, [0.60, 0.0])
    assert np.allclose(dists[("B", "C")].mu, [0.20, 0.0])
    assert allowed_pairs([{"line_items": [item]}]) == {("A", "A"), ("B", "B"), ("C", "C"),
                                                       ("A", "B"), ("A", "C"), ("B", "C")}


def test_self_connection_samples_unchanged():
    # all pairs of units of one field, as before: A1A2, A1A3, A2A3
    a1, a2, a3 = box("A", 0.10, 0.20), box("A", 0.20, 0.20), box("A", 0.10, 0.22)
    many = [[a1, a2, a3, box("B", 0.5, 0.2)]] * 50  # many copies so the sample mean dominates the self prior
    mean = np.mean([[0.10, 0.0], [0.0, 0.02], [-0.10, 0.02]], axis=0)
    assert np.allclose(pairwise_offset_distributions(many)[("A", "A")].mu, mean, atol=2e-3)


def test_null_samples_are_head_to_head():
    # two line items on a page: the null of (A, B) uses only head A of one item to head B of the other
    item1 = [box("A", 0.1, 0.2), box("A", 0.1, 0.3), box("B", 0.5, 0.2)]
    item2 = [box("A", 0.1, 0.5), box("A", 0.1, 0.6), box("B", 0.5, 0.5)]
    page = {"line_items": [item1, item2], "boxes": item1 + item2}
    null = background_offset_distributions([page], prior_weight=1e-6)
    # samples head A of item1 -> head B of item2 (0.4, 0.3) and head A of item2 -> head B of item1 (0.4, -0.3)
    assert np.allclose(null[("A", "B")].mu, [0.4, 0.0], atol=1e-3)


# --- fit_model topology ----------------------------------------------------------------------------------------------

def three_plus_one():
    """Boxes 0, 1, 2: three units of A, box 3: B, box 4: background. Labels A -> B"""
    labels = ["A", "B", BACKGROUND_LABEL]
    n = 5
    U = np.full((n, 3), np.log(0.01))
    U[:3, 0] = U[3, 1] = U[4, 2] = np.log(0.98)
    P = {pair: np.full((n, n), -10.0, np.float32) for pair in [("A", "A"), ("A", "B"), ("B", "B")]}
    P[("A", "A")][0, 1] = P[("A", "A")][1, 2] = 3.0
    # B fits best after the head of A; from the last unit of A it fits badly
    P[("A", "B")][0, 3] = 3.0
    P[("A", "B")][2, 3] = -5.0
    return (U, labels), P


def test_fields_are_linked_head_to_head():
    unary, P = three_plus_one()
    labels, items, value, edges, status = fit_model(unary, P, skip_penalty=5.0, return_edges=True)
    assert labels == ["A", "A", "A", "B", BACKGROUND_LABEL]
    assert items == [[0, 1, 2, 3]]
    assert sorted(edges) == [(0, 1, "A", "A"), (0, 3, "A", "B"), (1, 2, "A", "A")]
    U = unary[0]
    expected = U[[0, 1, 2], 0].sum() + U[3, 1] + U[4, 2] + 0.3 * (3.0 + 3.0 + 3.0)  # no missing fields
    assert value == pytest.approx(expected, abs=1e-6)


def test_tails_never_link_to_another_field():
    # even when only the last unit of A fits B, the edge between the fields must leave from the head
    unary, P = three_plus_one()
    P[("A", "B")][0, 3] = -5.0
    P[("A", "B")][2, 3] = 8.0
    labels, items, value, edges, _ = fit_model(unary, P, skip_penalty=5.0, return_edges=True)
    tails = {q for _, q, a, b in edges if a == b}
    cross = [(p, q) for p, q, a, b in edges if a != b]
    assert cross and not any(p in tails or q in tails for p, q in cross), edges
    # the solver may reorder the A chain (2 -> ... ) only forward in box order, so box 0 is always the head of A
    assert labels[:4] == ["A", "A", "A", "B"] and cross == [(0, 3)]


def solution_value(U, labels, P, edges, unary_weight, pairwise_weight, penalties, pairs):
    """Objective of a labeling given by its edges, from the chain of field heads (independent of the solver)"""
    index = {label: a for a, label in enumerate(labels)}
    n = len(U)
    lab = [None] * n
    for p, q, a, b in edges:
        lab[p], lab[q] = a, b
    value = 0.0
    for p in range(n):
        if lab[p] is None:
            outside = [c for c, label in enumerate(labels) if label not in {x for pr in pairs for x in pr}]
            value += unary_weight * U[p, outside].max()
            lab[p] = labels[outside[int(np.argmax(U[p, outside]))]]
        else:
            value += unary_weight * U[p, index[lab[p]]]
    for p, q, a, b in edges:
        value += pairwise_weight * P[(a, b)][p, q] - skipped_fields(pairs, a, b, penalties)
    self_in = {q for p, q, a, b in edges if a == b}
    cross_in = {q for p, q, a, b in edges if a != b}
    cross_out = {p for p, q, a, b in edges if a != b}
    for p in range(n):
        if lab[p] in {x for pr in pairs for x in pr} and p not in self_in:  # a head
            if p not in cross_in:
                value -= fields_before(pairs, lab[p], penalties)
            if p not in cross_out:
                value -= fields_after(pairs, lab[p], penalties)
    return value


@pytest.mark.parametrize("seed", range(6))
def test_objective_matches_head_chain_costs(seed):
    # the solver's objective (edge refunds of after[a] + before[b]) equals the costs of the chain of field heads
    rng = np.random.default_rng(seed)
    labels = ["A", "B", "C", BACKGROUND_LABEL]
    pairs = [("A", "A"), ("A", "B"), ("A", "C"), ("B", "B"), ("B", "C"), ("C", "C")]
    n = 8
    U = np.log(rng.dirichlet(np.ones(len(labels)), n))
    P = {pair: rng.normal(1, 3, (n, n)).astype(np.float32) for pair in pairs}
    penalties = dict(zip("ABC", rng.uniform(0, 4, 3)))
    _, _, value, edges, status = fit_model((U, labels), P, skip_penalty=penalties, pairwise_weight=1.0,
                                           return_edges=True)
    assert status == "OPTIMAL"
    assert value == pytest.approx(solution_value(U, labels, P, edges, 1.0, 1.0, penalties, set(pairs)), abs=1e-4)
    # structure: at most one incoming edge per box, one outgoing inside a field, cross edges only at heads
    ins = [q for _, q, _, _ in edges]
    assert len(ins) == len(set(ins))
    self_out = [p for p, _, a, b in edges if a == b]
    assert len(self_out) == len(set(self_out))
    cross_out = [p for p, _, a, b in edges if a != b]
    assert len(cross_out) == len(set(cross_out))
    tails = {q for _, q, a, b in edges if a == b}
    assert not tails & (set(cross_out) | {q for _, q, a, b in edges if a != b})


def brute_force(U, labels, P, pairs, penalties, pairwise_weight):
    """Best objective over all labelings and head-chain edge sets of a tiny problem (exhaustive)"""
    n = len(U)
    line = sorted({x for pr in pairs for x in pr})
    best = -np.inf
    for assignment in itertools.product(range(len(labels)), repeat=n):
        lab = [labels[a] for a in assignment]
        candidates = []
        for p in range(n):
            for q in range(n):
                a, b = lab[p], lab[q]
                if p == q or a not in line or b not in line or (a, b) not in pairs or (a == b and q < p):
                    continue
                candidates.append((p, q, a, b))
        for k in range(len(candidates) + 1):
            for edges in itertools.combinations(candidates, k):
                ins = [q for _, q, _, _ in edges]
                self_out = [p for p, _, a, b in edges if a == b]
                cross_out = [p for p, _, a, b in edges if a != b]
                tails = {q for _, q, a, b in edges if a == b}
                if (len(ins) != len(set(ins)) or len(self_out) != len(set(self_out))
                        or len(cross_out) != len(set(cross_out)) or tails & set(cross_out)):
                    continue
                touched = {p for p, _, _, _ in edges} | set(ins)
                if any(lab[p] in line and p not in touched for p in range(n)):
                    continue  # a line item label needs an edge
                value = sum(U[p, assignment[p]] for p in range(n))
                value += sum(pairwise_weight * P[(a, b)][p, q] - skipped_fields(pairs, a, b, penalties)
                             for p, q, a, b in edges)
                cross_in = {q for _, q, a, b in edges if a != b}
                for p in range(n):
                    if lab[p] in line and p not in tails:
                        value -= (fields_before(pairs, lab[p], penalties) if p not in cross_in else 0)
                        value -= (fields_after(pairs, lab[p], penalties) if p not in set(cross_out) else 0)
                best = max(best, value)
    return best


@pytest.mark.parametrize("seed", range(4))
def test_optimum_matches_brute_force(seed):
    rng = np.random.default_rng(100 + seed)
    labels = ["A", "B", BACKGROUND_LABEL]
    pairs = {("A", "A"), ("A", "B"), ("B", "B")}
    n = 4
    U = np.log(rng.dirichlet(np.ones(len(labels)), n))
    P = {pair: rng.normal(1, 3, (n, n)).astype(np.float32) for pair in pairs}
    penalties = {"A": 1.5, "B": 2.5}
    _, _, value = fit_model((U, labels), P, skip_penalty=penalties, pairwise_weight=1.0)
    assert value == pytest.approx(brute_force(U, labels, P, pairs, penalties, 1.0), abs=1e-4)


@pytest.mark.parametrize("seed", range(6))
def test_pruning_keeps_the_optimum_with_heads(seed, monkeypatch):
    rng = np.random.default_rng(200 + seed)
    labels = ["A", "B", "C", "D", BACKGROUND_LABEL]
    pairs = [("A", "A"), ("A", "B"), ("A", "C"), ("B", "B"), ("B", "C"), ("C", "C")]
    n = 10
    U = np.log(rng.dirichlet(np.ones(len(labels)) * 0.5, n))
    P = {pair: rng.normal(0.5, 4, (n, n)).astype(np.float32) for pair in pairs}
    kwargs = {"skip_penalty": dict(zip("ABC", rng.uniform(0, 6, 3))), "pairwise_weight": 1.0}
    _, _, pruned = fit_model((U, labels), P, **kwargs)
    monkeypatch.setattr(optimization, "prune_dominated_edges", lambda edges, *args, **kw: edges)
    _, _, full = fit_model((U, labels), P, **kwargs)
    assert pruned == pytest.approx(full, abs=1e-4)
