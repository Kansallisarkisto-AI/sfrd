import numpy as np
from ortools.sat.python import cp_model

from ..unionfind import UnionFind
from .potentials import BACKGROUND_LABEL


def skipped_fields(pairs, label_a, label_b):
    """
    Number of line item fields that an edge from label_a to label_b skips: the labels k between them in canonical
    order, i.e. with both (label_a, k) and (k, label_b) allowed. 0 for consecutive fields and for label_a == label_b.
    pairs: allowed label pairs (the keys of pairwise_potentials), each in canonical order
    """
    if label_a == label_b:
        return 0
    line_labels = {label for pair in pairs for label in pair}
    return sum((label_a, k) in pairs and (k, label_b) in pairs for k in line_labels if k not in (label_a, label_b))


def fields_before(pairs, label):
    """Number of line item fields before label in canonical order (labels k with (k, label) allowed)"""
    return sum(1 for k, b in pairs if b == label and k != label)


def fields_after(pairs, label):
    """Number of line item fields after label in canonical order (labels k with (label, k) allowed)"""
    return sum(1 for a, k in pairs if a == label and k != label)


def fit_model(unary_potentials, pairwise_potentials, unary_weight=1.0, pairwise_weight=1.0, pair_top_k=50,
              skip_penalty=1.0, line_cost=3.0):
    """
    Label every box with exactly one label (a field label or BACKGROUND_LABEL), maximizing the weighted unary
    potentials of the chosen labels plus the weighted pairwise potentials of the chosen edges, minus the cost of
    the fields skipped by the chosen edges, minus line_cost per line item.

    Labels are of three kinds:
    - line item labels: the labels in pairwise_potentials. A box can only have one if it is connected by an edge.
      An edge from box p to box q with label pair (a, b) gives p the label a and q the label b.
    - other field labels: fields that are not part of line items. They have their own unary potential, need no edge
      and can be given to any number of boxes.
    - BACKGROUND_LABEL: OCR units that belong to no field (added with potential 0 if it is not in labels).

    Line items are chains: every box has at most one outgoing and at most one incoming chosen edge, so a line item
    a, b, c is linked a -> b -> c and only collects the pairwise reward of consecutive boxes (not of a -> c).
    Edges go forward in canonical field order (the pairs of pairwise_potentials), and edges between two boxes of
    the same field (several tokens of one field) only go forward in box order, so chains have no cycles.
    Line items are the connected components of the chosen edges, so any number of line items (and any number of
    boxes per field) can be found.
    A field can be missing from a line item, at a cost of skip_penalty per missing field (0 makes missing fields free):
    - inside the chain: an edge a -> c skips the fields between a and c (see skipped_fields()), so a -> c is only
      chosen when no box fits as b in between
    - at the start: a box that starts a chain (no incoming edge) pays for the fields before its label
      (see fields_before()), e.g. a chain b -> c misses a
    - at the end: a box that ends a chain (no outgoing edge) pays for the fields after its label (see fields_after())
    So a line item pays skip_penalty times the number of line item fields it does not have. Since every box has at
    most one incoming and one outgoing edge, "starts a chain" is linear: box p has label a and no edge comes into
    (p, a). All costs are constants per label or label pair, fixed before solving.
    Line items cost line_cost each: every box with a line item label pays line_cost and every chosen edge earns it
    back, so a chain of k boxes (k - 1 edges) pays line_cost once. The pairwise potentials are -1/2 * squared
    Mahalanobis distance (0 at the mean offset, see pairwise_potential()), so with pairwise_weight 1 an edge is worth
    line_cost - maha^2 / 2: linking a box is only worth it when its offset is within sqrt(2 * line_cost) stds of the
    learned one. Without line_cost no edge would ever add value, and edges would only be chosen to collect unary.

    unary_potentials: (U, labels) from unary_potential()
    pairwise_potentials: {(label_a, label_b): P} from pairwise_potential(). Only these label pairs can be edges.
    line_cost: cost per line item (0 disables it, as before)
    The potentials are filtered first to keep the model small:
    pair_top_k: every box can only be in its pair_top_k edges with the highest value (weighted pairwise potential
    minus skip cost, edges between boxes and labels with a finite potential). An edge is possible if it is in the
    top pair_top_k of either of its boxes.
    Returns: (label of every box, line items as lists of box indices, total value)
    """
    U, labels = unary_potentials
    n = len(U)
    index = {label: a for a, label in enumerate(labels)}
    line_labels = {index[label] for pair in pairwise_potentials for label in pair}

    # filter the edges: (p, q, a, b, value) means box p has label a and box q has label b, value is the weighted
    # pairwise potential minus the skip cost plus line_cost (a constant, so it does not change which edges are kept).
    # For each label pair keep the pair_top_k best edges of every row and of every column, then the pair_top_k best
    # edges of every box over all label pairs
    edges = []
    for (label_a, label_b), P in pairwise_potentials.items():
        a, b = index[label_a], index[label_b]
        scores = P.astype(float)
        if a == b:
            scores[np.tril_indices(n)] = -np.inf  # tokens of one field only link forward, no edge to itself
        else:
            scores[np.arange(n), np.arange(n)] = -np.inf  # no edge from a box to itself
        skip_cost = skip_penalty * skipped_fields(pairwise_potentials, label_a, label_b)
        keep = np.zeros(scores.shape, dtype=bool)
        np.put_along_axis(keep, np.argsort(-scores, axis=1)[:, :pair_top_k], True, axis=1)
        np.put_along_axis(keep, np.argsort(-scores, axis=0)[:pair_top_k, :], True, axis=0)
        for i, j in zip(*np.nonzero(keep & np.isfinite(scores))):
            edges.append((int(i), int(j), a, b, pairwise_weight * scores[i, j] - skip_cost + line_cost))
    seen = np.zeros(n, dtype=int)  # number of better edges seen at each box
    kept = []
    for edge in sorted(edges, key=lambda edge: -edge[4]):
        p, q = edge[:2]
        if seen[p] < pair_top_k or seen[q] < pair_top_k:
            kept.append(edge)
        seen[p] += 1
        seen[q] += 1
    edges = kept

    model = cp_model.CpModel()

    # box_labels[p, a]: box p has label labels[a]. Every box has exactly one label
    box_labels = {(p, a): model.new_bool_var(f"box{p}_{labels[a]}") for p in range(n) for a in range(len(labels))}
    for p in range(n):
        model.add_exactly_one(box_labels[p, a] for a in range(len(labels)))

    # an edge gives both of its boxes their labels, and a box is only given a line item label by an edge
    edge_vars = [model.new_bool_var(f"edge{p}_{q}_{labels[a]}_{labels[b]}") for p, q, a, b, _ in edges]
    incident = {key: [] for key in box_labels if key[1] in line_labels}
    for var, (p, q, a, b, _) in zip(edge_vars, edges):
        model.add_implication(var, box_labels[p, a])
        model.add_implication(var, box_labels[q, b])
        incident[p, a].append(var)
        incident[q, b].append(var)
    for key, vars in incident.items():
        model.add_bool_or(vars + [box_labels[key].Not()])

    # chains: at most one outgoing and at most one incoming edge per box
    out_edges = [[] for _ in range(n)]
    in_edges = [[] for _ in range(n)]
    for var, (p, q, _, _, _) in zip(edge_vars, edges):
        out_edges[p].append(var)
        in_edges[q].append(var)
    for vars in out_edges + in_edges:
        if len(vars) > 1:
            model.add_at_most_one(vars)

    # missing fields at the start and end of line items. For box p with line item label a:
    # starts = box_labels[p, a] - (edges into (p, a)), ends = box_labels[p, a] - (edges out of (p, a)), both 0 or 1
    missing_ends = 0
    if skip_penalty:
        into = {key: [] for key in incident}
        out_of = {key: [] for key in incident}
        for var, (p, q, a, b, _) in zip(edge_vars, edges):
            out_of[p, a].append(var)
            into[q, b].append(var)
        before = {a: fields_before(pairwise_potentials, labels[a]) for a in line_labels}
        after = {a: fields_after(pairwise_potentials, labels[a]) for a in line_labels}
        for (p, a), var in ((key, box_labels[key]) for key in incident):
            if before[a]:
                missing_ends += before[a] * (var - sum(into[p, a]))
            if after[a]:
                missing_ends += after[a] * (var - sum(out_of[p, a]))

    # every box with a line item label pays line_cost (earned back by its incoming edge, if any)
    accumulated_unary_potential = sum(float(unary_weight * U[p, a] - (line_cost if a in line_labels else 0.0)) * var
                                      for (p, a), var in box_labels.items())
    accumulated_edge_value = sum(float(value) * var for var, (_, _, _, _, value) in zip(edge_vars, edges))
    model.maximize(accumulated_unary_potential + accumulated_edge_value - skip_penalty * missing_ends)

    solver = cp_model.CpSolver()
    status = solver.solve(model)

    if status != cp_model.OPTIMAL:
        print("Warning: solution not optimal")

    result = [next(labels[a] for a in range(len(labels)) if solver.value(box_labels[p, a])) for p in range(n)]

    # line items: connected components of the chosen edges
    uf = UnionFind()
    for var, (p, q, _, _, _) in zip(edge_vars, edges):
        if solver.value(var):
            uf.union(p, q)
    components = {}
    for p in uf.p:
        components.setdefault(uf.find(p), []).append(p)
    line_items = sorted(sorted(component) for component in components.values())

    return result, line_items, solver.objective_value