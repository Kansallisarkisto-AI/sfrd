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


def top_k_edges_per_box(p, q, a, b, value, n, pair_top_k):
    """
    Edges (p, q, a, b, value) in order of decreasing value (stable, ties keep their input order), keeping an edge
    only if it is among the pair_top_k best edges of box p or of box q (counting all edges at a box, kept or not).
    Vectorized version of: for edges sorted by -value, keep if seen[p] < k or seen[q] < k; seen[p] += 1; seen[q] += 1
    (p != q for every edge, so every edge is counted once at each of its boxes).
    Returns a list of (p, q, a, b, value) tuples with Python ints and floats.
    """
    order = np.argsort(-value, kind="stable")
    p, q, a, b, value = p[order], q[order], a[order], b[order], value[order]
    m = len(order)
    # rank of each edge among the edges at one of its boxes = number of better edges seen at that box
    boxes = np.concatenate([p, q]).astype(np.int64)
    position = np.concatenate([np.arange(m), np.arange(m)])
    by_box = np.lexsort((position, boxes))
    group_start = np.searchsorted(boxes[by_box], np.arange(n))
    rank = np.empty(2 * m, dtype=np.int64)
    rank[by_box] = np.arange(2 * m) - group_start[boxes[by_box]]
    keep = (rank[:m] < pair_top_k) | (rank[m:] < pair_top_k)
    return list(zip(p[keep].astype(int).tolist(), q[keep].astype(int).tolist(), a[keep].astype(int).tolist(),
                    b[keep].astype(int).tolist(), value[keep].tolist()))


def prune_dominated_edges(edges, U, line_labels, before, after, unary_weight, skip_penalty, margin):
    """
    Drop edges that are in no optimal solution of fit_model(), so the optimum is unchanged.

    Take a solution with edge (p, q, a, b, value) and remove the edge. The objective loses value, and p becomes a
    chain end (cost skip_penalty * after[a]) and q a chain start (cost skip_penalty * before[b]). If p (or q) has no
    edge left it must leave its line item label, and its best label outside line items costs at most
    gain_p = max(0, unary_weight * (U[p, a] - max of U[p] over non line item labels)) (its start and end costs
    disappear, which only helps). So if value + skip_penalty * (after[a] + before[b]) + gain_p + gain_q < -margin,
    removing the edge gives a strictly better solution and the edge can be dropped.
    Without labels outside line items a box cannot leave its label, and nothing is pruned.
    """
    other = [c for c in range(U.shape[1]) if c not in line_labels]
    if not other or not edges:
        return edges
    best_other = U[:, other].max(axis=1)
    gain = np.maximum(0.0, unary_weight * (U - best_other[:, None]))  # gain[p, a]
    p, q, a, b, value = (np.array(column) for column in zip(*edges))
    end_cost = skip_penalty * np.array([after.get(x, 0) + before.get(y, 0) for x, y in zip(a.tolist(), b.tolist())])
    bound = value + end_cost + gain[p, a] + gain[q, b]
    return [edge for edge, ok in zip(edges, (bound >= -margin).tolist()) if ok]


def fit_model(unary_potentials, pairwise_potentials, unary_weight=1.0, pairwise_weight=0.1, pair_top_k=50,
              skip_penalty=5.0, prune_margin=1.0, time_limit=None, return_edges=False):
    """
    Label every box with exactly one label (a field label or BACKGROUND_LABEL), maximizing the weighted unary
    potentials of the chosen labels plus the weighted pairwise potentials of the chosen edges, minus the cost of
    the fields skipped by the chosen edges.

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

    unary_potentials: (U, labels) from unary_potential()
    pairwise_potentials: {(label_a, label_b): P} from pairwise_potential(). Only these label pairs can be edges.
    The potentials are filtered first to keep the model small:
    pair_top_k: every box can only be in its pair_top_k edges with the highest value (weighted pairwise potential
    minus skip cost, edges between boxes and labels with a finite potential). An edge is possible if it is in the
    top pair_top_k of either of its boxes.
    Then edges that cannot be in any optimal labeling are dropped (see prune_dominated_edges()), with prune_margin
    as a safety margin for the solver's float to integer scaling of the objective. This does not change the optimum,
    only makes the model smaller.
    time_limit: optional solver time limit in seconds (None = solve to optimality). With a limit the best labeling
    found so far is returned, which may not be optimal.
    return_edges: also return the chosen edges and the solver status (e.g. for visualizing the chains)
    Returns: (label of every box, line items as lists of box indices, total value), and with return_edges also
    the chosen edges as a list of (p, q, label_a, label_b) in chain direction (box p comes before box q) and the
    solver status name ("OPTIMAL" or "FEASIBLE")
    """
    U, labels = unary_potentials
    n = len(U)
    index = {label: a for a, label in enumerate(labels)}
    line_labels = {index[label] for pair in pairwise_potentials for label in pair}

    # filter the edges: (p, q, a, b, value) means box p has label a and box q has label b, value is the weighted
    # pairwise potential minus the skip cost. For each label pair keep the pair_top_k best edges of every row and of
    # every column, then the pair_top_k best edges of every box over all label pairs
    edge_p, edge_q, edge_a, edge_b, edge_value = [], [], [], [], []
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
        i, j = np.nonzero(keep & np.isfinite(scores))
        edge_p.append(i)
        edge_q.append(j)
        edge_a.append(np.full(len(i), a))
        edge_b.append(np.full(len(i), b))
        edge_value.append(pairwise_weight * scores[i, j] - skip_cost)
    edges = top_k_edges_per_box(*(np.concatenate(e) if e else np.zeros(0) for e in
                                  (edge_p, edge_q, edge_a, edge_b, edge_value)), n, pair_top_k)
    if skip_penalty:
        before = {a: fields_before(pairwise_potentials, labels[a]) for a in line_labels}
        after = {a: fields_after(pairwise_potentials, labels[a]) for a in line_labels}
    else:
        before = after = {a: 0 for a in line_labels}
    edges = prune_dominated_edges(edges, U, line_labels, before, after, unary_weight, skip_penalty, prune_margin)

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
    # starts = box_labels[p, a] - (edges into (p, a)), ends = box_labels[p, a] - (edges out of (p, a)), both 0 or 1.
    # The objective is built as one weighted sum (much faster than chaining + on expressions):
    # unary_weight * U of the labels + edge values - skip_penalty * (before * starts + after * ends)
    obj_vars = list(box_labels.values())
    obj_coeffs = [float(unary_weight * U[p, a]) for p, a in box_labels]
    obj_vars += edge_vars
    obj_coeffs += [float(value) for _, _, _, _, value in edges]
    if skip_penalty:
        for (p, a) in incident:
            cost = skip_penalty * (before[a] + after[a])
            if cost:
                obj_vars.append(box_labels[p, a])
                obj_coeffs.append(-float(cost))
        for var, (p, q, a, b, _) in zip(edge_vars, edges):
            cost = skip_penalty * (after[a] + before[b])  # the edge ends no chain at (p, a), starts none at (q, b)
            if cost:
                obj_vars.append(var)
                obj_coeffs.append(float(cost))
    model.maximize(cp_model.LinearExpr.weighted_sum(obj_vars, obj_coeffs))

    solver = cp_model.CpSolver()
    if time_limit is not None:
        solver.parameters.max_time_in_seconds = float(time_limit)
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"fit_model: no labeling found (solver status {solver.status_name(status)})")

    result = [next(labels[a] for a in range(len(labels)) if solver.boolean_value(box_labels[p, a]))
              for p in range(n)]

    # line items: connected components of the chosen edges
    uf = UnionFind()
    for var, (p, q, _, _, _) in zip(edge_vars, edges):
        if solver.boolean_value(var):
            uf.union(p, q)
    components = {}
    for p in uf.p:
        components.setdefault(uf.find(p), []).append(p)
    line_items = sorted(sorted(component) for component in components.values())

    if return_edges:
        chosen = [(p, q, labels[a], labels[b]) for var, (p, q, a, b, _) in zip(edge_vars, edges)
                  if solver.boolean_value(var)]
        return result, line_items, solver.objective_value, chosen, solver.status_name(status)
    return result, line_items, solver.objective_value