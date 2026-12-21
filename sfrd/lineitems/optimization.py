import highspy
import numpy as np

from ..unionfind import UnionFind
from .potentials import BACKGROUND_LABEL


def skipped_fields(pairs, label_a, label_b, weights=None):
    """
    Number of line item fields that an edge from label_a to label_b skips: the labels k between them in canonical
    order, i.e. with both (label_a, k) and (k, label_b) allowed. 0 for consecutive fields and for label_a == label_b.
    pairs: allowed label pairs (the keys of pairwise_potentials), each in canonical order
    weights: optional {label: weight}; with it the sum of the weights of the skipped fields instead of their number
    """
    if label_a == label_b:
        return 0
    line_labels = {label for pair in pairs for label in pair}
    return sum(_weight(weights, k) for k in line_labels
               if k not in (label_a, label_b) and (label_a, k) in pairs and (k, label_b) in pairs)


def fields_before(pairs, label, weights=None):
    """
    Number of line item fields before label in canonical order (labels k with (k, label) allowed), or the sum of their
    weights with weights = {label: weight}
    """
    return sum(_weight(weights, k) for k, b in pairs if b == label and k != label)


def fields_after(pairs, label, weights=None):
    """
    Number of line item fields after label in canonical order (labels k with (label, k) allowed), or the sum of their
    weights with weights = {label: weight}
    """
    return sum(_weight(weights, k) for a, k in pairs if a == label and k != label)


def _weight(weights, label):
    if weights is None:
        return 1
    try:
        return weights[label]
    except KeyError:
        raise KeyError(f"no skip penalty for line item field {label!r}") from None


def skip_penalty_per_field(skip_penalty, pairs):
    """
    {line item label: penalty} from the skip_penalty argument of fit_model(): a number (the same penalty for every
    field) or a {label: penalty} dict (e.g. from field_skip_penalties()), which must have every line item label of
    pairs. Penalties must be >= 0.
    """
    line_labels = {label for pair in pairs for label in pair}
    if isinstance(skip_penalty, dict):
        missing = sorted(line_labels - set(skip_penalty))
        if missing:
            raise KeyError(f"skip_penalty has no penalty for the line item fields {missing}")
        penalties = {label: float(skip_penalty[label]) for label in line_labels}
    else:
        penalties = {label: float(skip_penalty) for label in line_labels}
    negative = sorted(label for label, value in penalties.items() if value < 0)
    if negative:
        raise ValueError(f"skip penalties must be >= 0, got negative ones for {negative}")
    return penalties


def chain_penalties(penalties, presence_penalty=None):
    """
    Skip penalties charged by the chains of fit_model(): {label: penalty} from skip_penalty_per_field(), with 0 for the
    labels of presence_penalty. Those fields are charged by their presence instead (once per page, whether or not a
    chain exists, see fit_model()), so a chain must not charge them a second time.
    """
    presence_penalty = presence_penalty or {}
    return {label: (0.0 if label in presence_penalty else value) for label, value in penalties.items()}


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


def prune_dominated_edges(edges, U, line_labels, before, after, unary_weight, skip_penalty, margin, presence=None,
                          keep_labels=None):
    """
    Drop edges that are in no optimal solution of fit_model(), so the optimum is unchanged.

    Take a solution with edge (p, q, a, b, value) and remove the edge. The objective loses value, and p becomes a
    chain end (cost skip_penalty * after[a]) and q a chain start (cost skip_penalty * before[b]). For an edge inside
    a field (a == b) q becomes the head of a field of its own, which costs the same before[a] + after[a], and the
    rest stays feasible (q has no edge to another field, its tails stay attached to it). If p (or q) has no
    edge left it must leave its line item label, and its best label outside line items costs at most
    gain_p = max(0, unary_weight * (U[p, a] - max of U[p] over non line item labels)) (its start and end costs
    disappear, which only helps). So if value + skip_penalty * (after[a] + before[b]) + gain_p + gain_q < -margin,
    removing the edge gives a strictly better solution and the edge can be dropped.
    Without labels outside line items a box cannot leave its label, and nothing is pruned.
    before, after: {label: number of fields} with a skip_penalty per field, or {label: cost} (e.g. sums of per field
    penalties, see fields_before(weights=...)) with skip_penalty=1.0, as fit_model() calls it.
    presence: optional (n_labels,) presence rewards (fit_model(presence_penalty=...)). A box that leaves its label can
    take the last box of a field with it and lose the field's presence reward, so the reward of both labels is added
    to the bound (conservative: the optimum is still unchanged).
    keep_labels: optional set of label indices whose edges are never pruned. Used for the labels of
    fit_model(single_item_labels=...): removing an edge splits a chain in two, which the one chain limit may not
    allow, so the argument above does not hold for them.
    """
    other = [c for c in range(U.shape[1]) if c not in line_labels]
    if not other or not edges:
        return edges
    best_other = U[:, other].max(axis=1)
    gain = np.maximum(0.0, unary_weight * (U - best_other[:, None]))  # gain[p, a]
    p, q, a, b, value = (np.array(column) for column in zip(*edges))
    end_cost = skip_penalty * np.array([after.get(x, 0) + before.get(y, 0) for x, y in zip(a.tolist(), b.tolist())])
    bound = value + end_cost + gain[p, a] + gain[q, b]
    if presence is not None:
        bound = bound + presence[a] + presence[b]
    ok = bound >= -margin
    if keep_labels:
        keep = np.array([label in keep_labels for label in range(U.shape[1])])
        ok = ok | keep[a] | keep[b]
    return [edge for edge, ok_edge in zip(edges, ok.tolist()) if ok_edge]


def fit_model(unary_potentials, pairwise_potentials, unary_weight=1.0, pairwise_weight=0.3, pair_top_k=250,
              skip_penalty=1.0, prune_margin=1.0, time_limit=None, return_edges=False, presence_penalty=None,
              single_item_labels=None):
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

    Line items are chains of fields: the units of one field are a chain a1 -> a2 -> a3 (edges between two boxes of
    the same field only go forward in box order, so the head of the field, its first unit a1, is the earliest box),
    and different fields are linked head to head: a line item a, b, c is linked a1 -> b1 -> c1, with the tails
    a2, a3, ... hanging off their head. So it only collects the pairwise reward of consecutive fields (not of
    a1 -> c1), and the potential of an edge between fields is the offset between the first units of the fields,
    which is how pairwise_offset_distributions() samples it. In the solver: every box has at most one incoming edge
    and at most one outgoing edge inside its field, and edges between fields leave and enter only heads (boxes with
    no incoming edge from their own field), at most one of each per head.
    Edges between fields go forward in canonical field order (the pairs of pairwise_potentials), so there are no
    cycles. Line items are the connected components of the chosen edges, so any number of line items (and any number
    of boxes per field) can be found.
    A field can be missing from a line item, at a cost of its skip penalty (0 makes missing fields free):
    - inside the chain: an edge a -> c skips the fields between a and c (see skipped_fields()), so a -> c is only
      chosen when no box fits as b in between
    - at the start: a box that starts a chain (no incoming edge) pays for the fields before its label
      (see fields_before()), e.g. a chain b -> c misses a
    - at the end: a box that ends a chain (no outgoing edge) pays for the fields after its label (see fields_after())
    (chain ends are those of the chain of field heads). So a line item pays the sum of the skip penalties of the line
    item fields it does not have. "Starts a chain" is linear: box p has label a and no edge comes into (p, a), and
    "ends a chain" is: p is a head (label a, no edge into it from field a) with no edge out of it to another field.
    All costs are constants per label or label pair, fixed before solving.
    A line item that is not there at all pays nothing. That suits real line items (their number is not known), but
    not fields that are expected once on the page, such as the standard field line item of the VRDU standarditem
    mode: with chain costs, a page where one standard field is hard to find gets cheaper with all of them as
    background. presence_penalty = {label: penalty} charges those fields by their presence instead: a field of
    presence_penalty that no box has costs its penalty, whether or not a chain exists, and chains charge it nothing
    (its skip penalty is 0 inside chains and at their ends, see chain_penalties()). Each field then pays for its own
    absence, independently of the other fields. Labels of presence_penalty that are not in labels are ignored.
    single_item_labels limits the line items of a set of labels to at most one per page (one call of fit_model()),
    e.g. the standard field line item of the VRDU standarditem mode: at most one chain may start at a box with one of
    these labels. A chain starts at a box with a line item label and no incoming edge, so this is the linear
    constraint sum over boxes p and labels a in single_item_labels of (box_labels[p, a] - edges into (p, a)) <= 1.
    It counts the chains that start with one of these labels, so it limits the line items made of them when, as
    for the standard field line item, they only form label pairs with each other.

    skip_penalty: the penalty of every missing field (a number), or {line item label: penalty} for a penalty per field,
    e.g. field_skip_penalties() of the training pages, so that fields that are often missing in the training line
    items are cheap to leave out. A dict must have every line item label of pairwise_potentials.
    unary_potentials: (U, labels) from unary_potential()
    pairwise_potentials: {(label_a, label_b): P} from pairwise_potential(). Only these label pairs can be edges.
    The potentials are filtered first to keep the model small:
    pair_top_k: every box can only be in its pair_top_k edges with the highest value (weighted pairwise potential
    minus skip cost, edges between boxes and labels with a finite potential). An edge is possible if it is in the
    top pair_top_k of either of its boxes.
    Then edges that cannot be in any optimal labeling are dropped (see prune_dominated_edges()), with prune_margin
    as a safety margin for the solver's numerical tolerances. This does not change the optimum, only makes the model
    smaller.
    time_limit: optional solver time limit in seconds (None = solve to optimality). With a limit the best labeling
    found so far is returned, which may not be optimal.
    return_edges: also return the chosen edges and the solver status (e.g. for visualizing the chains)
    presence_penalty: optional {label: penalty of no box having the label}, see above. Its labels may also be in
    skip_penalty (their value there is not used).
    single_item_labels: optional set of line item labels with at most one line item per page, see above. Labels that
    are not line item labels (not in pairwise_potentials) are ignored.
    Returns: (label of every box, line items as lists of box indices, total value, which includes minus the presence
    penalties of the missing presence fields), and with return_edges also
    the chosen edges as a list of (p, q, label_a, label_b) in chain direction (box p comes before box q; between
    fields p and q are the heads of their fields) and the solver status name ("OPTIMAL" or "FEASIBLE")
    """
    U, labels = unary_potentials
    n = len(U)
    index = {label: a for a, label in enumerate(labels)}
    line_labels = {index[label] for pair in pairwise_potentials for label in pair}
    penalties = skip_penalty_per_field(skip_penalty, pairwise_potentials)  # {label: penalty of missing it}
    presence_penalty = {label: float(value) for label, value in (presence_penalty or {}).items() if label in index}
    if any(value < 0 for value in presence_penalty.values()):
        raise ValueError("presence penalties must be >= 0")
    penalties = chain_penalties(penalties, presence_penalty)  # presence fields are not charged by the chains
    single = {index[label] for label in (single_item_labels or ()) if label in index} & line_labels
    presence = np.zeros(len(labels))
    for label, value in presence_penalty.items():
        presence[index[label]] = value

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
        skip_cost = skipped_fields(pairwise_potentials, label_a, label_b, penalties)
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
    # skip costs of starting (before) and ending (after) a chain at each line item label
    before = {a: fields_before(pairwise_potentials, labels[a], penalties) for a in line_labels}
    after = {a: fields_after(pairwise_potentials, labels[a], penalties) for a in line_labels}
    edges = prune_dominated_edges(edges, U, line_labels, before, after, unary_weight, 1.0, prune_margin,
                                  presence=presence if presence_penalty else None, keep_labels=single)

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    #h.setOptionValue("parallel", "on")
    #h.setOptionValue("threads", 16)
    h.setOptionValue("mip_rel_gap", 0.0001)  # solve to 0.01% gap
    if time_limit is not None:
        h.setOptionValue("time_limit", float(time_limit))

    # every chosen label and edge has a constant value, so the objective is set as the variables' costs:
    # unary_weight * U of the labels + edge values - (before * starts + after * ends). Chain ends are those of the
    # chain of field heads: with head = box_labels[p, a] - self_in (edges into (p, a) from the same field),
    # starts = head - cross_in, ends = head - cross_out, all 0 or 1. Expanded, a line item label costs
    # before + after, an edge between fields refunds after[a] at p and before[b] at q, and an edge inside a field
    # refunds before[a] + after[a] at q (which is not a head). So every edge (p, q, a, b) refunds after[a] + before[b],
    # as with one plain chain through all units.
    out_edges = {(p, a): [] for p in range(n) for a in line_labels}
    in_edges = {(p, a): [] for p in range(n) for a in line_labels}
    for e, (p, q, a, b, _) in enumerate(edges):
        out_edges[p, a].append(e)
        in_edges[q, b].append(e)
    label_cost = np.array([before[a] + after[a] if a in line_labels else 0.0
                           for a in range(len(labels))])
    # a box can only have a line item label if an edge gives it that label
    label_ub = np.ones((n, len(labels)))
    for (p, a) in out_edges:
        if not out_edges[p, a] and not in_edges[p, a]:
            label_ub[p, a] = 0.0

    # box_labels[p, a]: box p has label labels[a]
    box_labels = h.addBinaries(n, len(labels), obj=(unary_weight * U - label_cost).ravel().tolist(),
                               ub=label_ub.ravel().tolist())
    edge_vars = h.addBinaries(len(edges), obj=[value + after[a] + before[b]
                                               for _, _, a, b, value in edges])

    # every box has exactly one label
    h.addConstrs(box_labels.sum(axis=1) == 1)
    # an edge gives both of its boxes their labels, and a box with a line item label has an edge. Per (box, label),
    # and so per box since a box has only one label:
    # - at most one incoming edge (same field or between fields): self_in + cross_in <= label
    # - at most one outgoing edge inside the field (a chain of the field's units): self_out <= label
    # - edges between fields only at the head of a field, head = label - self_in (0 or 1): cross_in <= head is the
    #   first constraint, cross_out <= head is self_in + cross_out <= label. At most one of each at the head.
    for (p, a), out in out_edges.items():
        if label_ub[p, a]:
            into = in_edges[p, a]
            self_in = [e for e in into if edges[e][2] == a]  # edges = (p, q, label_a, label_b, value)
            self_out = [e for e in out if edges[e][3] == a]
            cross_out = [e for e in out if edges[e][3] != a]
            if into:
                h.addConstr(h.qsum(edge_vars[into]) <= box_labels[p, a])
            if self_out:
                h.addConstr(h.qsum(edge_vars[self_out]) <= box_labels[p, a])
            if cross_out:
                h.addConstr(h.qsum(edge_vars[self_in + cross_out]) <= box_labels[p, a])
            h.addConstr(box_labels[p, a] <= h.qsum(edge_vars[out + into]))

    # at most one line item of the single item labels: at most one chain starts at one of them (a box with the label
    # and no incoming edge into (box, label))
    if single:
        starts = [(box_labels[p, a], in_edges[p, a]) for p in range(n) for a in sorted(single) if label_ub[p, a]]
        into = [e for _, edges_into in starts for e in edges_into]
        if len(starts) > 1:  # a single box can start only one chain anyway
            labeled = h.qsum([var for var, _ in starts])
            h.addConstr((labeled - h.qsum(edge_vars[into]) if into else labeled) <= 1)

    # presence fields: present[f] can only be 1 if some box has the label, and it earns the field's penalty. With the
    # objective offset of minus all the penalties, a missing field costs its penalty and a present one nothing
    if presence_penalty:
        present_labels = list(presence_penalty)
        present = h.addBinaries(len(present_labels), obj=[presence_penalty[label] for label in present_labels])
        for k, label in enumerate(present_labels):
            a = index[label]
            h.addConstr(present[k] <= h.qsum(box_labels[:, a]))
        h.changeObjectiveOffset(-sum(presence_penalty.values()))

    h.maximize()
    status = h.getModelStatus()
    if status == highspy.HighsModelStatus.kOptimal:
        status_name = "OPTIMAL"
    elif h.getInfo().primal_solution_status == highspy.SolutionStatus.kSolutionStatusFeasible:
        status_name = "FEASIBLE"  # stopped by the time limit with a labeling
    else:
        raise RuntimeError(f"fit_model: no labeling found (solver status {h.modelStatusToString(status)})")

    result = [labels[a] for a in h.vals(box_labels).argmax(axis=1)]
    chosen_edges = [edge for edge, value in zip(edges, h.vals(edge_vars)) if value > 0.5]

    # line items: connected components of the chosen edges
    uf = UnionFind()
    for p, q, _, _, _ in chosen_edges:
        uf.union(p, q)
    components = {}
    for p in uf.p:
        components.setdefault(uf.find(p), []).append(p)
    line_items = sorted(sorted(component) for component in components.values())

    if return_edges:
        chosen = [(p, q, labels[a], labels[b]) for p, q, a, b, _ in chosen_edges]
        return result, line_items, h.getObjectiveValue(), chosen, status_name
    return result, line_items, h.getObjectiveValue()