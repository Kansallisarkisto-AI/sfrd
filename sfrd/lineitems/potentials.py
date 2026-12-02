# Unary and pairwise potentials for labeling OCR units (tokens, or larger units identified by the OCR engine)
# and linking them into line items.
#
# Page annotation format (see also sfrd/annotations_vrdu.py), pages are assumed to be aligned with SfRD beforehand:
#   {"image": BGR np.ndarray,
#    "boxes": [{"label": str, "x": float, "y": float, "w": float, "h": float}, ...],
#    "line_items": [[box, box, ...], ...]}
# "boxes" holds every OCR unit on the page, units belonging to no field are labeled BACKGROUND_LABEL.
# x, y is the top left corner and all coordinates are relative to page size (0..1).
# Boxes inside a line item are in canonical field order (and in reading order inside a field).
# A test annotation is only the OCR output: "image" and unlabeled "boxes".
#
# Potentials are log probabilities (or log densities).
#
# Works down to one training page with a single line item: offset spreads fall back on a prior,
# k is capped by the number of training boxes, HoG appearance features need no fitting,
# and PCA appearance features are skipped (with a warning) when there are too few training boxes.

import warnings

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from scipy.stats import gaussian_kde


# label of OCR units that belong to no field
BACKGROUND_LABEL = "background"

# multiplier weights for the k-NN features in unary_potential()
# x, y, w, h are relative to page size. Appearance features have roughly unit scale: HoG vectors are L2 normalized,
# PCA features are scaled to unit total variance. Only the weight of the chosen appearance mode is used.
# y is weighted down because line item rows move vertically (the table can also start at a different height on
# different pages). Position differences are ~0.01-0.1, so appearance weights are small.
# Defaults were chosen on raw VRDU ad-buy form pages (tokens, default crop window, label_balance 0.5;
# the PCA weight was chosen without label balance)
DEFAULT_KNN_WEIGHTS = {"x": 1.0, "y": 0.1, "w": 1.0, "h": 1.0, "hog": 0.4, "pca": 0.1}

# prior std of line item offsets [dx, dy] relative to page size, used when a pair has few samples.
# x: median spread of pairs with >= 5 samples in VRDU ad-buy forms (~0.015). y: spreads inside a row are tiny,
# so the prior is the min_std floor, leaving room for residual misalignment
PRIOR_OFFSET_STD = (0.015, 0.005)


def pooled_line_items(pooled_training_annotations):
    """All line items of all training pages in one list"""
    return [item for ann in pooled_training_annotations for item in ann["line_items"]]


def min_line_item_fields(pooled_training_annotations):
    """Smallest number of distinct fields in a training line item (0 if there are no line items)"""
    return min((len({box["label"] for box in item}) for item in pooled_line_items(pooled_training_annotations)),
               default=0)


def label_list(pooled_training_annotations):
    """Sorted labels of training boxes (including BACKGROUND_LABEL if present), the label axis of the unary potential"""
    return sorted({box["label"] for ann in pooled_training_annotations for box in ann["boxes"]})


def pairwise_offset_distributions(pooled_line_items, min_std=0.005, prior_std=PRIOR_OFFSET_STD, prior_weight=2):
    """
    Learn normal distribution of x and y offset between transitions inside line items

    pooled_line_items: list of line items, each a list of dicts with "label", "x" and "y" (relative position inside page)

    Returns: {(label_a, label_b): (mean, std)} with mean and std as arrays [dx, dy] of the offset b - a,
    for all possible pairs inside line items, including pairs of units with the same label (e.g. words of one field)
    (uses canonical order inside line item so pairs are only made in the forward direction, with two for loops, for i in range (0,n): for j in range(i+1,n))
    The fitted variance is combined with prior_std as prior_weight pseudo-samples:
    std^2 = (n * fitted_std^2 + prior_weight * prior_std^2) / (n + prior_weight),
    so a pair seen once gets a std near the prior and many samples override it. std is at least min_std.
    """
    offsets = {}
    for item in pooled_line_items:
        for i in range(len(item)):
            for j in range(i + 1, len(item)):
                a, b = item[i], item[j]
                offsets.setdefault((a["label"], b["label"]), []).append((b["x"] - a["x"], b["y"] - a["y"]))

    distributions = {}
    for pair, d in offsets.items():
        d = np.array(d)
        n = len(d)
        # sample mean and (maximum likelihood, ddof=0) variance per axis
        var = (n * d.var(axis=0) + prior_weight * np.array(prior_std) ** 2) / (n + prior_weight)
        distributions[pair] = (d.mean(axis=0), np.maximum(np.sqrt(var), min_std))

    return distributions


def allowed_pairs(pooled_training_annotations):
    """
    Allowed pairs are the pairs in the original pool of line items and all pairs that drop any number of nodes. So similar two for loops, for i in range (0,n): for j in range(i+1,n)

    Returns: set of (label_a, label_b) where label_a comes before label_b in canonical order (or label_a == label_b).
    BACKGROUND_LABEL is never in a line item, so it is never in an allowed pair.
    With few training line items, pairs of fields that never appear together are not allowed.
    """
    pairs = set()
    for item in pooled_line_items(pooled_training_annotations):
        for i in range(len(item)):
            for j in range(i + 1, len(item)):
                pairs.add((item[i]["label"], item[j]["label"]))
    return pairs

def background_offset_distributions(pooled_training_annotations, min_std=0.005, prior_weight=2, fallback_std=0.5,
                                    pairs=None):
    """
    Null model of the pairwise potential: normal distribution of the offset b - a between a box with label_a and a
    box with label_b that are in DIFFERENT line items of the same training page. pairwise_potential() subtracts its
    log density from the in-line-item log density, so the potential is a log likelihood ratio,
    log p(offset | same item) - log p(offset | different items), as in Fellegi-Sunter record linkage.

    Samples: for each training page, each ordered pair of different line items (item_i, item_j), and each box a in
    item_i and box b in item_j with (a.label, b.label) allowed, the offset b - a. Both orders of the two items are
    used, because line items have no canonical order relative to each other. Background OCR tokens are not used.

    Few pairs have many samples, so each pair's mean and variance (per axis) are shrunk toward the shared null
    (all pairs' samples pooled) with a conjugate normal-inverse-gamma prior worth w = prior_weight samples:
        mean  = (w * shared_mean + n * fitted_mean) / (w + n)
        std^2 = (w * shared_std^2 + n * fitted_std^2 + w * n / (w + n) * (fitted_mean - shared_mean)^2) / (w + n)
    fitted_std^2 is the ddof=0 variance. The last term widens the null when the pair's mean disagrees with the prior.
    This is the exact posterior (Gelman et al., Bayesian Data Analysis, 3rd ed., eq. 3.7 with kappa_0 = nu_0 = w;
    Murphy, "Conjugate Bayesian analysis of the Gaussian distribution", 2007; Wikipedia "Conjugate prior", row
    "normal-inverse gamma"). pairwise_offset_distributions() is the same update without a prior on the mean.
    A pair never seen across line items gets the shared null. With fewer than two samples in total (no training
    page has two line items), the shared null is mean 0 and std fallback_std. std is at least min_std.

    pairs: allowed_pairs(pooled_training_annotations), if already computed

    Returns: {(label_a, label_b): (mean, std)} with mean and std arrays [dx, dy], for every allowed pair.
    """
    pairs = allowed_pairs(pooled_training_annotations) if pairs is None else pairs
    offsets = {pair: [] for pair in pairs}
    # vectorized per page, in the order of the loops for i, item_a / for j, item_b / for a in item_a / for b in item_b
    # (the order of the samples of a pair is kept, so the fitted means and variances are exactly the same)
    line_labels = sorted({label for pair in pairs for label in pair})
    label_index = {label: k for k, label in enumerate(line_labels)}
    pair_index = np.full((len(line_labels), len(line_labels)), -1)
    pair_list = list(offsets)
    for k, (a, b) in enumerate(pair_list):
        pair_index[label_index[a], label_index[b]] = k
    page_samples = []  # (pair index, dx, dy) arrays of each page
    for ann in pooled_training_annotations:
        boxes = [(box, i) for i, item in enumerate(ann["line_items"]) for box in item]
        boxes = [(box, i) for box, i in boxes if box["label"] in label_index]  # labels in no allowed pair never match
        if len(boxes) < 2:
            continue
        label = np.array([label_index[box["label"]] for box, _ in boxes])
        item = np.array([i for _, i in boxes])
        x = np.array([box["x"] for box, _ in boxes], dtype=float)
        y = np.array([box["y"] for box, _ in boxes], dtype=float)
        a, b = np.nonzero((item[:, None] != item[None, :]) & (pair_index[label[:, None], label[None, :]] >= 0))
        order = np.lexsort((b, a, item[b], item[a]))  # item of a, item of b, a, b (boxes are in item order)
        a, b = a[order], b[order]
        page_samples.append((pair_index[label[a], label[b]], x[b] - x[a], y[b] - y[a]))
    if page_samples:
        pair_ids, dxs, dys = (np.concatenate(column) for column in zip(*page_samples))
        by_pair = np.argsort(pair_ids, kind="stable")  # pages in order, samples in order inside each pair
        pair_ids, d = pair_ids[by_pair], np.stack([dxs[by_pair], dys[by_pair]], axis=1)
        bounds = np.searchsorted(pair_ids, np.arange(len(pair_list) + 1))
        for k, pair in enumerate(pair_list):
            offsets[pair] = d[bounds[k]:bounds[k + 1]]

    pooled = np.concatenate([np.reshape(ds, (-1, 2)) for ds in offsets.values()]) if offsets else np.zeros((0, 2))
    if len(pooled) >= 2:
        shared_mean, shared_std = pooled.mean(axis=0), np.maximum(pooled.std(axis=0), min_std)
    else:
        shared_mean, shared_std = np.zeros(2), np.full(2, fallback_std)

    distributions = {}
    for pair, d in offsets.items():
        n = len(d)
        if n == 0:
            mean, var = shared_mean, shared_std ** 2
        else:
            # normal-inverse-gamma posterior m_n and b_n / a_n (Gelman et al. BDA3 eq. 3.7; Murphy 2007)
            fitted_mean = d.mean(axis=0)
            mean = (n * fitted_mean + prior_weight * shared_mean) / (n + prior_weight)
            var = (n * d.var(axis=0) + prior_weight * shared_std ** 2
                   + prior_weight * n / (prior_weight + n) * (fitted_mean - shared_mean) ** 2) / (n + prior_weight)
        distributions[pair] = (mean, np.maximum(np.sqrt(var), min_std))
    return distributions


def _norm_logpdf(x, mean, std):
    """norm.logpdf(x, mean, std) without scipy's per call overhead, same operations in the same order"""
    z = (x - mean) / std
    return (-z ** 2 / 2.0 - _NORM_PDF_LOGC) - np.log(std)


_NORM_PDF_LOGC = np.log(np.sqrt(2 * np.pi))


def pairwise_potential(test_annotation, pooled_training_annotations, min_std=0.005,
                       prior_std=PRIOR_OFFSET_STD, prior_weight=0, null_prior_weight=2, null_std_at_least_same=False):
    """
    Pairwise potentials between allowed pairs in test_annotation, based on line items in pooled training annotations.

    P[p, q] is the log likelihood ratio of the offset d = (dx, dy) from box p (with label_a) to box q (with label_b):
        P = log p(d | same line item) - log p(d | different line items)
    with both densities diagonal Gaussians: same-item distributions from pairwise_offset_distributions(), null
    distributions (boxes with the same labels in different line items) from background_offset_distributions().
    P > 0 means the offset is evidence for p and q being in the same line item, P < 0 evidence against.

    null_std_at_least_same: if True, the null std of each axis is at least the same-item std of that axis. Where the
    null is narrower than the same-item distribution (e.g. x offsets, which are column jitter both inside and across
    line items) the log ratio is a convex quadratic and grows without bound far from the mean, so distant boxes get
    large positive potentials. With the floor P is bounded above by sum of log(null std / same std) over the axes.

    Returns: {(label_a, label_b): P} for each allowed pair, P of shape (n_boxes, n_boxes).
    """
    pairs = allowed_pairs(pooled_training_annotations)
    same = pairwise_offset_distributions(pooled_line_items(pooled_training_annotations),
                                         min_std, prior_std, prior_weight)
    null = background_offset_distributions(pooled_training_annotations, min_std, null_prior_weight, pairs=pairs)

    boxes = test_annotation["boxes"]
    x = np.array([box["x"] for box in boxes], dtype=float)
    y = np.array([box["y"] for box in boxes], dtype=float)
    dx = np.subtract.outer(x, x).T  # dx[p, q] = x[q] - x[p]
    dy = np.subtract.outer(y, y).T  # dy[p, q] = y[q] - y[p]

    potentials = {}
    for a, b in pairs:
        mean, std = same[(a, b)]
        null_mean, null_std = null[(a, b)]
        if null_std_at_least_same:
            null_std = np.maximum(null_std, std)

        log_same = _norm_logpdf(dx, mean[0], std[0]) + _norm_logpdf(dy, mean[1], std[1])
        log_null = _norm_logpdf(dx, null_mean[0], null_std[0]) + _norm_logpdf(dy, null_mean[1], null_std[1])

        P = (log_same - log_null).astype(np.float32)
        #np.fill_diagonal(P, -np.inf)  # no edge from a box to itself
        potentials[(a, b)] = P
    return potentials


def box_crop(image, box, crop_box=(0.3, 0.06), size=(64, 16)):
    """
    Grayscale crop of a fixed size window centered on the box, the same size for all boxes so that the crops are
    aligned for appearance features. The window is much larger than a token (typically 0.02 x 0.01 of the page),
    so it captures context: neighbouring words, column and line above/below.
    crop_box: window (width, height) relative to page size. size: output (width, height) in pixels.
    Returns the crop resized to size, uint8 (outside the page is filled by replicating the border)
    """
    H, W = image.shape[:2]
    window = (max(1, round(crop_box[0] * W)), max(1, round(crop_box[1] * H)))
    center = ((box["x"] + box["w"] / 2) * W, (box["y"] + box["h"] / 2) * H)
    crop = cv2.getRectSubPix(image, window, center)
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(crop, size, interpolation=cv2.INTER_AREA)


def hog_features(crops, size=(64, 16), cell=8):
    """
    HoG of each crop (blocks of 2 x 2 cells, 9 orientations), L2 normalized per crop. Needs no training data.
    size must be a multiple of cell and at least 2 cells in both directions
    """
    hog = cv2.HOGDescriptor(size, (2 * cell, 2 * cell), (cell, cell), (cell, cell), 9)
    features = np.array([hog.compute(crop).ravel() for crop in crops]).reshape(len(crops), -1)
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


def class_balance_weights(train_labels, labels, label_balance):
    """
    Inverse class size weights for k-NN votes: weight[a] = n_a ** -label_balance, where n_a is the number of training
    boxes with label labels[a]. label_balance 0 is no balancing, 1 is full inverse class size (each label then has the
    same total vote mass over the training set), values in between (e.g. 0.5 = inverse square root) are a compromise.
    Weights are normalized to mean 1 (only their ratios matter).
    """
    counts = np.array([np.sum(np.asarray(train_labels) == label) for label in labels], dtype=float)
    w = np.maximum(counts, 1.0) ** -float(label_balance)
    return w / w.mean()


def unary_potential(test_annotation, pooled_training_annotations, k=9, weights=None, appearance="pca",
                    crop_box=(0.3, 0.06), crop_size=(64, 16), hog_cell=8, pca_components=16, min_pca_samples=32,
                    smoothing=0.01, label_balance=0.25):
    """
    Calculate unary potential for different possible labels of bounding boxes in test_annotation based on k-NN to the training annotation

    k-NN features: top left location (x, y), width and height (w, h) and appearance of a fixed size image crop around
    the box (see box_crop()), each multiplied by its weight (weights overrides DEFAULT_KNN_WEIGHTS key by key).
    appearance: "hog" (no fitting, works with any number of training boxes),
                "pca" (default, PCA fitted on training crops, falls back to HoG with a warning if there are fewer than
                min_pca_samples training boxes) or "none"
    label_balance: optional inverse class size weighting of the neighbour votes (see class_balance_weights()).
                   0 (default) is plain inverse distance k-NN. With label_balance > 0 every neighbour's vote is also
                   multiplied by (size of its label) ** -label_balance, so that the dominant BACKGROUND_LABEL (and
                   other frequent labels) do not outvote rare fields just by being more numerous.

    Returns: (U, labels) where U[p, a] is the log probability of box p having label labels[a], shape (n_boxes, n_labels)
    """
    if label_balance < 0:
        raise ValueError(f"label_balance must be >= 0, got {label_balance}")
    weights = {**DEFAULT_KNN_WEIGHTS, **(weights or {})}
    labels = label_list(pooled_training_annotations)

    # training boxes are all labeled boxes of the training pages, including background
    train = [(ann["image"], box) for ann in pooled_training_annotations for box in ann["boxes"]]
    test = [(test_annotation["image"], box) for box in test_annotation["boxes"]]
    if not test:
        return np.zeros((0, len(labels))), labels
    train_labels = [box["label"] for _, box in train]

    def geometry(boxes):
        return np.array([[box["x"] * weights["x"], box["y"] * weights["y"],
                          box["w"] * weights["w"], box["h"] * weights["h"]] for _, box in boxes])

    train_crops = [box_crop(image, box, crop_box, crop_size) for image, box in train]
    test_crops = [box_crop(image, box, crop_box, crop_size) for image, box in test]

    if appearance == "pca" and len(train) < min_pca_samples:
        warnings.warn(f"{len(train)} training boxes is too few for PCA (min_pca_samples={min_pca_samples}), "
                      "using HOG features instead")
        appearance = "hog"

    if appearance == "hog":
        train_appearance = hog_features(train_crops, crop_size, hog_cell) * weights["hog"]
        test_appearance = hog_features(test_crops, crop_size, hog_cell) * weights["hog"]
    elif appearance == "pca":
        # PCA fitted on training crops, scaled so that the PCA features have unit total variance
        train_pixels = np.array([crop.ravel() / 255.0 for crop in train_crops])
        test_pixels = np.array([crop.ravel() / 255.0 for crop in test_crops])
        pca = PCA(n_components=min(pca_components, len(train)), whiten=True).fit(train_pixels)
        scale = weights["pca"] / np.sqrt(max(pca.explained_variance_.sum(), 1e-12))
        train_appearance = pca.transform(train_pixels) * scale
        test_appearance = pca.transform(test_pixels) * scale
    elif appearance == "none":
        train_appearance, test_appearance = np.zeros((len(train), 0)), np.zeros((len(test), 0))
    else:
        raise ValueError(f"unknown appearance mode {appearance!r}, use 'hog', 'pca' or 'none'")

    train_feats = np.hstack([geometry(train), train_appearance])
    test_feats = np.hstack([geometry(test), test_appearance])

    # k-NN vote: every neighbour votes for its label with its inverse distance, times the class weight of its label.
    # The vote is done here rather than in KNeighborsClassifier so that each weight is tied to its neighbour by index
    label_index = {label: a for a, label in enumerate(labels)}
    train_label_index = np.array([label_index[label] for label in train_labels])
    train_weight = class_balance_weights(train_labels, labels, label_balance)[train_label_index]

    nn = NearestNeighbors(n_neighbors=min(k, len(train))).fit(train_feats)
    dist, neighbours = nn.kneighbors(test_feats)  # shape (n_test, n_neighbours), sorted by distance

    # inverse distance as in KNeighborsClassifier(weights="distance"): if a query has zero distance neighbours
    # (exact matches), only they vote, with equal weight
    with np.errstate(divide="ignore"):
        vote = 1.0 / dist
    exact = np.isinf(vote)
    exact_row = exact.any(axis=1)
    vote[exact_row] = exact[exact_row]
    vote *= train_weight[neighbours]

    # sum the votes per label, U[p, a] = sum of the votes of neighbours of box p with label labels[a]
    U = np.zeros((len(test), len(labels)))
    np.add.at(U, (np.arange(len(test))[:, None], train_label_index[neighbours]), vote)
    U /= U.sum(axis=1, keepdims=True)

    # smoothing keeps labels without neighbours possible (finite log probability)
    U = (U + smoothing) / (1 + len(labels) * smoothing)
    return np.log(U), labels