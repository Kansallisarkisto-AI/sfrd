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
# and PCA appearance features are replaced with HoG (with a warning) when there are too few training boxes.
#
# The k-NN unary potential is refined by a GradientBoostingClassifier with the k-NN as its init estimator, on token
# shape and fastText features (fasttext-modern) of each box and its nearest left and top neighbours, see UnaryModel.
# Boxes may have a "text" (missing text counts as empty).

import os
import re
import warnings
from contextlib import contextmanager

import cv2
import numpy as np
from conjugate.distributions import NormalInverseGamma, StudentT
from conjugate.models import normal, normal_predictive
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from sklearn.neighbors import NearestNeighbors

from scipy.stats import gaussian_kde


# label of OCR units that belong to no field
BACKGROUND_LABEL = "background"

# multiplier weights for the k-NN features in unary_potential()
# x, y, w, h are relative to page size. Appearance features have roughly unit scale: HoG vectors are block normalized,
# PCA features are whitened and then globally rescaled to unit total variance. Only the weight of the chosen appearance mode is used.
# y is weighted down because line item rows move vertically (the table can also start at a different height on
# different pages). Position differences are ~0.01-0.1, so appearance weights are small.
# Defaults were chosen on raw VRDU ad-buy form pages (tokens, default crop window, label_balance 0.5;
# the PCA weight was chosen without label balance)
DEFAULT_KNN_WEIGHTS = {"x": 1.0, "y": 1.0, "w": 1.0, "h": 1.0, "hog": 0.4, "pca": 0.1}

# GradientBoostingClassifier parameters of the refinement of the k-NN unary potential (see UnaryModel). The
# multiclass GBDT grows one tree per label per stage, so splits look at a random sqrt-sized subset of the features
# and every tree at half of the boxes to keep fitting time reasonable.
# n_estimators is an upper bound: n_iter_no_change, validation_fraction and tol are the early stopping parameters
# with the same meaning as in GradientBoostingClassifier, but UnaryModel does the stopping itself, on a validation
# split by training page (see UnaryModel._fit_gbdt()). n_iter_no_change None turns early stopping off.
DEFAULT_GBDT_PARAMS = {"n_estimators": 500, "learning_rate": 0.1, "max_depth": 3, "subsample": 0.5,
                       "max_features": "sqrt", "random_state": 0,
                       "n_iter_no_change": 10, "validation_fraction": 0.2, "tol": 1e-4}

# number of PCA components the fastText vectors are reduced to before the GBDT (fitted on the training boxes'
# vectors), None keeps the full vectors
DEFAULT_TEXT_COMPONENTS = 32

# environment variable with the fastText model (path of a .bin, or a language code to download) used when
# UnaryModel gets no fasttext_model
FASTTEXT_MODEL_ENV = "SFRD_FASTTEXT_MODEL"

# language of the pretrained Common Crawl fastText model downloaded when there is no other model (see load_fasttext())
DEFAULT_FASTTEXT_LANG = "en"

# environment variable with the folder of downloaded fastText models (see fasttext_cache_dir())
FASTTEXT_DIR_ENV = "SFRD_FASTTEXT_DIR"

# prior std of line item offsets [dx, dy] relative to page size, used when a pair has few samples.
# x: median spread of pairs with >= 5 samples in VRDU ad-buy forms (~0.015). y: spreads inside a row are tiny,
# so the prior is the min_std floor, leaving room for residual misalignment
PRIOR_OFFSET_STD = (0.015, 0.005)

# prior pseudo-count of the mean of in-line-item offsets. The normal-inverse-gamma prior needs one, but the mean
# should be the sample mean (there is no sensible prior location for it), so it is negligible
FLAT_MEAN_PRIOR_WEIGHT = 1e-9


def pooled_line_items(pooled_training_annotations):
    """All line items of all training pages in one list"""
    return [item for ann in pooled_training_annotations for item in ann["line_items"]]


def min_line_item_fields(pooled_training_annotations):
    """Smallest number of distinct fields in a training line item (0 if there are no line items)"""
    return min((len({box["label"] for box in item}) for item in pooled_line_items(pooled_training_annotations)),
               default=0)


def field_frequencies(pooled_training_annotations):
    """
    {line item label: (number of training line items with the label, number of training line items of its kind)}.
    Line items of one kind are those whose labels are linked by co-occurring in some training line item (e.g. the real
    line items of a VRDU form and the standard field line item of the standarditem mode are different kinds), so a
    field is only counted against the line items it could have been in.
    """
    items = [{box["label"] for box in item} for item in pooled_line_items(pooled_training_annotations)]
    items = [labels for labels in items if labels]
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for labels in items:
        first, *rest = labels
        for label in rest:
            parent[find(label)] = find(first)
    with_label, of_kind = {}, {}
    for labels in items:
        kind = find(next(iter(labels)))
        of_kind[kind] = of_kind.get(kind, 0) + 1
        for label in labels:
            with_label[label] = with_label.get(label, 0) + 1
    return {label: (count, of_kind[find(label)]) for label, count in with_label.items()}


def field_skip_penalties(pooled_training_annotations, skip_penalty=5.0, prior_weight=1.0):
    """
    Per field skip penalties for fit_model(skip_penalty=...): skip_penalty times the smoothed fraction of the training
    line items (of the field's kind, see field_frequencies()) that have the field,
        penalty = skip_penalty * (n_with + prior_weight) / (n_kind + prior_weight)
    A field that every training line item has keeps (nearly) the full skip_penalty, so forms with complete line items
    behave as with a single penalty, while a field that most training line items lack (e.g. an optional signer title,
    or a standard field that is only on another page) is cheap to leave out, instead of being filled with whatever
    unit fits best. prior_weight pseudo-line items that have the field pull small samples towards the full penalty
    (0 = raw fractions).
    """
    if prior_weight < 0:
        raise ValueError(f"prior_weight must be >= 0, got {prior_weight}")
    return {label: skip_penalty * (n_with + prior_weight) / (n_kind + prior_weight) if n_kind + prior_weight > 0
            else skip_penalty
            for label, (n_with, n_kind) in field_frequencies(pooled_training_annotations).items()}


def label_list(pooled_training_annotations):
    """Sorted labels of training boxes (including BACKGROUND_LABEL if present), the label axis of the unary potential"""
    return sorted({box["label"] for ann in pooled_training_annotations for box in ann["boxes"]})


def _normal_predictive(d, w, prior):
    """
    Posterior predictive (conjugate-models StudentT, per axis) of the samples d (n, 2) with weights w (n,) under the
    NormalInverseGamma prior, or the prior predictive if there are no samples. The weights enter the sufficient
    statistics (weighted sums and a fractional n = sum of weights), which is the normal-inverse-gamma update of the
    power likelihood prod_i N(d_i | mu, sigma^2) ** w_i: sample i counts as w_i samples, also in the degrees of freedom.
    """
    if len(d) == 0:
        return normal_predictive(distribution=prior)
    posterior = normal(x_total=w @ d, x2_total=w @ d ** 2, n=w.sum(), prior=prior)
    return normal_predictive(distribution=posterior)


def pairwise_offset_distributions(pooled_line_items, min_std=0.005, prior_std=PRIOR_OFFSET_STD, prior_weight=2):
    """
    Learn the distribution of x and y offset between transitions inside line items, two independent univariate
    distributions (diagonal variance)

    pooled_line_items: list of line items, each a list of dicts with "label", "x" and "y" (relative position inside page)

    Returns: {(label_a, label_b): StudentT} (conjugate-models posterior predictive) with mu, sigma arrays [dx, dy] of
    the offset b - a and scalar degrees of freedom nu, for all possible pairs inside line items, including pairs of
    units with the same label (e.g. words of one field). .dist is a scipy t, .dist.logpdf(d) gives the log density
    of each axis for d of shape (..., 2).
    (uses canonical order inside line item so pairs are only made in the forward direction, with two for loops, for i in range (0,n): for j in range(i+1,n))
    Each axis is the posterior predictive of a normal likelihood with a normal-inverse-gamma prior (conjugate-models
    normal() and normal_predictive()): the variance prior is max(prior_std, min_std) worth prior_weight
    pseudo-samples, the mean has a negligible prior (FLAT_MEAN_PRIOR_WEIGHT), so the location is the sample mean.
    With n samples of the pair (unweighted):
        sigma^2 = (n + 1) / n * (n * fitted_std^2 + prior_weight * prior_std^2) / (n + prior_weight),  nu = n + prior_weight
    (fitted_std^2 is the ddof=0 variance), so a pair seen once gets a wide, heavy tailed distribution near the prior
    and many samples approach a normal distribution. sigma is not floored. prior_weight must be > 0.
    """
    if prior_weight <= 0:
        raise ValueError(f"prior_weight must be > 0 for a proper normal-inverse-gamma prior, got {prior_weight}")
    prior_var = np.maximum(np.asarray(prior_std, dtype=float), min_std) ** 2
    prior = NormalInverseGamma(mu=np.zeros(2), nu=FLAT_MEAN_PRIOR_WEIGHT, alpha=prior_weight / 2,
                               beta=prior_weight * prior_var / 2)

    offsets = {}
    for item in pooled_line_items:
        for i in range(len(item)):
            for j in range(i + 1, len(item)):
                a, b = item[i], item[j]
                offsets.setdefault((a["label"], b["label"]), []).append((b["x"] - a["x"], b["y"] - a["y"]))

    distributions = {}
    for pair, d in offsets.items():
        d = np.array(d, dtype=float)
        distributions[pair] = _normal_predictive(d, np.ones(len(d)), prior)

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
                                    pairs=None, line_item_weights=True):
    """
    Null model of the pairwise potential: distribution of the offset b - a between a box with label_a and a
    box with label_b that are in DIFFERENT line items of the same training page. pairwise_potential() subtracts its
    log density from the in-line-item log density, so the potential is a log likelihood ratio,
    log p(offset | same item) - log p(offset | different items), as in Fellegi-Sunter record linkage.

    Samples: for each training page, each ordered pair of different line items (item_i, item_j), and each box a in
    item_i and box b in item_j with (a.label, b.label) allowed, the offset b - a. Both orders of the two items are
    used, because line items have no canonical order relative to each other. Background OCR tokens are not used.

    line_item_weights: weight every sample of a page with m line items by 1 / (m - 1). Each label pair gets about
    m (m - 1) offsets from the page, but every box is reused in about m - 1 of them (once per other line item), so
    unweighted the null would count the page as m (m - 1) independent samples and get far more degrees of freedom
    (lighter tails) than the same-item side. With the weights a page counts as about m samples per label pair. This
    is the pairwise composite likelihood weight 1 / (n_i - 1) for clusters of size n_i (Zhao and Joe 2005;
    Varin, Reid and Firth, "An overview of composite likelihood methods", Statistica Sinica 2011).

    Each axis is the posterior predictive of a normal likelihood with a conjugate normal-inverse-gamma prior
    (conjugate-models normal() and normal_predictive()) centered on the shared null (all pairs' samples pooled,
    weighted), worth w = prior_weight samples: mu = shared_mean, nu = w, alpha = w / 2, beta = w * shared_std^2 / 2.
    With W = sum of the pair's sample weights, the posterior point estimates are
        mean  = (w * shared_mean + W * fitted_mean) / (w + W)
        std^2 = (w * shared_std^2 + W * fitted_std^2 + w * W / (w + W) * (fitted_mean - shared_mean)^2) / (w + W)
    (weighted, ddof=0; Gelman et al., Bayesian Data Analysis, 3rd ed., eq. 3.7 with kappa_0 = nu_0 = w; Murphy,
    "Conjugate Bayesian analysis of the Gaussian distribution", 2007), and the predictive is a Student-t with that
    location, scale std * sqrt((w + W + 1) / (w + W)) and nu = w + W degrees of freedom.
    A pair never seen across line items gets the predictive of the prior. shared_std is at least min_std. With fewer
    than two samples in total (no training page has two line items), the shared null is mean 0 and std fallback_std.
    prior_weight must be > 0.

    pairs: allowed_pairs(pooled_training_annotations), if already computed

    Returns: {(label_a, label_b): StudentT} (conjugate-models posterior predictive) with mu, sigma arrays [dx, dy] and
    scalar degrees of freedom nu, for every allowed pair.
    """
    if prior_weight <= 0:
        raise ValueError(f"prior_weight must be > 0 for a proper normal-inverse-gamma prior, got {prior_weight}")
    pairs = allowed_pairs(pooled_training_annotations) if pairs is None else pairs
    pair_list = list(pairs)
    # vectorized per page, in the order of the loops for i, item_a / for j, item_b / for a in item_a / for b in item_b
    line_labels = sorted({label for pair in pairs for label in pair})
    label_index = {label: k for k, label in enumerate(line_labels)}
    pair_index = np.full((len(line_labels), len(line_labels)), -1)
    for k, (a, b) in enumerate(pair_list):
        pair_index[label_index[a], label_index[b]] = k
    page_samples = []  # (pair index, dx, dy, weight) arrays of each page
    for ann in pooled_training_annotations:
        m = len(ann["line_items"])
        if m < 2:
            continue  # no pairs of different line items on this page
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
        pair_ids = pair_index[label[a], label[b]]
        w = np.full(len(a), 1.0 / (m - 1) if line_item_weights else 1.0)
        page_samples.append((pair_ids, x[b] - x[a], y[b] - y[a], w))

    offsets = {pair: (np.zeros((0, 2)), np.zeros(0)) for pair in pair_list}
    if page_samples:
        pair_ids, dxs, dys, ws = (np.concatenate(column) for column in zip(*page_samples))
        by_pair = np.argsort(pair_ids, kind="stable")  # pages in order, samples in order inside each pair
        pair_ids, d, ws = pair_ids[by_pair], np.stack([dxs[by_pair], dys[by_pair]], axis=1), ws[by_pair]
        bounds = np.searchsorted(pair_ids, np.arange(len(pair_list) + 1))
        for k, pair in enumerate(pair_list):
            offsets[pair] = (d[bounds[k]:bounds[k + 1]], ws[bounds[k]:bounds[k + 1]])

    pooled = np.concatenate([d for d, _ in offsets.values()]) if offsets else np.zeros((0, 2))
    pooled_w = np.concatenate([w for _, w in offsets.values()]) if offsets else np.zeros(0)
    if len(pooled) >= 2:
        shared_mean = pooled_w @ pooled / pooled_w.sum()
        shared_std = np.maximum(np.sqrt(pooled_w @ (pooled - shared_mean) ** 2 / pooled_w.sum()), min_std)
    else:
        shared_mean, shared_std = np.zeros(2), np.full(2, fallback_std)
    prior = NormalInverseGamma(mu=shared_mean, nu=prior_weight, alpha=prior_weight / 2,
                               beta=prior_weight * shared_std ** 2 / 2)

    return {pair: _normal_predictive(d, w, prior) for pair, (d, w) in offsets.items()}


def pairwise_potential(test_annotation, pooled_training_annotations, min_std=0.005,
                       prior_std=PRIOR_OFFSET_STD, prior_weight=2, null_prior_weight=2, df="predictive", line_item_weights=True):
    """
    Pairwise potentials between allowed pairs in test_annotation, based on line items in pooled training annotations.

    P[p, q] is the log likelihood ratio of the offset d = (dx, dy) from box p (with label_a) to box q (with label_b):
        P = log p(d | same line item) - log p(d | different line items)
    with both densities products of two univariate Student-t distributions (x and y independent), with the location
    and scale of the conjugate-models posterior predictives: same-item from pairwise_offset_distributions(), null
    (boxes with the same labels in different line items) from background_offset_distributions().
    P > 0 means the offset is evidence for p and q being in the same line item, P < 0 evidence against.

    df: degrees of freedom of the t's.
        "predictive" (default): each side's own predictive df, the pdfs exactly as conjugate-models gives them. If the null
            has more degrees of freedom on an axis, P grows without bound (logarithmically) far along that axis.
        None: one common df per pair, the smaller of the two predictives' df (the side with fewer
            effective samples). With the same df nu on both sides, far from both means each axis contributes
            nu * log(sigma_same / sigma_null) to P, so P is bounded above and below. That limit is positive on an
            axis where the null is narrower than the same-item distribution (e.g. x: column jitter), and grows
            with nu, which is why Gaussians (nu -> infinity) are unbounded there.
        a number: that common df for every pair (smaller is more robust, larger approaches Gaussians).
    prior_weight, null_prior_weight: pseudo-sample weights of the same-item and null priors, both must be > 0
    line_item_weights: weight null samples by 1 / (m - 1) for a page with m line items (see
                       background_offset_distributions())

    Returns: {(label_a, label_b): P} for each allowed pair, P of shape (n_boxes, n_boxes).
    """
    return fit_pairwise(pooled_training_annotations, min_std=min_std, prior_std=prior_std,
                        prior_weight=prior_weight, null_prior_weight=null_prior_weight, df=df,
                        line_item_weights=line_item_weights)(test_annotation)


def fit_pairwise(pooled_training_annotations, min_std=0.005, prior_std=PRIOR_OFFSET_STD, prior_weight=2,
                 null_prior_weight=2, df="predictive", line_item_weights=True):
    """
    The training side of pairwise_potential() (same keyword arguments), done once: the allowed pairs and the
    same-item and null offset distributions of every pair. Returns a function test_annotation -> potentials, the same
    as pairwise_potential(test_annotation, pooled_training_annotations, ...).
    """
    pairs = allowed_pairs(pooled_training_annotations)
    same = pairwise_offset_distributions(pooled_line_items(pooled_training_annotations),
                                         min_std, prior_std, prior_weight)
    null = background_offset_distributions(pooled_training_annotations, min_std, null_prior_weight, pairs=pairs,
                                           line_item_weights=line_item_weights)
    if isinstance(df, str) and df != "predictive":
        raise ValueError(f"unknown df {df!r}, use None, a number or 'predictive'")
    distributions = {}
    for a, b in pairs:
        same_ab, null_ab = same[(a, b)], null[(a, b)]
        if not isinstance(df, str):
            nu = min(same_ab.nu, null_ab.nu) if df is None else df
            same_ab = StudentT(mu=same_ab.mu, sigma=same_ab.sigma, nu=nu)
            null_ab = StudentT(mu=null_ab.mu, sigma=null_ab.sigma, nu=nu)
        distributions[(a, b)] = (same_ab.dist, null_ab.dist)

    def potential(test_annotation):
        boxes = test_annotation["boxes"]
        x = np.array([box["x"] for box in boxes], dtype=float)
        y = np.array([box["y"] for box in boxes], dtype=float)
        dx = np.subtract.outer(x, x).T  # dx[p, q] = x[q] - x[p]
        dy = np.subtract.outer(y, y).T  # dy[p, q] = y[q] - y[p]
        d = np.stack([dx, dy], axis=-1)  # (n_boxes, n_boxes, 2), broadcasts against the [dx, dy] parameter arrays
        potentials = {}
        for pair, (same_dist, null_dist) in distributions.items():
            P = (same_dist.logpdf(d) - null_dist.logpdf(d)).sum(axis=-1).astype(np.float32)
            np.fill_diagonal(P, -np.inf)  # no edge from a box to itself
            potentials[pair] = P
        return potentials

    potential.pairs = pairs
    return potential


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


def fasttext_cache_dir():
    """Folder of downloaded fastText models: $SFRD_FASTTEXT_DIR, else $XDG_CACHE_HOME/sfrd/fasttext (~/.cache)"""
    directory = os.environ.get(FASTTEXT_DIR_ENV)
    if directory:
        return directory
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "sfrd", "fasttext")


def download_fasttext(lang=DEFAULT_FASTTEXT_LANG, directory=None):
    """
    Path of the pretrained Common Crawl fastText model of a language (cc.<lang>.300.bin, see
    https://fasttext.cc/docs/en/crawl-vectors.html), downloaded with fasttext.util.download_model() into directory
    (default fasttext_cache_dir()) if it is not there yet. The English model is a ~4.5 GB download and ~7 GB on disk
    and in memory. The download and unpacking happen in a .download subfolder and the model is moved into place only
    when complete, so an interrupted download is never mistaken for a model (a finished .gz is reused).
    """
    import fasttext.util  # fasttext-modern

    directory = fasttext_cache_dir() if directory is None else os.fspath(directory)
    file_name = f"cc.{lang}.300.bin"
    path = os.path.join(directory, file_name)
    if os.path.isfile(path):
        return path
    work = os.path.join(directory, ".download")
    os.makedirs(work, exist_ok=True)
    partial = os.path.join(work, file_name)
    if os.path.exists(partial):
        os.remove(partial)  # left over from an interrupted unpacking
    warnings.warn(f"downloading the fastText model {file_name} (several GB) into {directory}")
    cwd = os.getcwd()
    os.chdir(work)  # download_model() writes into the current folder
    try:
        fasttext.util.download_model(lang, if_exists="ignore")
    finally:
        os.chdir(cwd)
    os.replace(partial, path)
    os.remove(partial + ".gz")
    return path


def load_fasttext(model=None):
    """
    fastText model for the GBDT text features:
        None: the model in the environment variable FASTTEXT_MODEL_ENV (a path or a language code), else the
              DEFAULT_FASTTEXT_LANG (English) Common Crawl model, downloaded once (see download_fasttext())
        False: no model (the GBDT gets only the token shape features)
        a language code such as "en" or "fi" that is not an existing file: that language's Common Crawl model,
              downloaded once
        a path: loaded with the fasttext-modern fork (import name fasttext, as upstream)
        a loaded model: returned as is
    Loaded models are cached by path.
    """
    if model is False:
        return None
    if model is None:
        model = os.environ.get(FASTTEXT_MODEL_ENV) or DEFAULT_FASTTEXT_LANG
    if not isinstance(model, (str, os.PathLike)):
        return model
    path = os.fspath(model)
    if not os.path.exists(path) and re.fullmatch(r"[a-z]{2,3}", path):
        path = download_fasttext(path)
    if path not in _FASTTEXT_MODELS:
        import fasttext  # fasttext-modern

        _FASTTEXT_MODELS[path] = fasttext.load_model(path)
    return _FASTTEXT_MODELS[path]


# loaded fastText models by path, fit_unary() is called several times with the same model (tokens and glued units)
_FASTTEXT_MODELS = {}


def token_shape(text):
    """
    Shape features of a token: fractions of uppercase letters, lowercase letters (and letters without case),
    digits and special characters (everything else), and log(1 + length). Surrounding whitespace is ignored,
    an empty token is all zeros.
    """
    text = text.strip()
    n = len(text)
    if n == 0:
        return np.zeros(5)
    upper = sum(c.isupper() for c in text)
    digit = sum(c.isdigit() for c in text)
    lower = sum(c.isalpha() and not c.isupper() for c in text)
    return np.array([upper / n, lower / n, digit / n, (n - upper - lower - digit) / n, np.log1p(n)])


def left_and_top_neighbours(boxes, image_shape, chunk=512):
    """
    Index of the nearest box to the left of and on top of every box (-1 if there is none). Distances are between box
    centers in pixels (relative coordinates times the page size from image_shape).
    Left: any box whose x (left side) is to the left of the box's left side.
    Top: any box whose vertical center is above the box's top side (a box on the same line with a slightly higher
    top is not on top).
    Rows are done in chunks so that large pages do not need full n x n distance matrices.
    """
    n = len(boxes)
    if n == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    H, W = image_shape[:2]
    x = np.array([box["x"] for box in boxes], dtype=float)
    y = np.array([box["y"] for box in boxes], dtype=float)
    w = np.array([box["w"] for box in boxes], dtype=float)
    h = np.array([box["h"] for box in boxes], dtype=float)
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    left, top = np.full(n, -1), np.full(n, -1)
    for start in range(0, n, chunk):
        p = np.arange(start, min(start + chunk, n))
        d = np.hypot(cx[None, :] - cx[p, None], cy[None, :] - cy[p, None])  # d[i, q] from box p[i] to box q
        for out, mask in ((left, x[None, :] < x[p, None]), (top, (y + h / 2)[None, :] < y[p, None])):
            dm = np.where(mask, d, np.inf)
            q = np.argmin(dm, axis=1)
            out[p] = np.where(np.isfinite(dm[np.arange(len(p)), q]), q, -1)
    return left, top


class KnnInit(ClassifierMixin, BaseEstimator):
    """
    init estimator of the GradientBoostingClassifier in UnaryModel: the k-NN label probabilities, so that the GBDT
    fits corrections to the k-NN prediction instead of starting from the label priors.

    GradientBoostingClassifier calls init.fit(X, y) and init.predict_proba(X) with its own feature matrix (token
    shape and fastText features), while the k-NN works on other features (geometry and appearance) and, on the
    training boxes, must leave out the box's own page. So UnaryModel computes the k-NN probabilities of the rows and
    hands them over with queued(proba) around every GBDT fit and predict; predict_proba returns them and only uses
    X to check that the rows match. Not thread safe: one queue per model.
    """

    def __init__(self, n_labels=2):
        self.n_labels = n_labels

    def fit(self, X, y, sample_weight=None):
        # the k-NN index is fitted by UnaryModel, the GBDT encodes y as label indices 0..n_labels - 1
        self.classes_ = np.arange(self.n_labels)
        return self

    @contextmanager
    def queued(self, proba):
        """k-NN probabilities (n_rows, n_labels) of the rows of the next GBDT fit or predict"""
        self.proba_ = np.asarray(proba, dtype=float)
        try:
            yield self
        finally:
            del self.proba_

    def predict_proba(self, X):
        proba = getattr(self, "proba_", None)
        if proba is None:
            raise RuntimeError("KnnInit.predict_proba() called without queued k-NN probabilities")
        if len(proba) != X.shape[0]:
            raise RuntimeError(f"KnnInit has k-NN probabilities of {len(proba)} rows, got {X.shape[0]} rows")
        return proba


def validation_split(y, groups, n_labels, validation_fraction, random_state=0, tries=10):
    """
    (fit rows, validation rows) for GBDT early stopping, or None if there is no usable split. Rows are split by
    group (training page) when there are at least two pages, because boxes of one page are much more alike than boxes
    of different pages (a test page is a new page), otherwise by row. The fit rows must have every label, since the
    GBDT's label axis comes from them: up to `tries` random splits are tried, page splits before row splits.
    """
    n = len(y)
    candidates = []
    if len(np.unique(groups)) >= 2:
        candidates.append(GroupShuffleSplit(n_splits=tries, test_size=validation_fraction,
                                            random_state=random_state).split(np.zeros(n), y, groups))
    if n >= 2:
        candidates.append(ShuffleSplit(n_splits=tries, test_size=validation_fraction,
                                       random_state=random_state).split(np.zeros(n)))
    for splits in candidates:
        for fit_rows, val_rows in splits:
            if len(val_rows) > 0 and len(np.unique(y[fit_rows])) == n_labels:
                return fit_rows, val_rows
    return None


class EarlyStopping:
    """
    monitor of GradientBoostingClassifier.fit(): stops when the weighted log loss on validation rows has not improved
    by more than tol for n_iter_no_change stages, like the classifier's own early stopping (the last n_iter_no_change
    stages are kept), but on validation rows chosen by the caller and with the k-NN init predictions of those rows
    given here (KnnInit can only serve the fit rows during fit).
    proba_init: init (k-NN) probabilities of the validation rows, (n_val, n_labels)
    """

    def __init__(self, X_val, y_val, w_val, proba_init, n_iter_no_change=10, tol=1e-4):
        self.X_val, self.y_val, self.w_val = X_val, y_val, w_val
        self.n_iter_no_change, self.tol = n_iter_no_change, tol
        p = np.clip(proba_init, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
        # raw predictions of the init as sklearn's losses define them, up to a per-row constant in the multiclass
        # case, which the softmax ignores
        self.raw = np.log(p[:, 1:] / (1 - p[:, 1:])) if p.shape[1] == 2 else np.log(p)
        self.best_loss, self.best_stage, self.scores = np.inf, -1, []

    def loss(self):
        if self.raw.shape[1] == 1:
            p1 = 1 / (1 + np.exp(-self.raw[:, 0]))
            p = np.stack([1 - p1, p1], axis=1)
        else:
            e = np.exp(self.raw - self.raw.max(axis=1, keepdims=True))
            p = e / e.sum(axis=1, keepdims=True)
        p_true = np.maximum(p[np.arange(len(p)), self.y_val], 1e-300)
        return -(self.w_val @ np.log(p_true)) / self.w_val.sum()

    def __call__(self, i, estimator, local_vars):
        for k, tree in enumerate(estimator.estimators_[i]):
            self.raw[:, k] += estimator.learning_rate * tree.predict(self.X_val)
        loss = self.loss()
        self.scores.append(loss)
        if loss < self.best_loss - self.tol:
            self.best_loss, self.best_stage = loss, i
        return i - self.best_stage >= self.n_iter_no_change


def unary_potential(test_annotation, pooled_training_annotations, k=3, weights=None, appearance="pca",
                    crop_box=(0.3, 0.06), crop_size=(64, 16), hog_cell=8, pca_components=16, min_pca_samples=32,
                    smoothing=0.01, label_balance=1.0, refine=True, fasttext_model=None,
                    text_components=DEFAULT_TEXT_COMPONENTS, gbdt_params=None):
    """
    Calculate unary potential for different possible labels of bounding boxes in test_annotation based on k-NN to the
    training annotation, refined by gradient boosting on text features

    k-NN features: top left location (x, y), width and height (w, h) and appearance of a fixed size image crop around
    the box (see box_crop()), each multiplied by its weight (weights overrides DEFAULT_KNN_WEIGHTS key by key).
    appearance: "hog" (no fitting, works with any number of training boxes),
                "pca" (default, PCA fitted on training crops, falls back to HoG with a warning if there are fewer than
                min_pca_samples training boxes) or "none"
    label_balance: optional inverse class size weighting of the neighbour votes (see class_balance_weights()).
                   0 (default) is plain inverse distance k-NN. With label_balance > 0 every neighbour's vote is also
                   multiplied by (size of its label) ** -label_balance, so that the dominant BACKGROUND_LABEL (and
                   other frequent labels) do not outvote rare fields just by being more numerous. The same weights
                   are the sample weights of the GBDT refinement.
    refine: refine the k-NN probabilities with a GradientBoostingClassifier whose init is the k-NN (see UnaryModel).
            Needs at least two labels, otherwise the k-NN is used as is.
    fasttext_model: fastText model for the GBDT word vector features (see load_fasttext()): a loaded model, a path
                    of a .bin, a language code ("en") to download that language's Common Crawl model once, or None
                    (default) for $SFRD_FASTTEXT_MODEL, else the English model, downloaded once into
                    fasttext_cache_dir(). False: no word vectors, the GBDT gets only the token shape features.
    text_components: reduce the fastText vectors to this many PCA components (fitted on the training boxes'
                     vectors) before the GBDT, None keeps the full vectors
    gbdt_params: GradientBoostingClassifier parameters, override DEFAULT_GBDT_PARAMS key by key. Early stopping is
                 on by default (n_iter_no_change, validation_fraction, tol, done on a split by training page, see
                 UnaryModel), n_iter_no_change None turns it off

    Returns: (U, labels) where U[p, a] is the log probability of box p having label labels[a], shape (n_boxes, n_labels)
    """
    return fit_unary(pooled_training_annotations, k=k, weights=weights, appearance=appearance, crop_box=crop_box,
                     crop_size=crop_size, hog_cell=hog_cell, pca_components=pca_components,
                     min_pca_samples=min_pca_samples, smoothing=smoothing, label_balance=label_balance,
                     refine=refine, fasttext_model=fasttext_model, text_components=text_components,
                     gbdt_params=gbdt_params)(test_annotation)


def fit_unary(pooled_training_annotations, **kwargs):
    """
    The training side of unary_potential() (same keyword arguments), done once: training crops, appearance features
    (and PCA), the k-NN index, the vote weights and the GBDT refinement. Returns a UnaryModel; model(test_annotation)
    gives the same (U, labels) as unary_potential(test_annotation, pooled_training_annotations, **kwargs).
    """
    return UnaryModel(pooled_training_annotations, **kwargs)


class UnaryModel:
    """
    Fitted unary potential, see fit_unary()

    The k-NN label probabilities are refined by a GradientBoostingClassifier with the k-NN as its init estimator
    (KnnInit): the GBDT starts from the k-NN log odds and its trees add corrections learned from text features of
    each box, of the nearest box to its left and of the nearest box on top of it (see left_and_top_neighbours()).
    The features of each of the three boxes are the token shape (token_shape()) and the fastText vector of its text
    (word vector, sentence vector for units with whitespace), by default reduced to text_components dimensions with
    a PCA fitted on the training boxes' vectors; the two neighbours also get a 0/1 present flag (absent neighbours
    are all zeros).
    Early stopping: validation_fraction of the training pages (of the boxes, with one training page) is held out,
    keeping every label in the fit part, and boosting stops when the weighted validation log loss has not improved
    by tol for n_iter_no_change stages (EarlyStopping). The GBDT is fitted on the rest; n_estimators is the upper
    bound. If no split keeps every label in the fit part, it is fitted on all boxes without early stopping.
    For the GBDT training rows the k-NN probabilities are out of fold: each training page's boxes are voted on by the
    other training pages only (with one training page, leave one box out), as the k-NN of a test page never sees the
    page itself. Without that, every training box is its own exact match and the GBDT would learn nothing.
    """

    def __init__(self, pooled_training_annotations, k=3, weights=None, appearance="pca", crop_box=(0.3, 0.06),
                 crop_size=(64, 16), hog_cell=8, pca_components=16, min_pca_samples=32, smoothing=0.01,
                 label_balance=1.0, refine=True, fasttext_model=None, text_components=DEFAULT_TEXT_COMPONENTS,
                 gbdt_params=None):
        if label_balance < 0:
            raise ValueError(f"label_balance must be >= 0, got {label_balance}")
        if text_components is not None and text_components < 1:
            raise ValueError(f"text_components must be None or >= 1, got {text_components}")
        gbdt_params = {**DEFAULT_GBDT_PARAMS, **(gbdt_params or {})}
        self.text_components = text_components
        self.weights = weights = {**DEFAULT_KNN_WEIGHTS, **(weights or {})}
        self.labels = labels = label_list(pooled_training_annotations)
        self.crop_box, self.crop_size, self.hog_cell, self.smoothing = crop_box, crop_size, hog_cell, smoothing
        self.k = k
        self.gbdt = None

        # training boxes are all labeled boxes of the training pages, including background
        train = [(ann["image"], box) for ann in pooled_training_annotations for box in ann["boxes"]]
        self.n_train = len(train)
        if not train:
            self.nn = None
            return
        train_labels = [box["label"] for _, box in train]
        train_crops = [box_crop(image, box, crop_box, crop_size) for image, box in train]

        if appearance == "pca" and len(train) < min_pca_samples:
            warnings.warn(f"{len(train)} training boxes is too few for PCA (min_pca_samples={min_pca_samples}), "
                          "using HOG features instead")
            appearance = "hog"
        self.appearance = appearance

        if appearance == "hog":
            train_appearance = hog_features(train_crops, crop_size, hog_cell) * weights["hog"]
        elif appearance == "pca":
            # PCA fitted on training crops, scaled so that the PCA features have unit total variance
            train_pixels = np.array([crop.ravel() / 255.0 for crop in train_crops])
            # seeded: with many crops sklearn picks the randomized SVD solver, unseeded results differ run to run
            self.pca = PCA(n_components=min(pca_components, len(train)), whiten=True,
                           random_state=0).fit(train_pixels)
            self.pca_scale = weights["pca"] / np.sqrt(max(self.pca.explained_variance_.sum(), 1e-12))
            train_appearance = self.pca.transform(train_pixels) * self.pca_scale
        elif appearance == "none":
            train_appearance = np.zeros((len(train), 0))
        else:
            raise ValueError(f"unknown appearance mode {appearance!r}, use 'hog', 'pca' or 'none'")

        train_feats = np.hstack([self._geometry(train), train_appearance])

        # k-NN vote: every neighbour votes for its label with its inverse distance, times the class weight of its
        # label. The vote is done here rather than in KNeighborsClassifier so that each weight is tied to its
        # neighbour by index
        label_index = {label: a for a, label in enumerate(labels)}
        self.train_label_index = np.array([label_index[label] for label in train_labels])
        self.train_weight = class_balance_weights(train_labels, labels, label_balance)[self.train_label_index]
        self.nn = NearestNeighbors(n_neighbors=min(k, len(train))).fit(train_feats)

        if refine and len(labels) >= 2:
            train_page = np.array([i for i, ann in enumerate(pooled_training_annotations) for _ in ann["boxes"]])
            self._fit_gbdt(pooled_training_annotations, train_feats, train_page, fasttext_model, gbdt_params)

    def _geometry(self, boxes):
        w = self.weights
        return np.array([[box["x"] * w["x"], box["y"] * w["y"], box["w"] * w["w"], box["h"] * w["h"]]
                         for _, box in boxes])

    def _vote(self, dist, neighbours):
        """Smoothed k-NN label probabilities (n_queries, n_labels) from kneighbors() output"""
        n_labels = len(self.labels)
        # inverse distance as in KNeighborsClassifier(weights="distance"): if a query has zero distance neighbours
        # (exact matches), only they vote, with equal weight
        with np.errstate(divide="ignore"):
            vote = 1.0 / dist
        exact = np.isinf(vote)
        exact_row = exact.any(axis=1)
        vote[exact_row] = exact[exact_row]
        vote *= self.train_weight[neighbours]

        # sum the votes per label, U[p, a] = sum of the votes of neighbours of box p with label labels[a]
        U = np.zeros((len(dist), n_labels))
        np.add.at(U, (np.arange(len(dist))[:, None], self.train_label_index[neighbours]), vote)
        total = U.sum(axis=1, keepdims=True)
        # a query without neighbours (out of fold with a single training box) gets the uniform distribution
        U = np.divide(U, total, out=np.full_like(U, 1.0 / n_labels), where=total > 0)

        # smoothing keeps labels without neighbours possible (finite log probability)
        return (U + self.smoothing) / (1 + n_labels * self.smoothing)

    def _out_of_fold_proba(self, train_feats, train_page):
        """
        k-NN probabilities of the training boxes without their own page (leave one page out), or without the box
        itself (leave one out) if there is only one training page
        """
        n = len(train_feats)
        proba = np.full((n, len(self.labels)), 1.0 / len(self.labels))
        pages = np.unique(train_page)
        if len(pages) > 1:
            for page in pages:
                rows = train_page == page
                others = np.flatnonzero(~rows)
                nn = NearestNeighbors(n_neighbors=min(self.k, len(others))).fit(train_feats[others])
                dist, neighbours = nn.kneighbors(train_feats[rows])
                proba[rows] = self._vote(dist, others[neighbours])
        elif n > 1:
            kk = min(self.k, n - 1)
            dist, neighbours = NearestNeighbors(n_neighbors=kk + 1).fit(train_feats).kneighbors(train_feats)
            # drop the box itself, or the farthest neighbour if exact duplicates pushed the box out of its own list
            is_self = neighbours == np.arange(n)[:, None]
            drop = np.where(is_self.any(axis=1), is_self.argmax(axis=1), kk)
            keep = np.ones_like(is_self)
            keep[np.arange(n), drop] = False
            proba = self._vote(dist[keep].reshape(n, kk), neighbours[keep].reshape(n, kk))
        else:
            proba = (proba + self.smoothing) / (1 + len(self.labels) * self.smoothing)
        return proba

    def _fit_gbdt(self, pooled_training_annotations, train_feats, train_page, fasttext_model, gbdt_params):
        gbdt_params = dict(gbdt_params)
        # early stopping is done here (validation split by page, k-NN init of the validation rows), not by
        # GradientBoostingClassifier, whose own split would not match the k-NN probabilities queued in KnnInit
        n_iter_no_change = gbdt_params.pop("n_iter_no_change", None)
        validation_fraction = gbdt_params.pop("validation_fraction", 0.1)
        tol = gbdt_params.pop("tol", 1e-4)

        self.fasttext = load_fasttext(fasttext_model)
        self._text_vectors = {}
        self.text_pca = None
        if self.fasttext is not None and self.text_components is not None:
            vectors = np.array([self._text_vector(box.get("text", ""))
                                for ann in pooled_training_annotations for box in ann["boxes"]])
            n_components = min(self.text_components, *vectors.shape)
            # seeded: with many vectors sklearn picks the randomized SVD solver
            self.text_pca = PCA(n_components=n_components, random_state=0).fit(vectors)

        X = np.vstack([self._text_features(ann) for ann in pooled_training_annotations])
        y, w = self.train_label_index, self.train_weight
        proba = self._out_of_fold_proba(train_feats, train_page)
        self.knn_init = KnnInit(n_labels=len(self.labels))
        self.gbdt = GradientBoostingClassifier(init=self.knn_init, n_iter_no_change=None, **gbdt_params)

        split = None
        if n_iter_no_change is not None:
            split = validation_split(y, train_page, len(self.labels), validation_fraction,
                                     random_state=gbdt_params.get("random_state"))
            if split is None:
                warnings.warn("no validation split keeps every label in the GBDT fit rows, "
                              "fitting the GBDT without early stopping")
        if split is None:
            fit_rows, monitor = np.arange(len(y)), None
        else:
            fit_rows, val_rows = split
            monitor = EarlyStopping(X[val_rows], y[val_rows], w[val_rows], proba[val_rows], n_iter_no_change, tol)
        with self.knn_init.queued(proba[fit_rows]):
            self.gbdt.fit(X[fit_rows], y[fit_rows], sample_weight=w[fit_rows], monitor=monitor)
        self.early_stopping = monitor
        if not np.array_equal(self.gbdt.classes_, np.arange(len(self.labels))):
            raise RuntimeError("GBDT classes do not match the unary label axis")

    def _text_vector(self, text):
        """fastText vector of a text (cached): word vector, or sentence vector if it has whitespace inside"""
        text = " ".join(text.split())
        vector = self._text_vectors.get(text)
        if vector is None:
            if self.fasttext is None:
                vector = np.zeros(0, dtype=np.float32)
            elif not text:
                vector = np.zeros(self.fasttext.get_dimension(), dtype=np.float32)
            elif " " in text:
                vector = np.asarray(self.fasttext.get_sentence_vector(text), dtype=np.float32)
            else:
                vector = np.asarray(self.fasttext.get_word_vector(text), dtype=np.float32)
            self._text_vectors[text] = vector
        return vector

    def _text_features(self, annotation):
        """
        GBDT features of every box of the page: shape and (reduced) fastText vector of the box, of the nearest box
        to its left and of the nearest box on top, the neighbours with a present flag
        """
        boxes = annotation["boxes"]
        texts = [box.get("text", "") for box in boxes]
        shape = np.array([token_shape(text) for text in texts]).reshape(len(boxes), -1)
        vectors = np.array([self._text_vector(text) for text in texts]).reshape(len(boxes), -1)
        if self.text_pca is not None and len(boxes):
            vectors = self.text_pca.transform(vectors)
        own = np.hstack([shape, vectors]).astype(np.float32)
        left, top = left_and_top_neighbours(boxes, annotation["image"].shape)
        parts = [own]
        for neighbour in (left, top):
            present = neighbour >= 0
            parts += [present[:, None].astype(np.float32), own[np.maximum(neighbour, 0)] * present[:, None]]
        return np.hstack(parts).astype(np.float32)

    def __call__(self, test_annotation):
        labels = self.labels
        test = [(test_annotation["image"], box) for box in test_annotation["boxes"]]
        if not test:
            return np.zeros((0, len(labels))), labels
        if self.nn is None:
            raise ValueError("no training boxes")
        test_crops = [box_crop(image, box, self.crop_box, self.crop_size) for image, box in test]
        if self.appearance == "hog":
            test_appearance = hog_features(test_crops, self.crop_size, self.hog_cell) * self.weights["hog"]
        elif self.appearance == "pca":
            test_pixels = np.array([crop.ravel() / 255.0 for crop in test_crops])
            test_appearance = self.pca.transform(test_pixels) * self.pca_scale
        else:
            test_appearance = np.zeros((len(test), 0))
        test_feats = np.hstack([self._geometry(test), test_appearance])

        dist, neighbours = self.nn.kneighbors(test_feats)  # shape (n_test, n_neighbours), sorted by distance
        U = self._vote(dist, neighbours)

        if self.gbdt is not None:
            # the GBDT starts from the k-NN probabilities (its init) and adds its trees' corrections
            with self.knn_init.queued(U):
                U = self.gbdt.predict_proba(self._text_features(test_annotation))
            U = (U + self.smoothing) / (1 + len(labels) * self.smoothing)
        return np.log(U), labels
