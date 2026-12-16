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
# The k-NN unary potential is refined by a LightGBM GBDT that starts from the k-NN (init_score), on text, layout,
# k-NN context and template text features of each box and its neighbours (word vectors: fastText vectors via
# staticvectors), see UnaryModel and GBDT_FEATURE_GROUPS.
# Boxes may have a "text" (missing text counts as empty).

import os
import re
import warnings

import cv2
import numpy as np
from conjugate.distributions import NormalInverseGamma, StudentT
import lightgbm as lgb
from conjugate.models import normal, normal_predictive
from sklearn.decomposition import PCA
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

# LightGBM parameters of the refinement of the k-NN unary potential (see UnaryModel), passed to lightgbm.train().
# Besides LightGBM's own parameters (https://lightgbm.readthedocs.io/en/latest/Parameters.html):
#   num_boost_round: upper bound of the boosting rounds
#   early_stopping_rounds: stop when the validation multi_logloss (binary_logloss with two labels) has not improved
#                          by min_delta for this many rounds, None turns early stopping off
#   validation_fraction: share of the training pages held out for early stopping (of the boxes, with one page)
# objective and num_class are set from the labels.
# A smaller learning rate with more patience than LightGBM's usual settings: with the default 0.1 / 10 the
# refinement stopped after ~12 rounds on noisy held out pages, 0.05 / 30 runs ~40 rounds with a lower held out loss.
DEFAULT_GBDT_PARAMS = {"num_boost_round": 500, "learning_rate": 0.05, "num_leaves": 7, "min_data_in_leaf": 20,
                       "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 0,
                       "verbosity": -1, "early_stopping_rounds": 30, "min_delta": 1e-4, "validation_fraction": 0.2,
                       "lambda_l2": 1.0}

# number of PCA components the fastText vectors are reduced to before the GBDT (fitted on the training boxes'
# vectors), None keeps the full vectors
DEFAULT_TEXT_COMPONENTS = None

# environment variable with the word vector model (a staticvectors model folder or Hugging Face Hub id) used when
# UnaryModel gets no fasttext_model
FASTTEXT_MODEL_ENV = "SFRD_FASTTEXT_MODEL"

# staticvectors model used when there is no other model: quantized fastText wiki-news-300d-1M-subword vectors
DEFAULT_STATICVECTORS_MODEL = "neuml/fasttext-quantized"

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


class StaticVectorsText:
    """
    fastText-style word and sentence vectors of a staticvectors model (https://github.com/neuml/staticvectors), e.g.
    the quantized wiki-news-300d-1M-subword vectors. A word in the vocabulary gets its vector, an out of vocabulary
    word the mean of its character n-grams that are in the vocabulary (as staticvectors' lookup()), and zeros if
    none are (instead of staticvectors' random hash vector, which would be pure noise for the GBDT). A sentence vector
    is the mean of the L2 normalized word vectors, as fastText's get_sentence_vector().
    """

    def __init__(self, model):
        self.model = model
        self.dim = int(model.config["dim"])
        self._words = {}

    def get_dimension(self):
        return self.dim

    def get_word_vector(self, word):
        vector = self._words.get(word)
        if vector is None:
            m = self.model
            if word in m.tokens:
                ids = [m.tokens[word]]
            else:
                ids = [m.tokens[t] for t in m.tokenizer(word, m.config.get("minn", 3), m.config.get("maxn", 6))
                       if t in m.tokens]
            vector = (np.asarray(m.getvectors(np.array(ids)), dtype=np.float32).mean(axis=0) if ids
                      else np.zeros(self.dim, dtype=np.float32))
            self._words[word] = vector
        return vector

    def get_sentence_vector(self, text):
        vectors = [self.get_word_vector(word) for word in text.split()]
        if not vectors:
            return np.zeros(self.dim, dtype=np.float32)
        vectors = np.array(vectors)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return (vectors / np.where(norms > 0, norms, 1)).mean(axis=0).astype(np.float32)


def load_fasttext(model=None):
    """
    Word vector model for the GBDT text features, loaded with staticvectors (see StaticVectorsText):
        None: the model in the environment variable FASTTEXT_MODEL_ENV, else DEFAULT_STATICVECTORS_MODEL
        False: no model (the GBDT gets only the token shape and layout features)
        a path of a staticvectors model folder, or a Hugging Face Hub id (downloaded by staticvectors)
        a loaded model (StaticVectorsText, a staticvectors.StaticVectors, or anything with get_dimension(),
        get_word_vector() and get_sentence_vector()): used as is
    Loaded models are cached by path.
    """
    if model is False:
        return None
    if model is None:
        model = os.environ.get(FASTTEXT_MODEL_ENV) or DEFAULT_STATICVECTORS_MODEL
    if not isinstance(model, (str, os.PathLike)):
        if hasattr(model, "get_word_vector"):
            return model
        return StaticVectorsText(model)
    path = os.fspath(model)
    if path not in _FASTTEXT_MODELS:
        from staticvectors import StaticVectors

        _FASTTEXT_MODELS[path] = StaticVectorsText(StaticVectors(path))
    return _FASTTEXT_MODELS[path]


# loaded word vector models by path, fit_unary() is called several times with the same model (tokens and glued units)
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


# feature groups of the GBDT refinement (see UnaryModel._gbdt_features()), DEFAULT_GBDT_FEATURES are the defaults:
#   "shape":    token_shape() of the box and of its neighbours (left and top, as before, plus the line neighbours)
#   "vectors":  word vectors (see load_fasttext()) of the box, of its left and of its top neighbour
#   "layout":   position and size of the box in the template frame, gaps to its neighbours, its OCR text line
#   "knn":      k-NN probabilities of the box (beside the init score), of its neighbours and the maximum over its line
#   "template": the same text at the same place on the other training pages (printed template text recurs there,
#               written content does not) and how it is labeled there, and how the text is labeled anywhere
GBDT_FEATURE_GROUPS = ("shape", "vectors", "layout", "knn", "template")
DEFAULT_GBDT_FEATURES = ("shape", "vectors", "layout", "knn", "template")

# window (dx, dy) relative to page size in which the same text on another training page counts as the same place,
# for the "template" features. Pages are aligned to the template, residual misalignment is around 0.01
TEMPLATE_WINDOW = (0.05, 0.015)


def box_arrays(boxes):
    """x, y, w, h arrays (relative) of boxes"""
    if not boxes:
        return (np.zeros(0),) * 4
    a = np.array([[box["x"], box["y"], box["w"], box["h"]] for box in boxes], dtype=float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def box_neighbours(boxes, image_shape, chunk=512):
    """
    Neighbours of every box: {"left", "top" (as left_and_top_neighbours()), "bottom" (nearest box whose vertical
    center is below the box's bottom side), "prev", "next" (nearest box on the same text line to the left / right by
    horizontal gap; same line = vertical overlap of at least half the smaller height)}: index arrays, -1 for none.
    Also "line_count" (boxes on the line, the box included), "line_rank" (boxes on its line to its left),
    "line_x0", "line_x1" (relative extent of the line).
    """
    n = len(boxes)
    out = {key: np.full(n, -1) for key in ("left", "top", "bottom", "prev", "next")}
    out.update(line_count=np.ones(n), line_rank=np.zeros(n), line_x0=np.zeros(n), line_x1=np.zeros(n))
    if n == 0:
        return out
    out["left"], out["top"] = left_and_top_neighbours(boxes, image_shape, chunk)
    H, W = image_shape[:2]
    x, y, w, h = box_arrays(boxes)
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    out["line_x0"], out["line_x1"] = x.copy(), x + w
    for start in range(0, n, chunk):
        p = np.arange(start, min(start + chunk, n))
        d = np.hypot(cx[None, :] - cx[p, None], cy[None, :] - cy[p, None])
        dm = np.where((y + h / 2)[None, :] > (y + h)[p, None], d, np.inf)
        q = np.argmin(dm, axis=1)
        out["bottom"][p] = np.where(np.isfinite(dm[np.arange(len(p)), q]), q, -1)
        overlap = np.minimum((y + h)[None, :], (y + h)[p, None]) - np.maximum(y[None, :], y[p, None])
        same = overlap >= 0.5 * np.minimum(h[None, :], h[p, None])
        same[np.arange(len(p)), p] = False
        left_of = same & (x[None, :] < x[p, None])
        right_of = same & (x[None, :] > x[p, None])
        gap_prev = np.where(left_of, x[p, None] - (x + w)[None, :], np.inf)
        gap_next = np.where(right_of, x[None, :] - (x + w)[p, None], np.inf)
        for key, gap in (("prev", gap_prev), ("next", gap_next)):
            q = np.argmin(gap, axis=1)
            out[key][p] = np.where(np.isfinite(gap[np.arange(len(p)), q]), q, -1)
        out["line_count"][p] = same.sum(axis=1) + 1
        out["line_rank"][p] = left_of.sum(axis=1)
        out["line_x0"][p] = np.minimum(x[p], np.where(same, x[None, :], np.inf).min(axis=1))
        out["line_x1"][p] = np.maximum((x + w)[p], np.where(same, (x + w)[None, :], -np.inf).max(axis=1))
    return out


def normalized_text(text):
    """Lowercase text with whitespace collapsed (key of the "template" features)"""
    return " ".join(text.split()).lower()

class TemplateTextIndex:
    """
    The training units by normalized text, for the "template" GBDT features of a unit with text t at center c:
      - fraction of the (other) training pages with t within TEMPLATE_WINDOW of c (printed template text is on
        nearly every page at the same place, written content rarely)
      - log(1 + number of such matches), distance to the nearest unit with text t (in window units, capped at 3)
      - label distribution of the matches (n_labels, smoothed towards uniform with one pseudo-count)
      - fraction of the training pages with t anywhere, log(1 + count of t), label distribution of t anywhere
    Training rows use the other training pages only (exclude_page), as a test page is not in the index.
    """

    def __init__(self, pages, label_index, n_labels, window=TEMPLATE_WINDOW):
        self.n_labels, self.window, self.n_pages = n_labels, np.asarray(window, dtype=float), len(pages)
        by_text = {}
        for i, page in enumerate(pages):
            x, y, w, h = box_arrays(page["boxes"])
            for k, box in enumerate(page["boxes"]):
                text = normalized_text(box.get("text", ""))
                if text:
                    by_text.setdefault(text, []).append((x[k] + w[k] / 2, y[k] + h[k] / 2,
                                                         label_index[box["label"]], i))
        self.by_text = {t: np.array(v, dtype=float) for t, v in by_text.items()}

    @property
    def n_features(self):
        return 5 + 2 * self.n_labels

    def features(self, boxes, exclude_page=None):
        n, L = len(boxes), self.n_labels
        out = np.zeros((n, self.n_features))
        out[:, 2] = 3.0
        out[:, 5:5 + L] = out[:, 5 + L:] = 1.0 / L
        if n == 0:
            return out
        x, y, w, h = box_arrays(boxes)
        cx, cy = x + w / 2, y + h / 2
        other_pages = max(1, self.n_pages - (exclude_page is not None))
        groups = {}
        for k, box in enumerate(boxes):
            text = normalized_text(box.get("text", ""))
            if text in self.by_text:
                groups.setdefault(text, []).append(k)
        eye = np.eye(L)
        for text, rows in groups.items():
            data = self.by_text[text]
            if exclude_page is not None:
                data = data[data[:, 3] != exclude_page]
            if not len(data):
                continue
            rows = np.array(rows)
            dx = np.abs(cx[rows, None] - data[None, :, 0]) / self.window[0]
            dy = np.abs(cy[rows, None] - data[None, :, 1]) / self.window[1]
            near = (dx <= 1) & (dy <= 1)
            labels = eye[data[:, 2].astype(int)]
            page_ids, page_index = np.unique(data[:, 3], return_inverse=True)
            near_pages = (near.astype(float) @ np.eye(len(page_ids))[page_index] > 0).sum(axis=1)
            near_counts = near.astype(float) @ labels
            out[rows, 0] = near_pages / other_pages
            out[rows, 1] = np.log1p(near.sum(axis=1))
            out[rows, 2] = np.minimum(np.hypot(dx, dy).min(axis=1), 3.0)
            out[rows, 3] = len(page_ids) / other_pages
            out[rows, 4] = np.log1p(len(data))
            out[rows, 5:5 + L] = (near_counts + 1.0 / L) / (near_counts.sum(axis=1, keepdims=True) + 1)
            out[rows, 5 + L:] = (labels.sum(axis=0) + 1.0 / L) / (len(data) + 1)
        return out


def validation_split(groups, validation_fraction, random_state=0):
    """
    (fit rows, validation rows) for GBDT early stopping, or None if there are fewer than two rows. Rows are split by
    group (training page) when there are at least two pages, because boxes of one page are much more alike than boxes
    of different pages (a test page is a new page), otherwise by row.
    """
    n = len(groups)
    if n < 2:
        return None
    if len(np.unique(groups)) >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=random_state)
    else:
        splitter = ShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=random_state)
    fit_rows, val_rows = next(splitter.split(np.zeros(n), groups=groups))
    return (fit_rows, val_rows) if len(fit_rows) and len(val_rows) else None


def init_scores(proba):
    """
    LightGBM raw scores of the k-NN probabilities (n, n_labels): log odds of label 1, shape (n,), with two labels
    (binary objective), log probabilities (n, n_labels) otherwise (multiclass softmax, which ignores a per-row
    constant)
    """
    eps = np.finfo(np.float64).eps
    p = np.clip(np.asarray(proba, dtype=float), eps, 1 - eps)
    return np.log(p[:, 1] / p[:, 0]) if p.shape[1] == 2 else np.log(p)


def scores_to_proba(raw, n_labels):
    """Label probabilities (n, n_labels) of LightGBM raw scores (binary: (n,), multiclass: (n, n_labels))"""
    if n_labels == 2:
        p1 = 1 / (1 + np.exp(-np.asarray(raw).reshape(-1)))
        return np.stack([1 - p1, p1], axis=1)
    raw = np.asarray(raw).reshape(-1, n_labels)
    e = np.exp(raw - raw.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def unary_potential(test_annotation, pooled_training_annotations, k=9, weights=None, appearance="pca",
                    crop_box=(0.3, 0.06), crop_size=(64, 16), hog_cell=8, pca_components=16, min_pca_samples=32,
                    smoothing=0.01, label_balance=0.5, refine=True, fasttext_model=None,
                    text_components=DEFAULT_TEXT_COMPONENTS, gbdt_params=None, gbdt_features=DEFAULT_GBDT_FEATURES):
    """
    Calculate unary potential for different possible labels of bounding boxes in test_annotation based on k-NN to the
    training annotation, refined by gradient boosting on text, layout and context features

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
    refine: refine the k-NN probabilities with a LightGBM GBDT that starts from the k-NN (see UnaryModel).
            Needs at least two labels, otherwise the k-NN is used as is.
    fasttext_model: word vector model for the GBDT features, loaded with staticvectors (see load_fasttext()): a
                    loaded model, a staticvectors model folder or Hugging Face Hub id, or None (default) for
                    $SFRD_FASTTEXT_MODEL, else DEFAULT_STATICVECTORS_MODEL. False: no word vectors.
    text_components: reduce the fastText vectors to this many PCA components (fitted on the training boxes'
                     vectors) before the GBDT, None keeps the full vectors
    gbdt_params: LightGBM parameters, override DEFAULT_GBDT_PARAMS key by key. Early stopping is on by default
                 (early_stopping_rounds, validation_fraction, min_delta, on a split by training page, see UnaryModel),
                 early_stopping_rounds None turns it off
    gbdt_features: feature groups of the GBDT (see GBDT_FEATURE_GROUPS)

    Returns: (U, labels) where U[p, a] is the log probability of box p having label labels[a], shape (n_boxes, n_labels)
    """
    return fit_unary(pooled_training_annotations, k=k, weights=weights, appearance=appearance, crop_box=crop_box,
                     crop_size=crop_size, hog_cell=hog_cell, pca_components=pca_components,
                     min_pca_samples=min_pca_samples, smoothing=smoothing, label_balance=label_balance,
                     refine=refine, fasttext_model=fasttext_model, text_components=text_components,
                     gbdt_params=gbdt_params, gbdt_features=gbdt_features)(test_annotation)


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

    The k-NN label probabilities are refined by a LightGBM GBDT whose init_score is the k-NN (init_scores()): the
    GBDT starts from the k-NN log probabilities and its trees add corrections learned from features of each box and
    of its neighbours (see box_neighbours(): nearest box to the left, on top, below, and the previous and next box
    on its text line), in the groups of GBDT_FEATURE_GROUPS (gbdt_features selects them, DEFAULT_GBDT_FEATURES by
    default): token shape, word vectors (fastText vectors via staticvectors, word vector or the mean of normalized
    word vectors for units with whitespace, optionally reduced to text_components dimensions with a PCA fitted on
    the training boxes' vectors; of the box and its left and top neighbours), layout, the k-NN
    probabilities of the box, its neighbours and its line, and the template text statistics of TemplateTextIndex.
    Absent neighbours get all zeros, with a 0/1 present flag per neighbour.
    Training rows are built as a test page would be: the k-NN probabilities are out of fold (below), and the
    template text statistics of a training page leave the page itself out.
    Early stopping: validation_fraction of the training pages (of the boxes, with one training page) is held out
    with their k-NN init scores, and boosting stops when the weighted validation log loss has not improved by
    min_delta for early_stopping_rounds rounds; prediction uses the best round. The GBDT is fitted on the rest,
    num_boost_round is the upper bound.
    For the GBDT training rows the k-NN probabilities are out of fold: each training page's boxes are voted on by the
    other training pages only (with one training page, leave one box out), as the k-NN of a test page never sees the
    page itself. Without that, every training box is its own exact match and the GBDT would learn nothing.
    """

    def __init__(self, pooled_training_annotations, k=9, weights=None, appearance="pca", crop_box=(0.3, 0.06),
                 crop_size=(64, 16), hog_cell=8, pca_components=16, min_pca_samples=32, smoothing=0.01,
                 label_balance=0.5, refine=True, fasttext_model=None, text_components=DEFAULT_TEXT_COMPONENTS,
                 gbdt_params=None, gbdt_features=DEFAULT_GBDT_FEATURES):
        if label_balance < 0:
            raise ValueError(f"label_balance must be >= 0, got {label_balance}")
        if text_components is not None and text_components < 1:
            raise ValueError(f"text_components must be None or >= 1, got {text_components}")
        gbdt_params = {**DEFAULT_GBDT_PARAMS, **(gbdt_params or {})}
        self.text_components = text_components
        unknown = set(gbdt_features) - set(GBDT_FEATURE_GROUPS)
        if unknown:
            raise ValueError(f"unknown GBDT feature groups {sorted(unknown)}, use some of {GBDT_FEATURE_GROUPS}")
        self.gbdt_features = tuple(gbdt_features)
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

    def _fit_gbdt(self, pooled_training_annotations, train_feats, train_page, fasttext_model, gbdt_params,
                  knn_proba=None):
        """
        Fit the GBDT refinement. knn_proba: the out of fold k-NN probabilities of the training boxes, if already
        computed (otherwise _out_of_fold_proba(train_feats, train_page))
        """
        params = dict(gbdt_params)
        num_boost_round = params.pop("num_boost_round", 100)
        early_stopping_rounds = params.pop("early_stopping_rounds", None)
        min_delta = params.pop("min_delta", 0.0)
        validation_fraction = params.pop("validation_fraction", 0.2)
        n_labels = len(self.labels)
        if n_labels == 2:
            params.update(objective="binary")
        else:
            params.update(objective="multiclass", num_class=n_labels)

        self.fasttext = load_fasttext(fasttext_model) if "vectors" in self.gbdt_features else None
        if self.fasttext is None and "vectors" in self.gbdt_features:
            warnings.warn(f"no fastText model (fasttext_model or ${FASTTEXT_MODEL_ENV}), the GBDT refinement of the "
                          "unary potential uses token shape features only")
        self._text_vectors = {}
        self.text_pca = None
        if "vectors" not in self.gbdt_features:
            self.fasttext = None
        elif self.fasttext is not None and self.text_components is not None:
            vectors = np.array([self._text_vector(box.get("text", ""))
                                for ann in pooled_training_annotations for box in ann["boxes"]])
            n_components = min(self.text_components, *vectors.shape)
            # seeded: with many vectors sklearn picks the randomized SVD solver
            self.text_pca = PCA(n_components=n_components, random_state=0).fit(vectors)

        if knn_proba is None:
            knn_proba = self._out_of_fold_proba(train_feats, train_page)
        self.template_index = None
        if "template" in self.gbdt_features:
            label_index = {label: a for a, label in enumerate(self.labels)}
            self.template_index = TemplateTextIndex(pooled_training_annotations, label_index, n_labels)
        # every training page with its own out of fold k-NN probabilities, and without itself in the template index
        X = np.vstack([self._gbdt_features(ann, knn_proba[train_page == i], exclude_page=i)
                       for i, ann in enumerate(pooled_training_annotations)])
        y, w = self.train_label_index, self.train_weight
        init = init_scores(knn_proba)

        split = None
        if early_stopping_rounds is not None:
            split = validation_split(train_page, validation_fraction, random_state=params.get("seed", 0))
        fit_rows = np.arange(len(y)) if split is None else split[0]
        train_set = lgb.Dataset(X[fit_rows], label=y[fit_rows], weight=w[fit_rows], init_score=init[fit_rows],
                                free_raw_data=True)
        valid_sets, callbacks = [], []
        if split is not None:
            val_rows = split[1]
            valid_sets = [lgb.Dataset(X[val_rows], label=y[val_rows], weight=w[val_rows], init_score=init[val_rows],
                                      reference=train_set)]
            callbacks = [lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False,
                                            min_delta=min_delta)]
        self.gbdt = lgb.train(params, train_set, num_boost_round=num_boost_round, valid_sets=valid_sets,
                              callbacks=callbacks)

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

    def _gbdt_features(self, annotation, knn_proba, exclude_page=None):
        """
        GBDT features of every box of the page (see GBDT_FEATURE_GROUPS for the groups, self.gbdt_features for the
        ones used). knn_proba: the k-NN probabilities of the boxes (out of fold for training pages).
        exclude_page: index of the page among the training pages, left out of the template index (None for a test
        page). Neighbours (see box_neighbours()) that are absent get all zeros and a 0 present flag.
        """
        boxes = annotation["boxes"]
        n, groups = len(boxes), self.gbdt_features
        texts = [box.get("text", "") for box in boxes]
        nb = box_neighbours(boxes, annotation["image"].shape)
        context = ("left", "top", "prev", "next", "bottom")

        def with_neighbours(own, which=context):
            parts = [own]
            for key in which:
                present = nb[key] >= 0
                parts += [own[np.maximum(nb[key], 0)] * present[:, None]]
            return parts

        parts = [np.stack([nb[key] >= 0 for key in context], axis=1).astype(np.float32).reshape(n, -1)]
        if "shape" in groups:
            parts += with_neighbours(np.array([token_shape(text) for text in texts]).reshape(n, -1))
        if "vectors" in groups and self.fasttext is not None:
            vectors = np.array([self._text_vector(text) for text in texts]).reshape(n, -1)
            if self.text_pca is not None and n:
                vectors = self.text_pca.transform(vectors)
            parts += with_neighbours(vectors, ("left", "top"))
        if "layout" in groups:
            x, y, w, h = box_arrays(boxes)
            gaps = []
            for key, gap in (("prev", lambda q: x - (x[q] + w[q])), ("next", lambda q: x[q] - (x + w)),
                             ("top", lambda q: y - (y[q] + h[q])), ("bottom", lambda q: y[q] - (y + h))):
                q = np.maximum(nb[key], 0)
                gaps.append(np.where(nb[key] >= 0, gap(q), 1.0))
            parts.append(np.stack([x, y, w, h, x + w / 2, y + h / 2, *gaps, nb["line_count"], nb["line_rank"],
                                   nb["line_x0"], nb["line_x1"], x - nb["line_x0"], nb["line_x1"] - (x + w)],
                                  axis=1).reshape(n, -1))
        if "knn" in groups:
            proba = np.asarray(knn_proba, dtype=float).reshape(n, -1)
            parts += with_neighbours(proba)
            # the most probable k-NN label probabilities over the box's text line (a field value is often on the
            # line of its printed key, or the whole line is one field)
            line_max = proba.copy()
            for key in ("prev", "next"):
                q, steps = nb[key].copy(), 0
                while steps < 8 and (q >= 0).any():
                    has = q >= 0
                    line_max[has] = np.maximum(line_max[has], proba[q[has]])
                    q[has] = nb[key][q[has]]
                    steps += 1
            parts.append(line_max)
        if "template" in groups and self.template_index is not None:
            parts += with_neighbours(self.template_index.features(boxes, exclude_page), ("left", "top", "prev"))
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
        return np.log(self.refine(test_annotation, U)), labels

    def refine(self, test_annotation, U):
        """
        GBDT refinement of the k-NN probabilities U (n_boxes, n_labels) of the boxes of test_annotation, U as is
        without a GBDT. The GBDT starts from the k-NN probabilities (its init score) and adds its trees' corrections,
        up to the best round of early stopping (all rounds without it).
        """
        if self.gbdt is None or not len(U):
            return U
        labels = self.labels
        raw = self.gbdt.predict(self._gbdt_features(test_annotation, U), raw_score=True,
                                num_iteration=self.gbdt.best_iteration or None)
        U = scores_to_proba(np.reshape(raw, init_scores(U).shape) + init_scores(U), len(labels))
        return (U + self.smoothing) / (1 + len(labels) * self.smoothing)