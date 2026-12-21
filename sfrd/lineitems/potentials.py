# Unary and pairwise potentials for labeling OCR units (tokens, or larger units identified by the OCR engine)
# and linking them into line items.
#
# Page annotation format (see also sfrd/annotations_vrdu.py), pages are assumed to be aligned with SfRD beforehand:
#   {"image": BGR np.ndarray,
#    "boxes": [{"label": str, "x": float, "y": float, "w": float, "h": float}, ...],
#    "line_items": [[box, box, ...], ...]}
# "boxes" holds every OCR unit on the page, units belonging to no field are labeled BACKGROUND_LABEL.
# Optional "line_boxes": [{"x", "y", "w", "h"}, ...] bounding boxes of the OCR text lines, indexed by box["line"], for
# measuring the content feature per line (see content_boxes()). Without them each unit is measured on its own box.
# x, y is the top left corner and all coordinates are relative to page size (0..1).
# Boxes inside a line item are in canonical field order (and in reading order inside a field).
# A test annotation is only the OCR output: "image" and unlabeled "boxes".
# Optional "landmarks": (m, 2) array of the relative x, y of the root template's stable visual features (alignment
# landmarks) in the frame of the annotation, for the landmark count feature of the unary potential.
#
# Potentials are log probabilities (or log densities).
#
# Works down to one training page with a single line item: offset spreads fall back on a prior,
# and k is capped by the number of training boxes.


import cv2
import numpy as np
from conjugate.distributions import NormalInverseGamma, StudentT
from conjugate.models import normal, normal_predictive
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import gaussian_kde


# label of OCR units that belong to no field
BACKGROUND_LABEL = "background"

# multiplier weights for the k-NN features in unary_potential()
# cx, cy: the centroid (center) of the token's bounding box, relative to page size.
# cy could be weighted down because line item rows move vertically (the table can also start at a different height on
# different pages). Position differences are ~0.01-0.1.
# landmarks: the content probability of the box, P(not background) of a logistic regression fitted on the training boxes
# of the template component (see ContentModel): from the landmark density (stable visual features, i.e. alignment
# landmarks, inside the box per box area, see landmark_density(); many landmarks mean printed template content) and the
# new ink fraction (dark pixels of the box that the blank form of the component does not explain, per pixel of the
# box plus a prior area, see new_ink_fraction() and ink_prior_area(); handwritten or typed content) and their
# interaction. In 0..1, with a large weight, so that printed template text and written
# content are far apart in the k-NN whatever their positions. The feature is only used when every training annotation
# has "landmarks". Called written_content (formerly the "landmarks" key and --landmark_weight).
# By default the density and the new ink are measured on the OCR text line of the box, and every box on the line gets
# the line's probability (see CONTENT_LEVELS, content_boxes()).
# ink: multiplier of the ink crossing cost (see InkCrossing) of the manhattan path between the box centroids over the
# blank form, outside the two boxes, added to the manhattan distance of the other (weighted) features: the length of
# the path that runs over template ink (ruled lines, printed text), relative to the longer page side. With weight w
# the path costs 1 per unit length on paper and 1 + w on ink, so boxes in different cells of the form are far apart.
# Crossing a ruled line is about 0.003 (its width dilated by BLANK_GROW, at 300 dpi), so the default 100 makes it about
# 0.3, the width of a cell. Written content that is at the same place on most pages is template ink in the blank form
# too, so a path through another field's usual place costs about as much as a line. 0 turns it off.
DEFAULT_KNN_WEIGHTS = {"cx": 1.0, "cy": 1.0, "written_content": 1.0, "ink": 100.0}

# ink crossing cost (see InkCrossing): the template ink of the blank form, at its full resolution, is averaged across a
# band of INK_PATH_THICKNESS (relative to the longer side, at least one pixel; 13 pixels at 300 dpi) around the path,
# so that a gap in a ruled line or a stray pixel only counts in part and a thin line still counts in full.
INK_PATH_THICKNESS = 0.004
# max number of (point, point) pairs whose ink costs are computed at once (InkCrossing.costs() works in row chunks)
_INK_CHUNK = 1 << 20

# geometry columns of the k-NN features, in order (see UnaryModel._geometry())
GEOMETRY_FEATURES = ("cx", "cy")

# percentile of the training boxes' landmark densities that is mapped to 1 by the landmark feature (larger ones clip)
LANDMARK_SCALE_PERCENTILE = 95

# smallest box area (relative to page area, 0.1% x 0.1% of the page) used by landmark_density(), so that zero size
# boxes have a finite density
MIN_LANDMARK_AREA = 1e-6

# new ink (see blank_form(), new_ink_fraction()): gray levels at or below the ink threshold of the image are ink. The
# threshold is chosen per image (see ink_mask()): INK_THRESHOLD "otsu" is Otsu's threshold of the image's gray levels,
# clipped to INK_THRESHOLD_RANGE (so that a page with little ink, e.g. a blank page, does not get a threshold inside
# the paper's own gray levels), or a number for a fixed threshold. The blank form is a vote of the pages: the ink mask
# of every page is dilated by BLANK_GROW pixels (square kernel, so that print that is misaligned by a few pixels still
# overlaps), and a pixel is template ink if it is ink on more than BLANK_INK_FRACTION of the pages (a majority by
# default). A page that is misaligned, faded or otherwise an outlier is outvoted instead of erasing the print, and the
# writing of one page is outvoted by the others. At most BLANK_MAX_PAGES pages (the first ones) are used.
INK_THRESHOLD = "otsu"
INK_THRESHOLD_RANGE = (32, 200)
BLANK_INK_FRACTION = 0.5
BLANK_GROW = 5
BLANK_MAX_PAGES = 64

# prior area of the new ink fraction (see ink_prior_area(), new_ink_fraction()): this percentile of the areas of the
# training boxes of the template component is added to the area of every box, so that a few new ink pixels in a tiny
# box (stray pixels of noise or misalignment) do not make a large fraction
INK_PRIOR_PERCENTILE = 25

# max number of (box, candidate point) pairs held in memory at once by count_points_in_boxes()
_MAX_CANDIDATES = 1 << 22

# Priors of the same-item offsets (pairwise_offset_distributions()), in two separate sets:
#   between-fields pairs (label_a != label_b): PRIOR_OFFSET_STD, BETWEEN_FIELDS_PRIOR_OFFSET_MEAN,
#       BETWEEN_FIELDS_MEAN_PRIOR_WEIGHT. Only made for pairs seen in a training line item.
#   self-connection pairs (label_a == label_b, the units of one field, e.g. the words of a name):
#       SELF_PRIOR_OFFSET_STD, SELF_PRIOR_OFFSET_MEAN, SELF_MEAN_PRIOR_WEIGHT. Made for EVERY line item label, also
#       when no training line item has more than one unit of the field (then there is no sample at all and the
#       distribution is the prior predictive), so that a field seen with one unit in training can still be several
#       units on a test page.

# prior std of between-fields line item offsets [dx, dy] relative to page size, used when a pair has few samples.
# x: median spread of pairs with >= 5 samples in VRDU ad-buy forms (~0.015). y: spreads inside a row are tiny,
# so the prior is the min_std floor, leaving room for residual misalignment
PRIOR_OFFSET_STD = (0.015, 0.005)

# prior location and pseudo-count of the mean of between-fields offsets. The normal-inverse-gamma prior needs one,
# but the mean should be the sample mean (there is no sensible prior location for it), so it is negligible
FLAT_MEAN_PRIOR_WEIGHT = 1e-9
BETWEEN_FIELDS_PRIOR_OFFSET_MEAN = (0.0, 0.0)
BETWEEN_FIELDS_MEAN_PRIOR_WEIGHT = FLAT_MEAN_PRIOR_WEIGHT

# prior of self-connection offsets [dx, dy]: the offset b - a of the top left corners of two units of one field,
# b after a in OCR order (all pairs i < j, as the samples of pairwise_offset_distributions()), relative to page size.
# Estimated on the registration-form (FARA) validation documents (597 documents, 1133 pages, the standard field line
# items of the standarditem mode, glued units): every field weighted equally, the mean of the per-field means is
# (0.074, 0.003) and the median of the per-field stds is (0.100, 0.0075) (the next words of a field are to the right
# on the same line, and wrapped lines make dx spread widely). Pooled over all samples: mean (0.103, 0.005),
# std (0.216, 0.0085), dominated by long, wrapped foreign principal names.
SELF_PRIOR_OFFSET_MEAN = (0.075, 0.003)
SELF_PRIOR_OFFSET_STD = (0.10, 0.0075)
# pseudo-count of the self-connection prior mean: the prior location counts as this many samples (posterior mean
# (w * SELF_PRIOR_OFFSET_MEAN + n * sample mean) / (w + n)), and with no samples the prior predictive variance is
# SELF_PRIOR_OFFSET_STD^2 * (1 + 1 / w)
SELF_MEAN_PRIOR_WEIGHT = 1.0


def pooled_line_items(pooled_training_annotations):
    """All line items of all training pages in one list"""
    return [item for ann in pooled_training_annotations for item in ann["line_items"]]


def field_heads(item):
    """
    The head of every field of a line item: the first box of each label, in the item's order (canonical field order,
    reading order inside a field), as a list of indices into item. Edges between two different fields of a line item
    (consecutive or skipping fields) go from the head of one field to the head of the other, see fit_model().
    """
    seen, heads = set(), []
    for i, box in enumerate(item):
        if box["label"] not in seen:
            seen.add(box["label"])
            heads.append(i)
    return heads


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


def presence_probability(n_with, n_total, prior_weight=1.0):
    """
    Probability that a field is present, estimated by Laplace's rule of succession from n_with presences in n_total
    trials (training line items of the field's kind):
        P(present) = (n_with + prior_weight) / (n_total + 2 * prior_weight)
    prior_weight = 1 is the classic rule of succession (a uniform Beta(1, 1) prior on the presence probability, i.e.
    one pseudo-trial with the field and one without); larger values pull small samples towards 1/2, 0 gives the raw
    fraction. With no trials and prior_weight = 0 the probability is 1 (the field is assumed present).
    """
    if prior_weight < 0:
        raise ValueError(f"prior_weight must be >= 0, got {prior_weight}")
    denominator = n_total + 2 * prior_weight
    return (n_with + prior_weight) / denominator if denominator > 0 else 1.0


def field_skip_penalties(pooled_training_annotations, skip_penalty=5.0, prior_weight=1.0):
    """
    Per field skip penalties for fit_model(skip_penalty=...): skip_penalty times the probability that a line item (of
    the field's kind, see field_frequencies()) has the field, estimated by the rule of succession from the training
    line items (see presence_probability()),
        penalty = skip_penalty * (n_with + prior_weight) / (n_kind + 2 * prior_weight)
    A field that every one of n training line items has keeps nearly the full skip_penalty ((n + 1) / (n + 2) of it,
    with prior_weight 1), so forms with complete line items behave almost as with a single penalty, while a field
    that most training line items lack (e.g. an optional signer title, or a standard field that is only on another
    page) is cheap to leave out, instead of being filled with whatever unit fits best. A field seen in few line items
    gets a penalty near half of skip_penalty, since a few line items say little about how often it is present.
    prior_weight is the pseudo-count of the Beta prior on each side (1 = Laplace's rule of succession, 0 = raw
    fractions).
    """
    return {label: skip_penalty * presence_probability(n_with, n_kind, prior_weight)
            for label, (n_with, n_kind) in field_frequencies(pooled_training_annotations).items()}


def field_presence_penalties(pooled_training_annotations, labels, skip_penalty=5.0, prior_weight=1.0, per_field=True):
    """
    Presence penalties for fit_model(presence_penalty=...): the cost of a field in labels being absent from a test page,
    for fields that are expected once per page (e.g. the standard field line item of the VRDU standarditem mode).
    With per_field, skip_penalty times the probability that a page has the field, estimated by the rule of succession
    from the training PAGES (see presence_probability()),
        penalty = skip_penalty * (n_pages_with + prior_weight) / (n_pages + 2 * prior_weight)
    so that a field that only some pages of the template have (an optional field, or a field of another page of the
    document when the component mixes pages) is cheap to leave out, and a field seen on few pages gets a penalty near
    half of skip_penalty. Without per_field, skip_penalty for every field.
    Only labels that some training page has get a penalty (the others cannot be predicted anyway).
    """
    if prior_weight < 0:
        raise ValueError(f"prior_weight must be >= 0, got {prior_weight}")
    labels = set(labels)
    pages_with = {}
    for ann in pooled_training_annotations:
        for label in {box["label"] for box in ann["boxes"]} & labels:
            pages_with[label] = pages_with.get(label, 0) + 1
    n_pages = len(pooled_training_annotations)
    if not per_field:
        return {label: float(skip_penalty) for label in pages_with}
    return {label: skip_penalty * presence_probability(n, n_pages, prior_weight) for label, n in pages_with.items()}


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


def _offset_prior(mean, mean_weight, std, min_std, prior_weight):
    """
    NormalInverseGamma prior of the [dx, dy] offsets: location mean worth mean_weight pseudo-samples, variance
    max(std, min_std)^2 worth prior_weight pseudo-samples
    """
    if mean_weight <= 0:
        raise ValueError(f"mean prior weight must be > 0 for a proper normal-inverse-gamma prior, got {mean_weight}")
    var = np.maximum(np.asarray(std, dtype=float), min_std) ** 2
    return NormalInverseGamma(mu=np.broadcast_to(np.asarray(mean, dtype=float), 2).copy(), nu=mean_weight,
                              alpha=prior_weight / 2, beta=prior_weight * var / 2)


def pairwise_offset_distributions(pooled_line_items, min_std=0.005, prior_std=PRIOR_OFFSET_STD, prior_weight=2,
                                  prior_mean=BETWEEN_FIELDS_PRIOR_OFFSET_MEAN,
                                  mean_prior_weight=BETWEEN_FIELDS_MEAN_PRIOR_WEIGHT,
                                  self_prior_mean=SELF_PRIOR_OFFSET_MEAN, self_prior_std=SELF_PRIOR_OFFSET_STD,
                                  self_mean_prior_weight=SELF_MEAN_PRIOR_WEIGHT):
    """
    Learn the distribution of x and y offset between transitions inside line items, two independent univariate
    distributions (diagonal variance)

    pooled_line_items: list of line items, each a list of dicts with "label", "x" and "y" (relative position inside page)

    Returns: {(label_a, label_b): StudentT} (conjugate-models posterior predictive) with mu, sigma arrays [dx, dy] of
    the offset b - a and scalar degrees of freedom nu, for all possible pairs inside line items, and a self-connection
    pair (label, label) (units of one field, e.g. words of a name) for EVERY label of a line item, also one that is
    never more than one unit in the training line items (its distribution is then the prior predictive of the
    self-connection prior). .dist is a scipy t, .dist.logpdf(d) gives the log density of each axis for d of
    shape (..., 2).
    (uses canonical order inside line item so pairs are only made in the forward direction, with two for loops, for i in range (0,n): for j in range(i+1,n))
    Samples of a self-connection pair are all pairs of units of the field (i < j). Samples of a between-fields pair
    (consecutive or skipped fields) are head to head only: the offset from the first unit of field a to the first
    unit of field b (see field_heads()), because fit_model() links different fields by their heads.
    Each axis is the posterior predictive of a normal likelihood with a normal-inverse-gamma prior (conjugate-models
    normal() and normal_predictive()). Two separate priors:
      between-fields pairs (label_a != label_b): the variance prior is max(prior_std, min_std) worth prior_weight
        pseudo-samples, the mean prior is prior_mean worth mean_prior_weight pseudo-samples (by default negligible,
        BETWEEN_FIELDS_MEAN_PRIOR_WEIGHT, so the location is the sample mean). With n samples of the pair
        (unweighted) and a negligible mean prior:
            sigma^2 = (n + 1) / n * (n * fitted_std^2 + prior_weight * prior_std^2) / (n + prior_weight),
            nu = n + prior_weight
        (fitted_std^2 is the ddof=0 variance), so a pair seen once gets a wide, heavy tailed distribution near the
        prior and many samples approach a normal distribution.
      self-connection pairs (label_a == label_b): the variance prior is max(self_prior_std, min_std) worth
        prior_weight pseudo-samples, the mean prior is self_prior_mean worth self_mean_prior_weight pseudo-samples
        (see SELF_PRIOR_OFFSET_MEAN). The prior is always there: with no samples (the field is a single unit in every
        training line item, so there is no sample mean) the distribution is the prior predictive, location
        self_prior_mean, sigma^2 = self_prior_std^2 * (1 + 1 / self_mean_prior_weight), nu = prior_weight; with
        samples, the posterior mean is pulled towards self_prior_mean by self_mean_prior_weight pseudo-samples.
    sigma is not floored. prior_weight, mean_prior_weight and self_mean_prior_weight must be > 0.
    """
    if prior_weight <= 0:
        raise ValueError(f"prior_weight must be > 0 for a proper normal-inverse-gamma prior, got {prior_weight}")
    between_prior = _offset_prior(prior_mean, mean_prior_weight, prior_std, min_std, prior_weight)
    self_prior = _offset_prior(self_prior_mean, self_mean_prior_weight, self_prior_std, min_std, prior_weight)

    offsets = {}
    for item in pooled_line_items:
        for box in item:  # a self-connection pair for every line item label, with or without samples
            offsets.setdefault((box["label"], box["label"]), [])
        # self-connections: every pair of units of one field
        for i in range(len(item)):
            for j in range(i + 1, len(item)):
                a, b = item[i], item[j]
                if a["label"] == b["label"]:
                    offsets[(a["label"], b["label"])].append((b["x"] - a["x"], b["y"] - a["y"]))
        # between fields: head to head only (the first unit of each field, see field_heads()), for consecutive and
        # skipped fields alike, as fit_model() links fields
        heads = field_heads(item)
        for i in range(len(heads)):
            for j in range(i + 1, len(heads)):
                a, b = item[heads[i]], item[heads[j]]
                offsets.setdefault((a["label"], b["label"]), []).append((b["x"] - a["x"], b["y"] - a["y"]))

    distributions = {}
    for (label_a, label_b), d in offsets.items():
        d = np.array(d, dtype=float).reshape(-1, 2)
        prior = self_prior if label_a == label_b else between_prior
        distributions[(label_a, label_b)] = _normal_predictive(d, np.ones(len(d)), prior)

    return distributions


def allowed_pairs(pooled_training_annotations):
    """
    Allowed pairs are the pairs in the original pool of line items and all pairs that drop any number of nodes. So similar two for loops, for i in range (0,n): for j in range(i+1,n)
    Between fields the loops run over the field heads (field_heads()), so the order of two fields is the order of
    their first units, matching the samples of pairwise_offset_distributions().

    Returns: set of (label_a, label_b) where label_a comes before label_b in canonical order (or label_a == label_b).
    The self-connection pair (label, label) is allowed for every label of a training line item, also when the field
    is a single unit in every training line item (the units of one field on a test page can then still be linked,
    with the self-connection prior of pairwise_offset_distributions()).
    BACKGROUND_LABEL is never in a line item, so it is never in an allowed pair.
    With few training line items, pairs of fields that never appear together are not allowed.
    """
    pairs = set()
    for item in pooled_line_items(pooled_training_annotations):
        pairs.update((box["label"], box["label"]) for box in item)
        heads = field_heads(item)  # between fields: in the order of the fields' first units
        for i in range(len(heads)):
            for j in range(i + 1, len(heads)):
                pairs.add((item[heads[i]]["label"], item[heads[j]]["label"]))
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
    As in the same-item samples, a and b must be the heads of their fields (field_heads()) when their labels differ;
    for a self-connection pair (same label) any two boxes of the field are used.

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
        boxes = [(box, i, k in heads) for i, item in enumerate(ann["line_items"])
                 for heads in [set(field_heads(item))] for k, box in enumerate(item)]
        boxes = [entry for entry in boxes if entry[0]["label"] in label_index]  # labels in no allowed pair never match
        if len(boxes) < 2:
            continue
        label = np.array([label_index[box["label"]] for box, _, _ in boxes])
        item = np.array([i for _, i, _ in boxes])
        head = np.array([is_head for _, _, is_head in boxes])
        x = np.array([box["x"] for box, _, _ in boxes], dtype=float)
        y = np.array([box["y"] for box, _, _ in boxes], dtype=float)
        # as the same-item samples: any two units of one field (self-connection pairs), but between different fields
        # only the heads of the fields (see field_heads(), pairwise_offset_distributions())
        same_label = label[:, None] == label[None, :]
        a, b = np.nonzero((item[:, None] != item[None, :]) & (pair_index[label[:, None], label[None, :]] >= 0)
                          & (same_label | (head[:, None] & head[None, :])))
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
                       prior_std=PRIOR_OFFSET_STD, prior_weight=2, null_prior_weight=2, df="predictive", line_item_weights=True,
                       prior_mean=BETWEEN_FIELDS_PRIOR_OFFSET_MEAN, mean_prior_weight=BETWEEN_FIELDS_MEAN_PRIOR_WEIGHT,
                       self_prior_mean=SELF_PRIOR_OFFSET_MEAN, self_prior_std=SELF_PRIOR_OFFSET_STD,
                       self_mean_prior_weight=SELF_MEAN_PRIOR_WEIGHT):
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
    prior_mean, mean_prior_weight: prior location and pseudo-count of the mean of between-fields same-item offsets
    self_prior_mean, self_prior_std, self_mean_prior_weight: the self-connection (label_a == label_b) same-item prior,
        always used for the self-connection pair of every line item label (see pairwise_offset_distributions())
    line_item_weights: weight null samples by 1 / (m - 1) for a page with m line items (see
                       background_offset_distributions())

    Returns: {(label_a, label_b): P} for each allowed pair, P of shape (n_boxes, n_boxes).
    """
    return fit_pairwise(pooled_training_annotations, min_std=min_std, prior_std=prior_std,
                        prior_weight=prior_weight, null_prior_weight=null_prior_weight, df=df,
                        line_item_weights=line_item_weights, prior_mean=prior_mean,
                        mean_prior_weight=mean_prior_weight, self_prior_mean=self_prior_mean,
                        self_prior_std=self_prior_std,
                        self_mean_prior_weight=self_mean_prior_weight)(test_annotation)


def fit_pairwise(pooled_training_annotations, min_std=0.005, prior_std=PRIOR_OFFSET_STD, prior_weight=2,
                 null_prior_weight=2, df="predictive", line_item_weights=True,
                 prior_mean=BETWEEN_FIELDS_PRIOR_OFFSET_MEAN, mean_prior_weight=BETWEEN_FIELDS_MEAN_PRIOR_WEIGHT,
                 self_prior_mean=SELF_PRIOR_OFFSET_MEAN, self_prior_std=SELF_PRIOR_OFFSET_STD,
                 self_mean_prior_weight=SELF_MEAN_PRIOR_WEIGHT):
    """
    The training side of pairwise_potential() (same keyword arguments), done once: the allowed pairs and the
    same-item and null offset distributions of every pair. Returns a function test_annotation -> potentials, the same
    as pairwise_potential(test_annotation, pooled_training_annotations, ...).
    """
    pairs = allowed_pairs(pooled_training_annotations)
    same = pairwise_offset_distributions(pooled_line_items(pooled_training_annotations),
                                         min_std, prior_std, prior_weight, prior_mean=prior_mean,
                                         mean_prior_weight=mean_prior_weight, self_prior_mean=self_prior_mean,
                                         self_prior_std=self_prior_std,
                                         self_mean_prior_weight=self_mean_prior_weight)
    null = background_offset_distributions(pooled_training_annotations, min_std, null_prior_weight, pairs=pairs,
                                           line_item_weights=line_item_weights)
    if isinstance(df, str) and df != "predictive":
        raise ValueError(f"unknown df {df!r}, use None, a number or 'predictive'")
    distributions = {}
    params = {}  # Student-t parameters of both sides, for inspection (potential.params)
    for a, b in pairs:
        same_ab, null_ab = same[(a, b)], null[(a, b)]
        if not isinstance(df, str):
            nu = min(same_ab.nu, null_ab.nu) if df is None else df
            same_ab = StudentT(mu=same_ab.mu, sigma=same_ab.sigma, nu=nu)
            null_ab = StudentT(mu=null_ab.mu, sigma=null_ab.sigma, nu=nu)
        distributions[(a, b)] = (same_ab.dist, null_ab.dist)
        params[(a, b)] = {side: {"mu": np.broadcast_to(np.asarray(t.mu, dtype=float), 2).tolist(),
                                 "sigma": np.broadcast_to(np.asarray(t.sigma, dtype=float), 2).tolist(),
                                 "nu": np.broadcast_to(np.asarray(t.nu, dtype=float), 2).tolist()}
                          for side, t in (("same", same_ab), ("null", null_ab))}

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
    # {(label_a, label_b): {"same" | "null": {"mu", "sigma", "nu": [dx axis, dy axis]}}}: P[p, q] is the sum over both
    # axes of t.logpdf(d; same) - t.logpdf(d; null), d = (x[q] - x[p], y[q] - y[p]) of the top left corners
    potential.params = params
    return potential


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


def count_points_in_boxes(points, boxes):
    """
    Number of points inside each box (borders included), vectorized.

    points: (m, 2) array-like of x, y. boxes: (n, 4) array-like of x, y, w, h (same units as points).
    Returns: (n,) int64 counts.

    The points are sorted along one axis and each box takes its slice of that axis with a binary search, then only the
    points of the slice are tested on the other axis: O((n + m) log m + candidates). The axis is the one whose slices
    hold fewer candidates in total (y for word-like boxes, which are wider than tall). Candidates are processed in
    chunks of boxes so that memory stays bounded for large boxes.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    n = len(boxes)
    counts = np.zeros(n, dtype=np.int64)
    if n == 0 or len(points) == 0:
        return counts
    lo_corner = boxes[:, :2]
    hi_corner = boxes[:, :2] + boxes[:, 2:]

    best = None
    for axis in (0, 1):
        order = np.argsort(points[:, axis], kind="stable")
        sorted_axis = points[order, axis]
        lo = np.searchsorted(sorted_axis, lo_corner[:, axis], side="left")
        hi = np.maximum(np.searchsorted(sorted_axis, hi_corner[:, axis], side="right"), lo)
        total = int((hi - lo).sum())
        if best is None or total < best[0]:
            best = (total, axis, order, lo, hi)
    total, axis, order, lo, hi = best
    if total == 0:
        return counts
    other = 1 - axis
    other_sorted = points[order, other]  # the other coordinate, in the order of the sorted axis
    other_lo, other_hi = lo_corner[:, other], hi_corner[:, other]

    lengths = hi - lo
    ends = np.cumsum(lengths)
    start = 0
    while start < n:
        # boxes start..stop-1 with at most _MAX_CANDIDATES candidates (at least one box per chunk)
        base = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, base + _MAX_CANDIDATES, side="right")))
        stop = min(stop, n)
        lens = lengths[start:stop]
        m = int(lens.sum())
        if m:
            box_id = np.repeat(np.arange(start, stop), lens)
            # index of every candidate: lo of its box + its offset inside the box's slice
            offset = np.arange(m) - np.repeat(np.cumsum(lens) - lens, lens)
            values = other_sorted[lo[box_id] + offset]
            inside = (values >= other_lo[box_id]) & (values <= other_hi[box_id])
            counts[start:stop] = np.bincount(box_id[inside] - start, minlength=stop - start)
        start = stop
    return counts


def landmark_counts(annotation):
    """
    Number of stable visual features inside each box of an annotation: annotation["landmarks"] is an (m, 2) array of
    the canonical positions (x, y, relative to page size, in the frame of the annotation) of the alignment landmarks
    of the root template, i.e. keypoints that are chained across pages (see page_alignment.align_pages(
    return_landmarks=True)). Returns (n_boxes,) int64, None if the annotation has no landmarks.
    """
    landmarks = annotation.get("landmarks")
    if landmarks is None:
        return None
    boxes = annotation["boxes"]
    return count_points_in_boxes(landmarks, [[b["x"], b["y"], b["w"], b["h"]] for b in boxes])


def landmark_density(annotation, min_area=MIN_LANDMARK_AREA):
    """
    landmark_counts() divided by the area of each box (relative to page area, at least min_area), so that a large
    unit (e.g. a long word or a text line) does not get a large count from its size alone.
    Returns (n_boxes,) float64, None if the annotation has no landmarks.
    """
    counts = landmark_counts(annotation)
    if counts is None:
        return None
    areas = np.array([b["w"] * b["h"] for b in annotation["boxes"]], dtype=np.float64).reshape(-1)
    return counts / np.maximum(areas, min_area)


def _gray(image, shape=None):
    """uint8 grayscale of a BGR or gray image, resized to shape = (h, w) if given and different"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if shape is not None and gray.shape[:2] != tuple(shape[:2]):
        gray = cv2.resize(gray, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return gray


def ink_threshold(gray, threshold=INK_THRESHOLD, clip=INK_THRESHOLD_RANGE):
    """
    Ink threshold of one uint8 gray image (pixels <= threshold are ink): a number as is, or "otsu" for Otsu's
    threshold of the image clipped to clip = (low, high), so that the threshold follows the paper and ink tones of
    each scan (yellowed paper, faint or colored ink, scanner exposure)
    """
    if isinstance(threshold, str):
        if threshold != "otsu":
            raise ValueError(f"unknown ink threshold {threshold!r}, use 'otsu' or a number")
        t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return float(np.clip(t, *clip))
    return float(threshold)


def ink_mask(image, shape=None, threshold=INK_THRESHOLD, clip=INK_THRESHOLD_RANGE):
    """Boolean ink mask of an image (resized to shape = (h, w) if given), with its own threshold (ink_threshold())"""
    gray = _gray(image, shape)
    return gray <= ink_threshold(gray, threshold, clip)


def blank_form(images, ink_fraction=BLANK_INK_FRACTION, grow=BLANK_GROW, max_pages=BLANK_MAX_PAGES,
               threshold=INK_THRESHOLD):
    """
    The blank form of aligned pages of one template (images in one frame, e.g. the pooled training pages and the test
    pages warped into the frame of their root): printed template ink is dark on (nearly) every page, written content
    only on its own page. Every page is binarized with its own ink threshold (ink_mask()) and its ink is dilated by
    grow pixels, so that print misaligned by up to about grow / 2 pixels still overlaps the print of the other pages.
    A pixel is template ink if the fraction of pages that have (dilated) ink there is above ink_fraction: a majority
    vote at the default 0.5, so that misaligned, faded or noisy pages are outvoted rather than erasing the print (as a
    minimum or maximum over the pages would), and the writing of a page is outvoted by the pages that are blank there.
    With 2 pages the vote needs both. Content that is at the same place on most pages (e.g. a stamp or a fill-in that
    is always the same) counts as template ink. Images are resized to the size of the first one.
    A single image is its own blank form: all its ink is template ink, written content included, so new ink can then
    only be found on other pages (and is 0 on the image itself). To tell print from writing with one annotated page,
    add other aligned pages of the template, e.g. unlabeled test pages (see training_blank_form()).
    Returns a uint8 image, 0 for template ink and 255 elsewhere, or None without images.
    """
    images = [image for image in images if image is not None][:max_pages]
    if not images:
        return None
    shape = images[0].shape[:2]
    kernel = np.ones((grow, grow), np.uint8) if grow > 1 else None
    votes = np.zeros(shape, np.uint16)
    for image in images:
        mask = ink_mask(image, shape, threshold).astype(np.uint8)
        votes += cv2.dilate(mask, kernel) if kernel is not None else mask
    return np.where(votes > ink_fraction * len(images), 0, 255).astype(np.uint8)


def _new_ink_sums(image, boxes, blank, threshold):
    """(new ink pixels, box pixels) of each box, see new_ink_fraction() and new_ink_count()"""
    if not len(boxes):
        return np.zeros(len(boxes)), np.ones(len(boxes))
    H, W = blank.shape[:2]
    new = ink_mask(image, (H, W), threshold) & (blank > 0)
    I_new = cv2.integral(new.astype(np.uint8)).astype(np.int64)
    b = np.array([[box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]] for box in boxes], dtype=np.float64)
    eps = 1e-6  # pixel edges that are whole numbers up to floating point error stay where they are
    x0 = np.clip(np.floor(b[:, 0] * W + eps), 0, W - 1).astype(np.int64)
    y0 = np.clip(np.floor(b[:, 1] * H + eps), 0, H - 1).astype(np.int64)
    x1 = np.clip(np.maximum(np.ceil(b[:, 2] * W - eps), x0 + 1), 1, W).astype(np.int64)
    y1 = np.clip(np.maximum(np.ceil(b[:, 3] * H - eps), y0 + 1), 1, H).astype(np.int64)
    count = I_new[y1, x1] - I_new[y0, x1] - I_new[y1, x0] + I_new[y0, x0]
    return count.astype(np.float64), ((x1 - x0) * (y1 - y0)).astype(np.float64)


def new_ink_count(image, boxes, blank, threshold=INK_THRESHOLD):
    """
    Number of new ink pixels inside each box (not divided by the box's size): ink (ink_mask(): the image's own
    threshold) that the blank form does not explain (blank_form() is not template ink there). 0 for printed template
    text, and the number of written pixels for written content. Boxes as in new_ink_fraction(), counted in pixels of
    the blank form. Returns (n_boxes,) float64 >= 0.
    """
    return _new_ink_sums(image, boxes, blank, threshold)[0]


def new_ink_fraction(image, boxes, blank, threshold=INK_THRESHOLD, prior_area=0.0):
    """
    Number of new ink pixels inside each box divided by the number of pixels of the box plus prior_area (relative to
    the page area, see ink_prior_area(); 0 = the plain fraction): a box much larger than the prior gets about its ink
    coverage, a box much smaller about its new ink pixels per prior area, so a few stray new pixels in a tiny box
    stay small. Ink (ink_mask(): the
    image's own threshold) that the blank form does not explain (blank_form() is not template ink there). About 0
    for printed template text, and the ink coverage of the box for written content (a box that is filled with
    writing gets more than one with a stray new pixel, which a fraction of the box's ink would score 1). Boxes are
    dicts with relative x, y, w, h in the frame of the blank form, counted in whole pixels (at least one, clipped to
    the image); the image is resized to the blank form if needed. Returns (n_boxes,) float64 in 0..1.
    """
    count, area = _new_ink_sums(image, boxes, blank, threshold)
    H, W = blank.shape[:2]
    return count / (area + prior_area * H * W)


def ink_prior_area(pooled_training_annotations, percentile=INK_PRIOR_PERCENTILE, level=DEFAULT_CONTENT_LEVEL):
    """
    Prior area of new_ink_fraction() for a template component: the percentile of the areas (w * h, relative to the
    page area) of its training analysis boxes (the lines or the units, see content_boxes()), 0 if it has none
    """
    areas = [float(box["w"]) * float(box["h"]) for ann in pooled_training_annotations
             for box in content_boxes(ann, level)[0]]
    return float(np.percentile(areas, percentile)) if areas else 0.0


class InkCrossing:
    """
    Cost of crossing template ink along manhattan paths between points, from a blank form (blank_form(): 0 for
    template ink, 255 elsewhere), at its full resolution. The ink is averaged across a band of thickness (relative to
    the longer side) around the path: vertically for horizontal travel, horizontally for vertical travel. Prefix sums
    along the rows and columns of the two band images (float32, two arrays of the size of the blank form) give the ink
    of any horizontal or vertical segment in O(1).
    A manhattan path between a and b is one of two L shapes: horizontal at a's row then vertical at b's column ("h"), or
    vertical at a's column then horizontal at b's row ("v"); the cost is that of the cheaper one. Costs are the ink
    length of the path (sum of the band ink over its pixels) divided by the longer side, i.e. relative to the page like
    the centroid features: crossing a ruled line costs about its (dilated) width (about 0.003 at 300 dpi), travelling
    along printed text its length. With the boxes of the two points, the part of the path inside either box is not
    counted: a box sits on its own ink (printed text, or written content that is at the same place on most pages and
    so is template ink in the blank form), which says nothing about what lies between the two boxes.
    """

    def __init__(self, blank, thickness=INK_PATH_THICKNESS):
        gh, gw = blank.shape[:2]
        ink = (blank == 0).astype(np.float32)
        self.shape, self.side = (gh, gw), max(gh, gw)
        self.thickness = thickness
        self.band = band = max(1, int(round(thickness * self.side)))
        # band averages: across the rows for horizontal travel, across the columns for vertical travel. The prefix sums
        # are accumulated in float64 and kept in float32 (exact to well under a pixel of ink at page sizes)
        horizontal = cv2.blur(ink, (1, band), borderType=cv2.BORDER_REPLICATE)
        self.ph = np.zeros((gh, gw + 1), np.float32)
        self.ph[:, 1:] = np.cumsum(horizontal, axis=1, dtype=np.float64)
        del horizontal
        vertical = cv2.blur(ink, (band, 1), borderType=cv2.BORDER_REPLICATE)
        self.pv = np.zeros((gh + 1, gw), np.float32)
        self.pv[1:, :] = np.cumsum(vertical, axis=0, dtype=np.float64)

    def pixels(self, points):
        """(rows, cols) of the pixels of relative points (n, 2) of x, y"""
        gh, gw = self.shape
        p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        cols = np.clip(np.floor(p[:, 0] * gw), 0, gw - 1).astype(np.int64)
        rows = np.clip(np.floor(p[:, 1] * gh), 0, gh - 1).astype(np.int64)
        return rows, cols

    def rects(self, boxes):
        """(row0, col0, row1, col1) pixel rectangles (inclusive) of relative boxes (n, 4) of x, y, w, h"""
        gh, gw = self.shape
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        c0 = np.clip(np.floor(b[:, 0] * gw), 0, gw - 1).astype(np.int64)
        r0 = np.clip(np.floor(b[:, 1] * gh), 0, gh - 1).astype(np.int64)
        c1 = np.clip(np.ceil((b[:, 0] + b[:, 2]) * gw) - 1, c0, gw - 1).astype(np.int64)
        r1 = np.clip(np.ceil((b[:, 1] + b[:, 3]) * gh) - 1, r0, gh - 1).astype(np.int64)
        return r0, c0, r1, c1

    def _row_range(self, r, lo, hi):
        """band ink of horizontal segments at rows r, columns lo..hi (inclusive; 0 where hi < lo)"""
        hi1 = np.maximum(hi + 1, lo)
        return self.ph[r, hi1] - self.ph[r, np.minimum(lo, hi1)]

    def _col_range(self, c, lo, hi):
        """band ink of vertical segments at columns c, rows lo..hi (inclusive; 0 where hi < lo)"""
        hi1 = np.maximum(hi + 1, lo)
        return self.pv[hi1, c] - self.pv[np.minimum(lo, hi1), c]

    @staticmethod
    def _vertical_rows(r_from, r_to):
        """rows of a vertical leg from r_from (excluded, the corner or the start) to r_to (included): lo, hi"""
        down = r_to > r_from
        return np.where(down, r_from + 1, r_to), np.where(down, r_to, r_from - 1)

    def _leg_costs(self, r, lo, hi, axis, rects):
        """
        Band ink of axis-aligned legs (axis 1: horizontal at rows r, columns lo..hi; axis 0: vertical at columns r,
        rows lo..hi) minus the ink of their parts inside the rectangles: rects is a list of (sign, (r0, c0, r1, c1)),
        +1 to remove a rectangle's part, -1 to add back the part of an overlap counted twice
        """
        total = self._row_range(r, lo, hi) if axis == 1 else self._col_range(r, lo, hi)
        for sign, (r0, c0, r1, c1) in rects:
            if axis == 1:  # the row is inside the rectangle: the columns of the overlap
                inside = (r >= r0) & (r <= r1)
                part = self._row_range(r, np.maximum(lo, c0), np.minimum(hi, c1))
            else:
                inside = (r >= c0) & (r <= c1)
                part = self._col_range(r, np.maximum(lo, r0), np.minimum(hi, r1))
            total = total - sign * np.where(inside, part, 0.0)
        return np.maximum(total, 0.0)

    def costs(self, a, b, boxes_a=None, boxes_b=None):
        """
        Ink costs of the manhattan paths between every point of a (n, 2) and every point of b (m, 2) (relative x, y):
        (cost, horizontal_first), both (n, m): cost relative to the longer side, horizontal_first whether the cheaper
        path goes horizontally at a's row first (else vertically at a's column first). boxes_a (n, 4), boxes_b (m, 4):
        relative x, y, w, h of the boxes of the points; the parts of the paths inside them are not counted.
        Computed in chunks of rows of a, at most _INK_CHUNK pairs at once.
        """
        a = np.asarray(a, dtype=np.float64).reshape(-1, 2)
        b = np.asarray(b, dtype=np.float64).reshape(-1, 2)
        n, m = len(a), len(b)
        cost, horizontal_first = np.zeros((n, m)), np.zeros((n, m), dtype=bool)
        step = max(1, _INK_CHUNK // max(m, 1))
        for start in range(0, n, step):
            rows = slice(start, start + step)
            cost[rows], horizontal_first[rows] = self._costs(
                a[rows], b, None if boxes_a is None else np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)[rows],
                boxes_b)
        return cost, horizontal_first

    def _costs(self, a, b, boxes_a, boxes_b):
        """costs() of one chunk"""
        ra, ca = self.pixels(a)
        rb, cb = self.pixels(b)
        RA, CA = ra[:, None], ca[:, None]
        RB, CB = rb[None, :], cb[None, :]
        rects = []
        if boxes_a is not None and boxes_b is not None:
            A = tuple(x[:, None] for x in self.rects(boxes_a))
            B = tuple(x[None, :] for x in self.rects(boxes_b))
            # the overlap of the two boxes (empty where they do not overlap: then r1 < r0 or c1 < c0, nothing inside)
            AB = (np.maximum(A[0], B[0]), np.maximum(A[1], B[1]), np.minimum(A[2], B[2]), np.minimum(A[3], B[3]))
            rects = [(1, A), (1, B), (-1, AB)]
        # "h": horizontal at row ra from ca to cb, then vertical at column cb from ra (excluded) to rb
        lo_v, hi_v = self._vertical_rows(RA, RB)
        h = (self._leg_costs(RA, np.minimum(CA, CB), np.maximum(CA, CB), 1, rects)
             + self._leg_costs(CB, lo_v, hi_v, 0, rects))
        # "v": vertical at column ca from ra to rb (excluded, the corner), then horizontal at row rb from ca to cb
        lo_v, hi_v = self._vertical_rows(RB, RA)
        v = (self._leg_costs(CA, lo_v, hi_v, 0, rects)
             + self._leg_costs(RB, np.minimum(CA, CB), np.maximum(CA, CB), 1, rects))
        horizontal_first = h <= v
        return np.where(horizontal_first, h, v) / self.side, horizontal_first

    def paths(self, a, b, horizontal_first):
        """
        The manhattan paths of costs() between points a[i] and b[i] (pairs, (n, 2) each): (n, 3, 2) float32 relative
        x, y of the start, the corner and the end
        """
        a = np.asarray(a, dtype=np.float64).reshape(-1, 2)
        b = np.asarray(b, dtype=np.float64).reshape(-1, 2)
        hf = np.asarray(horizontal_first, dtype=bool).reshape(-1, 1)
        corner = np.where(hf, np.stack([b[:, 0], a[:, 1]], 1), np.stack([a[:, 0], b[:, 1]], 1))
        return np.stack([a, corner, b], axis=1).astype(np.float32)

    def summary(self):
        return {"used": True, "thickness": self.thickness, "band_pixels": self.band,
                "shape": list(self.shape)}


def box_centroids(boxes):
    """(n, 2) relative centroids x, y of box dicts"""
    return np.array([[b["x"] + b["w"] / 2, b["y"] + b["h"] / 2] for b in boxes], dtype=np.float64).reshape(-1, 2)


def box_xywh(boxes):
    """(n, 4) relative x, y, w, h of box dicts"""
    return np.array([[b["x"], b["y"], b["w"], b["h"]] for b in boxes], dtype=np.float64).reshape(-1, 4)


def uses_ink_crossing(weights=None):
    """Whether fit_unary() with these weights adds the ink crossing cost (weights["ink"] > 0)"""
    return {**DEFAULT_KNN_WEIGHTS, **(weights or {})}.get("ink", 0) > 0


def uses_content_feature(pooled_training_annotations, weights=None):
    """Whether fit_unary() with these weights uses the content feature (see UnaryModel): every page has landmarks"""
    weights = {**DEFAULT_KNN_WEIGHTS, **(weights or {})}
    return (weights.get("written_content", 0) > 0 and len(pooled_training_annotations) > 0 and
            all(ann.get("landmarks") is not None for ann in pooled_training_annotations))


def training_blank_form(pooled_training_annotations, weights=None, extra_images=None):
    """
    blank_form() of the training page images, then extra_images (unlabeled pages of the same template in the same
    frame, e.g. test pages aligned to the root: only their images are used), if the content feature is used with
    these training pages (else None). The more pages, the better the vote separates print from writing; with a
    single training page and no extra images, the page is its own blank form, and the new ink of its boxes is 0 (see
    blank_form()).
    """
    if not (uses_content_feature(pooled_training_annotations, weights) or uses_ink_crossing(weights)):
        return None
    return blank_form([ann.get("image") for ann in pooled_training_annotations] + list(extra_images or []))


def landmark_scale(pooled_training_annotations, level=DEFAULT_CONTENT_LEVEL):
    """
    Landmark density scale of the content feature: the LANDMARK_SCALE_PERCENTILE of the densities (landmark_density())
    of the training analysis boxes (the lines or the units, see content_boxes()), or their largest density if that
    percentile is 0 (most of them have no landmark), or 1 if every density is 0. The scaled density is clipped to
    0..1 (see content_inputs()).
    """
    train_density = np.concatenate([landmark_density(_content_annotation(ann, level)[0])
                                    for ann in pooled_training_annotations])
    scale = float(np.percentile(train_density, LANDMARK_SCALE_PERCENTILE)) if len(train_density) else 0.0
    if scale <= 0:
        scale = float(train_density.max()) if len(train_density) else 0.0
    return scale if scale > 0 else 1.0


CONTENT_FEATURE_NAMES = ["density", "new_ink", "density_x_new_ink"]

# level of analysis of the content feature (see content_boxes()): "line" computes the landmark density and the new ink
# of every OCR text line (its bounding box as the OCR gives it, annotation["line_boxes"][box["line"]]) and gives the
# result to each unit on the line, "unit" computes them on each unit's own box. Small units (a lone "/", a short word)
# have few pixels and landmarks, so their inputs are unstable; a line is large enough to tell print from writing.
# Units without a line box are analysed on their own box.
CONTENT_LEVELS = ("line", "unit")
DEFAULT_CONTENT_LEVEL = "line"


def _check_content_level(level):
    if level not in CONTENT_LEVELS:
        raise ValueError(f"unknown content level {level!r}, use one of {CONTENT_LEVELS}")


def content_boxes(annotation, level=DEFAULT_CONTENT_LEVEL):
    """
    The boxes on which the content feature of an annotation is analysed, and the analysis box of every box:
    (analysis boxes as {"x", "y", "w", "h"} dicts, (n_boxes,) int index of each box's analysis box).
    level "unit": the boxes themselves. level "line": the bounding box of the OCR text line of each box as the OCR
    gives it, annotation["line_boxes"][box["line"]], once per line (in order of first appearance). A box without a
    line box (no "line_boxes" in the annotation, or "line" missing, None, negative or out of range) is analysed on its
    own box.
    """
    _check_content_level(level)
    boxes = annotation["boxes"]
    line_boxes = annotation.get("line_boxes") if level == "line" else None
    if not line_boxes:
        return list(boxes), np.arange(len(boxes))
    analysis, index, of_box = [], {}, np.zeros(len(boxes), dtype=np.int64)
    for i, box in enumerate(boxes):
        line = box.get("line")
        if line is not None and 0 <= line < len(line_boxes):
            key, target = ("line", line), line_boxes[line]
        else:
            key, target = ("box", i), box
        if key not in index:
            index[key] = len(analysis)
            analysis.append(target)
        of_box[i] = index[key]
    return analysis, of_box


def _content_annotation(annotation, level):
    """The annotation with its analysis boxes (content_boxes()) as "boxes", and the analysis box of every box"""
    boxes, of_box = content_boxes(annotation, level)
    return {**annotation, "boxes": boxes}, of_box


def content_inputs(annotation, landmark_scale, blank, prior_area=0.0, level=DEFAULT_CONTENT_LEVEL):
    """
    (n_boxes, 3) inputs of the content logistic regression of the boxes of an annotation (needs "landmarks"), in the
    frame of one template component: [d, i, d * i] with d = landmark density / landmark_scale clipped to 0..1 and
    i = new ink fraction against the blank form of the component, with the prior area of the component
    (new_ink_fraction(), ink_prior_area(), see ContentModel).
    level: where d and i are measured (see content_boxes()): "line" (default) on the OCR text line of each box, every
    box on a line getting the line's inputs; "unit" on each box itself. landmark_scale and prior_area must come from
    the same level.
    """
    analysis, of_box = _content_annotation(annotation, level)
    density = landmark_density(analysis)
    if density is None:
        raise ValueError("the unary model uses landmark counts (the training pages have \"landmarks\"), "
                         "but the test annotation has no \"landmarks\"")
    d = np.minimum(density / landmark_scale, 1.0)
    i = new_ink_fraction(analysis["image"], analysis["boxes"], blank, prior_area=prior_area)
    return np.stack([d, i, d * i], axis=1)[of_box].reshape(-1, len(CONTENT_FEATURE_NAMES))


def content_labels(pooled_training_annotations):
    """Targets of the content logistic regression: whether each training box is a field (not background)"""
    return np.array([box["label"] != BACKGROUND_LABEL for ann in pooled_training_annotations for box in ann["boxes"]],
                    dtype=bool)


def content_training_data(pooled_training_annotations, weights=None, blank=None, content_level=DEFAULT_CONTENT_LEVEL):
    """
    (X, y) training rows of the content logistic regression of one template component (content_inputs() of its
    training boxes in its own frame, with its own landmark scale, blank form and ink prior area, and
    content_labels()), for fitting
    one ContentRegression on several components (see UnaryModel(content_regression=...)). None if fit_unary() with
    these weights does not use the content feature on these pages (see uses_content_feature()).
    blank: the blank form (training_blank_form()), if already computed.
    content_level: level of analysis of the inputs, "line" or "unit" (see content_boxes()). Every box is still one row
    (with its own label), so with "line" the boxes of one line share their inputs.
    """
    if not uses_content_feature(pooled_training_annotations, weights):
        return None
    scale = landmark_scale(pooled_training_annotations, content_level)
    if blank is None:
        blank = training_blank_form(pooled_training_annotations, weights)
    prior = ink_prior_area(pooled_training_annotations, level=content_level)
    X = np.vstack([content_inputs(ann, scale, blank, prior, content_level) for ann in pooled_training_annotations])
    return X, content_labels(pooled_training_annotations)


class ContentRegression:
    """
    The logistic regression of ContentModel: P(not background) from rows of content_inputs(). Fitted on the training
    boxes of one template component (ContentModel) or on those of many components stacked together (each in its own
    frame, see content_training_data()), in which case every component shares it.
    class_weight="balanced", so that the few field boxes are not swamped by the background boxes. If the rows have a
    single class, the probability is a constant (1 if they are all fields, else 0).
    """

    def __init__(self, X, y, C=1.0):
        X = np.asarray(X, dtype=np.float64).reshape(-1, len(CONTENT_FEATURE_NAMES))
        y = np.asarray(y, dtype=bool)
        self.feature_names = list(CONTENT_FEATURE_NAMES)
        self.n_train, self.n_fields = len(y), int(y.sum())
        self.model, self.constant = None, None
        if len(y) == 0 or y.all() or not y.any():
            self.constant = float(len(y) > 0 and y.all())
        else:
            self.model = LogisticRegression(alpha=1.0 / C, class_weight="balanced", max_iter=1000).fit(X, y)

    @classmethod
    def from_training_data(cls, data, C=1.0):
        """
        One regression from the content_training_data() of several template components (None entries are skipped);
        None if there is no data
        """
        data = [d for d in data if d is not None]
        if not data:
            return None
        return cls(np.vstack([X for X, _ in data]), np.concatenate([y for _, y in data]), C=C)

    def probability(self, X):
        """P(not background) of rows of content_inputs()"""
        if self.model is None:
            return np.full(len(X), self.constant)
        return self.model.predict_proba(X)[:, 1]

    def summary(self):
        """Inputs, coefficients and intercept (None for a constant model), for inspection"""
        out = {"inputs": self.feature_names, "coef": None, "intercept": None, "constant": self.constant,
               "n_train": self.n_train, "n_fields": self.n_fields}
        if self.model is not None:
            out.update(coef=self.model.coef_[0].tolist(), intercept=float(self.model.intercept_[0]))
        return out


class ContentModel:
    """
    P(not background) of OCR boxes in the frame of one template component, a logistic regression (ContentRegression)
    fitted on the training boxes (background vs any field). Inputs, see inputs():
      d = landmark density / landmark_scale clipped to 0..1 (printed template content has many landmarks)
      i = new ink pixels against the blank form per (pixel of the box + prior_area) (written content is new ink)
    and features [d, i, d * i]. blank: the blank form (training_blank_form(), which can add unlabeled pages of the
    template); None makes it from the training page images. prior_area: the prior area of new_ink_fraction() (relative
    to the page area); None (default) is ink_prior_area() of the training pages. With a single training page and no other pages, the page
    is its own blank form: i is 0 on every training box, so the fit gives i (and d * i) no weight.
    class_weight="balanced", so that the few field boxes are not swamped by the background boxes. If the training
    boxes have a single class, the probability is a constant (1 if they are all fields, else 0).
    regression: a ContentRegression already fitted, e.g. on the training boxes of every template component
    (ContentRegression.from_training_data()), used instead of fitting one on this component's boxes. The inputs are
    still computed in this component's frame, with its landmark scale and blank form. None (default): fit on this
    component alone.
    """

    def __init__(self, pooled_training_annotations, landmark_scale, blank=None, C=1.0, regression=None,
                 prior_area=None, level=DEFAULT_CONTENT_LEVEL):
        _check_content_level(level)
        self.level = level
        self.landmark_scale = landmark_scale
        self.prior_area = ink_prior_area(pooled_training_annotations, level=level) if prior_area is None else prior_area
        if blank is None:
            blank = blank_form([ann["image"] for ann in pooled_training_annotations])
        self.blank = blank
        self.feature_names = list(CONTENT_FEATURE_NAMES)
        X = np.vstack([self.inputs(ann) for ann in pooled_training_annotations])
        self.shared = regression is not None
        self.regression = regression if regression is not None else ContentRegression(
            X, content_labels(pooled_training_annotations), C=C)
        self.model, self.constant = self.regression.model, self.regression.constant
        self.train_inputs = X

    def inputs(self, annotation):
        """(n_boxes, n_inputs) logistic regression inputs of the boxes of an annotation (needs "landmarks"), measured at
        self.level (see content_boxes())"""
        return content_inputs(annotation, self.landmark_scale, self.blank, self.prior_area, self.level)

    def probability(self, X):
        """P(not background) of rows of inputs()"""
        return self.regression.probability(X)

    def summary(self):
        """Inputs, coefficients and intercept (None for a constant model), for inspection; "shared": whether the
        regression is shared by several template components (fitted on all of them) rather than fitted on this one"""
        return {**self.regression.summary(), "shared": self.shared, "level": self.level}


def unary_potential(test_annotation, pooled_training_annotations, k=3, weights=None, smoothing=0.01,
                    label_balance=0.0, blank=None, content_regression=None,
                    ink_thickness=INK_PATH_THICKNESS, content_level=DEFAULT_CONTENT_LEVEL):
    """
    Calculate unary potential for different possible labels of bounding boxes in test_annotation based on k-NN to the training annotation

    k-NN features: the centroid of the box (cx, cy), each multiplied by its weight (weights overrides DEFAULT_KNN_WEIGHTS key by key).
    If every training annotation has "landmarks" (stable visual features of the root template, see
    landmark_counts()) and weights["written_content"] > 0, the content probability of the box is one more feature (see
    ContentModel): P(not background) of a logistic regression fitted on the training boxes, from the landmark density
    (landmark_density() divided by the LANDMARK_SCALE_PERCENTILE of the training boxes' densities, clipped to 0..1)
    and the new ink fraction against the blank form with a prior area (new_ink_fraction(), ink_prior_area()) and the interaction of the two. The test annotation then needs "landmarks" too, and its image in the frame of the training
    pages. Set weights={"written_content": 0} to turn it off.
    blank: the blank form (training_blank_form()), if already computed; None computes it from the training pages.
    content_regression: a ContentRegression fitted on the training boxes of every template component
                        (ContentRegression.from_training_data() of their content_training_data()), shared instead of
                        the logistic regression fitted on these training pages alone. None (default): fitted on these
                        pages. The inputs are computed in the frame of these pages either way.
    content_level: level of analysis of the content feature (see content_boxes()): "line" (default) measures the
                   landmark density and new ink on each OCR text line and gives the probability of the line to every
                   unit on it (the annotations need "line_boxes" and the units "line", else a unit is analysed on its
                   own box); "unit" on each unit's box.
    k-NN distance: the manhattan distance of the weighted features plus weights["ink"] times the ink crossing cost of
    the manhattan path between the box centroids over the blank form (InkCrossing(blank, ink_thickness)), if weights["ink"] > 0 and there is a blank form.
    label_balance: optional inverse class size weighting of the neighbour votes (see class_balance_weights()).
                   0 (default) is plain inverse distance k-NN. With label_balance > 0 every neighbour's vote is also
                   multiplied by (size of its label) ** -label_balance, so that the dominant BACKGROUND_LABEL (and
                   other frequent labels) do not outvote rare fields just by being more numerous.

    Returns: (U, labels) where U[p, a] is the log probability of box p having label labels[a], shape (n_boxes, n_labels)
    """
    return fit_unary(pooled_training_annotations, k=k, weights=weights, smoothing=smoothing,
                     label_balance=label_balance, blank=blank, content_regression=content_regression,
                     ink_thickness=ink_thickness, content_level=content_level)(test_annotation)


def fit_unary(pooled_training_annotations, **kwargs):
    """
    The training side of unary_potential() (same keyword arguments), done once: training features (and the content
    model), the k-NN index and the vote weights. Returns a UnaryModel; model(test_annotation) gives the same
    (U, labels) as unary_potential(test_annotation, pooled_training_annotations, **kwargs).
    """
    return UnaryModel(pooled_training_annotations, **kwargs)


class UnaryModel:
    """Fitted unary potential, see fit_unary()"""

    def __init__(self, pooled_training_annotations, k=3, weights=None, smoothing=0.01, label_balance=0.0,
                 blank=None, content_regression=None, ink_thickness=INK_PATH_THICKNESS,
                 content_level=DEFAULT_CONTENT_LEVEL):
        if label_balance < 0:
            raise ValueError(f"label_balance must be >= 0, got {label_balance}")
        unknown = set(weights or {}) - set(DEFAULT_KNN_WEIGHTS)
        if unknown:
            raise ValueError(f"unknown k-NN weight keys {sorted(unknown)}, use {sorted(DEFAULT_KNN_WEIGHTS)} "
                             "(the geometry features are the box centroid cx, cy)")
        self.weights = weights = {**DEFAULT_KNN_WEIGHTS, **(weights or {})}
        _check_content_level(content_level)
        self.content_level = content_level
        self.labels = labels = label_list(pooled_training_annotations)
        self.smoothing = smoothing

        # training boxes are all labeled boxes of the training pages, including background
        train = [(ann["image"], box) for ann in pooled_training_annotations for box in ann["boxes"]]
        self.n_train = len(train)
        self.k = k
        # where every training box comes from, for explain() / training_table(): the "key" of its page (if the page
        # annotation has one) and the box itself in the frame of the training pages
        self.train_boxes = [{"key": ann.get("key"), "label": box["label"], "text": box.get("text", ""),
                             "x": float(box["x"]), "y": float(box["y"]), "w": float(box["w"]), "h": float(box["h"])}
                            for ann in pooled_training_annotations for box in ann["boxes"]]
        self.use_written_content, self.content = False, None
        self.use_ink, self.ink = False, None
        if not train:
            self.nn = None
            self.train_feats = np.zeros((0, len(GEOMETRY_FEATURES)))
            return
        train_labels = [box["label"] for _, box in train]

        # content feature: only if its weight is used and every training page has landmarks (the test pages then must
        # have them too). Densities (landmarks per box area) are scaled so that the LANDMARK_SCALE_PERCENTILE of the
        # training boxes' densities is 1, then clipped to 0..1. If that percentile is 0 (most training boxes have no
        # landmark), the largest training density is 1 instead. A logistic regression of background vs field on the
        # scaled density, the new ink fraction against the blank form (with the INK_PRIOR_PERCENTILE of the training
        # box areas added to every box's area) and their interaction gives P(not background),
        # the k-NN feature (see ContentModel). With content_regression (a ContentRegression fitted on the training boxes
        # of every template component) that regression is used instead of fitting one on these pages
        self.use_written_content = uses_content_feature(pooled_training_annotations, weights)
        if blank is None and (self.use_written_content or uses_ink_crossing(weights)):
            blank = training_blank_form(pooled_training_annotations, weights)
        if self.use_written_content:
            self.landmark_scale = landmark_scale(pooled_training_annotations, content_level)
            self.ink_prior_area = ink_prior_area(pooled_training_annotations, level=content_level)
            self.content = ContentModel(pooled_training_annotations, self.landmark_scale, blank,
                                        regression=content_regression, prior_area=self.ink_prior_area,
                                        level=content_level)
            train_written = self._content_feature(self.content.train_inputs)
        else:
            train_written = np.zeros((len(train), 0))

        train_feats = np.hstack([self._geometry(train), train_written])
        self.train_feats = train_feats

        # ink crossing cost of the manhattan paths between the box centroids over the blank form
        self.use_ink = uses_ink_crossing(weights) and blank is not None
        if self.use_ink:
            self.ink = InkCrossing(blank, ink_thickness)
            self.train_centroids = box_centroids([b for _, b in train])
            self.train_xywh = box_xywh([b for _, b in train])

        # k-NN vote: every neighbour votes for its label with its inverse distance, times the class weight of its
        # label. The vote is done here rather than in KNeighborsClassifier so that each weight is tied to its
        # neighbour by index
        label_index = {label: a for a, label in enumerate(labels)}
        self.train_label_index = np.array([label_index[label] for label in train_labels])
        self.train_weight = class_balance_weights(train_labels, labels, label_balance)[self.train_label_index]
        # precomputed distances (manhattan of the features plus the weighted ink crossing cost, see _distances()) of
        # the test boxes to the training boxes are given to kneighbors(). With metric="precomputed" the fitted matrix
        # only sets the number of training boxes (the queries are rows of test-to-training distances), so it is the
        # sparse graph of the zero self-distances rather than the dense n_train x n_train matrix
        n_train = len(train)
        self_distances = sparse.csr_matrix((np.zeros(n_train), (np.arange(n_train), np.arange(n_train))),
                                           shape=(n_train, n_train))
        self.nn = NearestNeighbors(n_neighbors=min(k, n_train), metric="precomputed").fit(self_distances)

    def _distances(self, feats, boxes=None):
        """
        (D, ink, horizontal_first), each (n_boxes, n_train): the k-NN distance D, the manhattan distance of the
        weighted features plus weights["ink"] times the unweighted ink crossing cost ink of the manhattan path between
        the box centroids, outside the two boxes (InkCrossing.costs(); ink and horizontal_first are None without the
        ink term)
        """
        D = cdist(feats, self.train_feats, metric="cityblock")
        if not self.use_ink:
            return D, None, None
        ink, horizontal_first = self.ink.costs(box_centroids(boxes), self.train_centroids, box_xywh(boxes),
                                               self.train_xywh)
        return D + self.weights["ink"] * ink, ink, horizontal_first

    def _geometry(self, boxes):
        w = self.weights
        return np.array([[(box["x"] + box["w"] / 2) * w["cx"], (box["y"] + box["h"] / 2) * w["cy"]]
                         for _, box in boxes]).reshape(-1, len(GEOMETRY_FEATURES))

    def _content_feature(self, inputs):
        """(n, 1) weighted content feature: P(not background) of ContentModel inputs, times weights["written_content"]"""
        return (self.content.probability(inputs) * self.weights["written_content"])[:, None]

    def content_probability(self, annotation):
        """P(not background) of the boxes of an annotation (ContentModel), None if the feature is not used"""
        if not self.use_written_content:
            return None
        return self.content.probability(self.content.inputs(annotation))

    def feature_names(self):
        """Names of the k-NN feature columns (of the matrices of explain() and train_feats)"""
        names = list(GEOMETRY_FEATURES)
        return names + (["written_content"] if self.use_written_content else [])

    def feature_scales(self):
        """
        Multiplier of every k-NN feature column: column = raw feature * scale, so raw = column / scale. Geometry: its
        weight. Written content: weights["written_content"] (the raw feature is the content probability of ContentModel, 0..1).
        """
        w = self.weights
        scales = [w[name] for name in GEOMETRY_FEATURES]
        if self.use_written_content:
            scales.append(w["written_content"])
        return np.array(scales, dtype=np.float64)

    def training_table(self):
        """The training side of the k-NN, for inspection: feature names and scales, labels and the training boxes"""
        return {"feature_names": self.feature_names(), "feature_scales": self.feature_scales(),
                "labels": list(self.labels), "k": self.k,
                "weights": dict(self.weights), "boxes": self.train_boxes, "features": self.train_feats,
                "landmark_scale": getattr(self, "landmark_scale", None),
                "ink_prior_area": getattr(self, "ink_prior_area", None),
                "ink": self.ink.summary() if self.use_ink else {"used": False},
                "content_model": self.content.summary() if self.content is not None else None}

    def __call__(self, test_annotation):
        details = self.explain(test_annotation, ink_paths=False)
        return details["U"], details["labels"]

    def explain(self, test_annotation, ink_paths=True):
        """
        The unary potential with everything it was computed from:
          "U", "labels": as __call__() (log probabilities, shape (n_boxes, n_labels))
          "features": (n_boxes, n_features) weighted k-NN features of the test boxes (see feature_names(),
                      feature_scales())
          "neighbours": (n_boxes, n_neighbours) indices of the nearest training boxes (rows of train_feats and
                        train_boxes), sorted by distance, "distances": their distances (manhattan + ink term), "votes": their votes
                        (inverse distance times class weight, before normalization)
          "ink_costs": (n_boxes, n_neighbours) unweighted ink crossing costs of the manhattan paths to the neighbours,
                       outside the two boxes (relative to the longer page side; the distance has weights["ink"] times
                       them), None without the ink term
          "ink_paths": (n_boxes, n_neighbours, 3, 2) float32 the cheaper manhattan path to every neighbour (relative
                       x, y in the frame of the training pages of the box centroid, the corner and the neighbour's
                       centroid), if ink_paths and the ink term is used, else None
        """
        labels = self.labels
        test = [(test_annotation["image"], box) for box in test_annotation["boxes"]]
        if not test:
            n_nb = min(self.k, self.n_train)
            return {"U": np.zeros((0, len(labels))), "labels": labels,
                    "features": np.zeros((0, len(self.feature_names()))),
                    "neighbours": np.zeros((0, n_nb), dtype=np.int64), "distances": np.zeros((0, n_nb)),
                    "votes": np.zeros((0, n_nb)), "ink_costs": np.zeros((0, n_nb)) if self.use_ink else None,
                    "ink_paths": np.zeros((0, n_nb, 3, 2), np.float32) if self.use_ink and ink_paths else None}
        if self.nn is None:
            raise ValueError("no training boxes")
        if self.use_written_content:
            test_written = self._content_feature(self.content.inputs(test_annotation))
        else:
            test_written = np.zeros((len(test), 0))
        test_feats = np.hstack([self._geometry(test), test_written])

        test_boxes = [box for _, box in test]
        D, ink, horizontal_first = self._distances(test_feats, test_boxes if self.use_ink else None)
        dist, neighbours = self.nn.kneighbors(D)  # shape (n_test, n_neighbours), sorted by distance
        ink_costs, paths = None, None
        if self.use_ink:
            rows = np.arange(len(test))[:, None]
            ink_costs = ink[rows, neighbours]
            if ink_paths:
                n_nb = neighbours.shape[1]
                paths = self.ink.paths(np.repeat(box_centroids(test_boxes), n_nb, axis=0),
                                       self.train_centroids[neighbours.ravel()],
                                       horizontal_first[rows, neighbours].ravel()).reshape(len(test), n_nb, 3, 2)

        # inverse distance as in KNeighborsClassifier(weights="distance"): if a query has zero distance neighbours
        # (exact matches), only they vote, with equal weight
        with np.errstate(divide="ignore"):
            vote = 1.0 / dist
        exact = np.isinf(vote)
        exact_row = exact.any(axis=1)
        vote[exact_row] = exact[exact_row]
        vote *= self.train_weight[neighbours]

        # sum the votes per label, U[p, a] = sum of the votes of neighbours of box p with label labels[a]
        U = np.zeros((len(test), len(labels)))
        np.add.at(U, (np.arange(len(test))[:, None], self.train_label_index[neighbours]), vote)
        U /= U.sum(axis=1, keepdims=True)

        # smoothing keeps labels without neighbours possible (finite log probability)
        U = (U + self.smoothing) / (1 + len(labels) * self.smoothing)
        return {"U": np.log(U), "labels": labels, "features": test_feats, "neighbours": neighbours,
                "distances": dist, "votes": vote, "ink_costs": ink_costs, "ink_paths": paths}
