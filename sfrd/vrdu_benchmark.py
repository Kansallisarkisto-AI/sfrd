# VRDU benchmark (https://arxiv.org/abs/2211.15421) predictions with SfRD alignment, for one or more few-shot splits.
#
# For every split file (few_shot-splits/*.json):
#   1. Every page of the training documents is a root (an annotated template page).
#      a. Training pages to each other: copies of the training pages are aligned to the roots with align_pages(),
#         a copy never directly to its own root. Every aligned copy links its page to its owner root, and the
#         connected components of these links are the groups of training pages of one template (or of templates
#         that can be chained to each other).
#      b. Test pages: aligned to the roots with align_pages(). The owner root of a test page is its closest
#         template; the test page gets an affine transform to it and a thin plate spline correction.
#      c. Pooling: for every closest template R (the owner of at least one test page), the other training pages of
#         R's connected component are aligned to R with align_pages() (the same flow as the other pages, with R as the
#         only root), so that the annotations of the whole component can be used in the frame of R.
#   2. Every test page is warped into the frame of its closest template R (image and OCR units). The training set of
#      R is R itself, then the other training pages of its component aligned to R (most inliers first), warped into
#      the frame of R: their images, labeled OCR units, line items and standard field boxes.
#   3. Line items: the line item code (sfrd.lineitems, see sfrd/lineitems/inference.py) labels the OCR units of the test
#      page and links them into line items, trained on the pooled training set of R.
#   4. Standard (unrepeated) fields, two modes:
#      "standard":  the template is applied mechanically, with the association of the SfRD CLI (cli.py,
#                   --association_overlap_threshold). The template box of a field is its annotated box on the first
#                   page of the training set that has the field (R itself first, then the pooled pages). An OCR text
#                   line belongs to the field if its overlap score with the box (cli_helpers.line_overlap_score:
#                   0.5 * inter / line area + 0.5 * inter / box area, each part zeroed below the threshold) is at
#                   least the threshold, and it is then clipped between the left and right sides of the box
#                   (cli_helpers.clip_line_to_ann_complex, unbounded vertically), here at OCR unit level: the units of
#                   the line with at least clip_min_token_fraction of their width between the sides.
#      "standarditem": all the standard fields of a training page form one line item (see
#                   with_standard_item()): their OCR units are labeled with the field on the pooled training pages
#                   and put into one extra line item per page, in the order of the standard fields in meta.json, so
#                   the line item model learns the offsets between the standard fields (pairwise potentials) as it
#                   does for the fields of a real line item. fit_model() then links the standard field units of the
#                   test page into such a line item, at most one per page (fit_model(single_item_labels=...)).
#                   VRDU annotates only the written content of a field on each page, not the maximum writable area
#                   of the template, so the box of one template page does not cover longer content on other pages;
#                   labeling units does not have that limit.
#                   A field annotated more than once on a page (e.g. property) gets an alias label for each further
#                   occurrence on the page (in annotation order: "property", then "property@2", ...), so the
#                   occurrences are separate fields of the line item for the optimization model, each with its own
#                   offsets and its own entity. The aliases are mapped back to their field with a lookup table
#                   (RootModel.alias_field), not by parsing the label.
#                   The fields are read from every fitted standard field line item as the fields of a real line
#                   item are, so every page (and every standard field line item) gives its own copy, in page order,
#                   as VRDU annotates an unrepeated field on every page where it appears. The VRDU toolkit keeps the
#                   first copy of an unrepeated field (benchmark_utils.remove_redundant_unrepeated_entities).
#                   Small line item dropping (--keep_small) only applies to the real line items, with their own
#                   minimum number of fields.
#                   A missing standard field is charged its presence penalty on every page (the skip penalty scaled
#                   by the probability that a page has it, by the rule of succession over the pooled training pages,
#                   see lineitems.potentials.presence_probability()), whether or not a standard field line item
#                   is found, and the chain of the standard field line item charges nothing for it
#                   (fit_model(presence_penalty=...)); --chain_standard_skip restores the chain costs.
#   5. The predictions are written in the format of the VRDU evaluation toolkit
#      (vrdu.evaluate --extraction_path): <output_dir>/<mode>/<split name>-<eval set>_predictions.json with
#      {"meta": {...}, "results": {filename: [[entity_name, [text, [page, x1, y1, x2, y2], [[start, end], ...]]], ...]}}
#      Line item fields are listed one line item after another, each in OCR text order, which is the order of the
#      nested entity names in the VRDU annotations. The toolkit regroups the flat list into line items, starting a
#      new line item when a field name repeats, so line items are ordered such that every line item starts with a
#      field of the previous one where possible (see order_line_items_for_grouping()).
#
# Usage:
#   python -m sfrd.vrdu_benchmark --dataset_dir /path/to/vrdu/ad-buy-form --output_dir out \
#       [--splits 'DeepForm-kno_template-*'] [--standard_fields standard standarditem] [--processes 2]
# then (the toolkit reads main/dataset.jsonl, uncompressed: gunzip -k main/dataset.jsonl.gz):
#   python -m vrdu.evaluate --base_dirpath /path/to/vrdu/ad-buy-form --extraction_path out/standard \
#       --eval_output_path out/standard-results.tsv
#
# Validation set (--eval_set valid): instead of the test documents of a split, all validation documents of the split
# (its "valid" list, as is) are predicted, with the same training documents. The predictions are written to
# <output_dir>/<mode>/<split name>-valid_predictions.json (next to any -test_predictions.json of a test run), and the
# diagnostics to <output_dir>/diagnostics/<split name>-valid.json. Evaluate them with a VRDU toolkit that supports
# the validation set:
#   python -m vrdu.evaluate --base_dirpath /path/to/vrdu/ad-buy-form --extraction_path out/standard \
#       --eval_set valid --eval_output_path out/standard-valid-results.tsv
#
# k-NN features (--save_knn): <output_dir>/<mode>/<split name>-<eval set>_knn.pkl.gz (gzip pickle of plain dicts,
# lists and numpy arrays) with the unary k-NN of the (glued) units of every predicted page, for inspection (e.g. with
# the VRDU viewer):
#   {"meta": {"split", "eval_set", "mode", "unit", "glue", "format": 1},
#    "training": {root key: UnaryModel.training_table() of the root's model of this mode: "feature_names",
#                 "feature_scales" (column = raw feature * scale), "labels", "k", "weights",
#                 "landmark_scale", "boxes" ([{"key", "label", "text", "x", "y", "w", "h"}] in the root frame),
#                 "ink" ({"used", "thickness", "band_pixels", "shape"}: the ink crossing term of the
#                 distance, see potentials.InkCrossing),
#                 "features" ((n_train, n_features) float32)},
#    "pages": {page key: {"root", "units" ([{"text", "box": [x, y, w, h] in the root frame,
#                                            "orig": [x, y, w, h] in the page's own frame, "label": fitted label}]),
#                         "features" ((n_units, n_features) float32), "neighbours" ((n_units, k) int32, rows of the
#                         root's training "features"), "distances", "votes" ((n_units, k) float32),
#                         "ink_costs" ((n_units, k) float32 unweighted ink crossing costs of the manhattan paths
#                         between the unit's centroid and each neighbour's, relative to the longer page side;
#                         "distances" has weights["ink"] times them; None without the ink term), "ink_paths"
#                         ((n_units, k, 3, 2) float32 relative x, y in the root frame of the unit's centroid, the
#                         corner of the cheaper manhattan path and the neighbour's centroid; None without the ink term),
#                         "log_U" ((n_units, n_labels) float32, columns: the root's "labels"),
#                         "line_items" (fitted line items, lists of unit indices),
#                         "edges" ([[p, q, label_a, label_b]] chosen by fit_model(), before small line items are
#                         dropped; between two fields p and q are the first units (heads) of the fields, inside a
#                         field consecutive units), "fit_status", "fit_value"}}}
# The training table also has "pairwise" (None without training line items): {"pairs": [[label_a, label_b]],
# "params": [{"same" | "null": {"mu", "sigma", "nu": [dx, dy]}}] (Student-t parameters of each pair, so that
# P[p, q] = sum over both axes of t.logpdf(d; same) - t.logpdf(d; null), d = top left corner of q - that of p, in the
# root frame), "skip_costs" (skip cost of an edge of each pair), "before", "after" ({label: cost of starting / ending a
# line item with it}), "unary_weight", "pairwise_weight", "skip_penalty" (as charged by the chains),
# "presence_penalty" ({label: cost of no unit having the label}, the standard fields in the standarditem mode),
# "single_item_labels" (labels with at most one line item per page, the standard fields in the standarditem mode)}, the
# objective of fit_model() being unary_weight * U + sum over chosen edges of (pairwise_weight * P - skip cost) - start
# and end costs - presence penalties of the missing presence fields.
# The training table's "content_model" has the logistic regression of the unary content feature (the "landmarks"
# column, P(not background) times its weight): {"inputs", "coef", "intercept", "constant", "n_train", "n_fields",
# "shared"}. With --content_model global (default) it is fitted once per mode and level on the pooled training boxes of
# every closest template ("shared": true, the same coefficients in every training table of the mode; also in the
# diagnostics as "global_content_models"); with --content_model template on the closest template's own pooled pages.
# The token level k-NN that decides the gluing of sub-tokens is not saved.

import argparse
import collections
import fnmatch
import gzip
import inspect
import json
import multiprocessing as mp
import os
import pickle
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

from .annotations_vrdu import line_item_fields_from_meta, ocr_boxes, ocr_line_boxes, record_to_pages
from .lineitems.inference import PreparedTraining, label_page_prepared, prepared_content_training_data
from .lineitems.optimization import (chain_penalties, fields_after, fields_before, fit_model,
                                     skip_penalty_per_field, skipped_fields)
from .lineitems.postprocessing import drop_small_line_items
from .lineitems.potentials import (BACKGROUND_LABEL, BLANK_MAX_PAGES, CONTENT_LEVELS, DEFAULT_CONTENT_LEVEL,
                                   DEFAULT_KNN_WEIGHTS, ContentRegression, min_line_item_fields, training_blank_form)

MODES = ("standard", "standarditem")
# --content_model: "global" fits the logistic regression of the unary content feature once per mode and level (token,
# unit) on the training boxes of every closest template's pooled training set (each in its own root frame, with its own
# landmark scale and blank form) and every closest template uses it; "template" fits one per closest template
CONTENT_MODEL_SCOPES = ("global", "template")


# ----------------------------------------------------------------------------------------------------------------
# Dataset and rendering


def load_dataset(dataset_dir):
    """meta.json and {filename: record} of <dataset_dir>/main/dataset.jsonl(.gz)"""
    main = Path(dataset_dir) / "main"
    with open(main / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    path = main / "dataset.jsonl.gz"
    opener = gzip.open if path.exists() else open
    path = path if path.exists() else main / "dataset.jsonl"
    records = {}
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            records[record["filename"]] = record
    return meta, records


def standard_field_names(meta):
    """
    Unrepeated (standard) fields. As in the VRDU toolkit (benchmark_utils), a meta.json without
    entity_appearance_pattern (e.g. registration-form) means every entity of entity_name_to_match_func is unrepeated.
    """
    patterns = meta.get("entity_appearance_pattern",
                        {name: "unrepeated" for name in meta.get("entity_name_to_match_func", {})})
    return [name for name, pattern in patterns.items() if pattern == "unrepeated"]


def image_path(cache_dir, filename, page):
    return str(Path(cache_dir) / f"{Path(filename).stem}__p{page:03d}.png")


def _ink_inside(gray, token_boxes):
    """Fraction of dark pixels of the page that are inside the OCR token boxes (relative x1, y1, x2, y2)"""
    ink = gray < 128
    H, W = ink.shape
    mask = np.zeros_like(ink)
    for x1, y1, x2, y2 in token_boxes:
        mask[int(y1 * H):int(np.ceil(y2 * H)), int(x1 * W):int(np.ceil(x2 * W))] = True
    return (ink & mask).sum() / max(ink.sum(), 1)


def _render_document(task):
    """Render the pages of one PDF as PNGs in the orientation of the OCR (some pages were OCRed rotated by 90 degrees)"""
    import pypdfium2 as pdfium

    pdf_path, pages, dpi, cache_dir, filename = task
    todo = [p for p in pages if not os.path.exists(image_path(cache_dir, filename, p[0]))]
    if not todo:
        return 0
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        for page_id, ocr_aspect, token_boxes in todo:
            rgb = np.array(pdf[page_id].render(scale=dpi / 72).to_pil().convert("RGB"))
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            aspect = img.shape[1] / img.shape[0]
            if (aspect > 1) != (ocr_aspect > 1) and abs(np.log(aspect / ocr_aspect)) > 0.2:
                # OCR was done on a rotated page: rotate the way that puts the most ink inside the token boxes
                candidates = [cv2.rotate(img, code) for code in (cv2.ROTATE_90_CLOCKWISE,
                                                                 cv2.ROTATE_90_COUNTERCLOCKWISE)]
                img = max(candidates, key=lambda c: _ink_inside(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), token_boxes))
            cv2.imwrite(image_path(cache_dir, filename, page_id), img)
    finally:
        pdf.close()
    return len(todo)


def render_pages(dataset_dir, records, filenames, cache_dir, dpi=100, processes=2):
    """Render every page of the given documents into cache_dir (pages already there are kept)"""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    tasks = []
    for filename in filenames:
        pages = []
        for page in records[filename]["ocr"]["pages"]:
            if os.path.exists(image_path(cache_dir, filename, page["page_id"])):
                continue
            dim = page["dimension"]
            boxes = [token["bbox"][1:] for token in page["tokens"]]
            pages.append((page["page_id"], dim["width"] / dim["height"], boxes))
        if pages:
            tasks.append((str(Path(dataset_dir) / "main" / "pdfs" / filename), pages, dpi, str(cache_dir), filename))
    if not tasks:
        return 0
    with mp.get_context("fork").Pool(min(processes, len(tasks))) as pool:
        return sum(pool.imap_unordered(_render_document, tasks))


# ----------------------------------------------------------------------------------------------------------------
# Frames: mapping between a page and its root (affine + thin plate spline, as SfRD maps annotations)


class RootFrame:
    """
    Mapping between page pixels and root pixels from one align_pages() result (both at full rendered resolution).
    root -> page is the direction of SfRD: inverse affine, then the thin plate spline correction in page coordinates.
    page -> root inverts it by fixed point iteration (the affine part is exact, the spline correction is small).
    A result of None is the identity (a root page in its own frame).
    """

    def __init__(self, result=None):
        self.identity = result is None
        if self.identity:
            return
        from .transforms import invert_affine

        self.A = np.asarray(result["transformation_to_root"], dtype=np.float64)  # page px -> root px (affine only)
        self.A_inv = invert_affine(self.A)
        post = result.get("post_transformation")
        self.tps = post.get("tps") if isinstance(post, dict) else None
        self.tps_shape = post.get("page_shape") if isinstance(post, dict) else None  # (h, w) of the page

    @staticmethod
    def _affine(M, xy):
        return xy @ M[:, :2].T + M[:, 2]

    def _tps(self, xy, chunk=4096):
        """Thin plate spline correction in page pixel coordinates, float (sfrd.feats.apply_tps rounds to ints)"""
        if self.tps is None or len(xy) == 0:
            return xy
        import torch

        H, W = self.tps_shape
        scale = np.array([(W - 1) / 2, (H - 1) / 2])
        out = []
        for start in range(0, len(xy), chunk):
            normalized = torch.tensor(xy[start:start + chunk] / scale - 1, dtype=torch.float32)
            with torch.no_grad():
                out.append((self.tps.transform(normalized).numpy().astype(np.float64) + 1) * scale)
        return np.concatenate(out)

    def root_to_page(self, xy):
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if self.identity:
            return xy
        return self._tps(self._affine(self.A_inv, xy))

    def page_to_root(self, xy, iterations=8, tolerance=0.01):
        """Fixed point iteration on the points that have not converged (residual over tolerance pixels) only"""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if self.identity:
            return xy
        root = self._affine(self.A, xy)
        if self.tps is None:
            return root
        active = np.arange(len(xy))
        for _ in range(iterations):  # solve root_to_page(root) = xy, with A as the inverse Jacobian
            if not len(active):
                break
            residual = xy[active] - self.root_to_page(root[active])
            root[active] += residual @ self.A[:, :2].T
            active = active[np.abs(residual).max(axis=1) >= tolerance]
        return root

    def warp_image(self, image, root_shape, step=16):
        """The page image resampled into the root frame (root_shape = (h, w) of the root image)"""
        Hr, Wr = root_shape[:2]
        if self.identity:
            return image if image.shape[:2] == (Hr, Wr) else cv2.resize(image, (Wr, Hr))
        gw, gh = max(2, int(np.ceil(Wr / step)) + 1), max(2, int(np.ceil(Hr / step)) + 1)
        gx, gy = np.meshgrid(np.linspace(0, Wr - 1, gw), np.linspace(0, Hr - 1, gh))
        src = self.root_to_page(np.stack([gx.ravel(), gy.ravel()], axis=1))
        grid_x = src[:, 0].reshape(gh, gw).astype(np.float32)
        grid_y = src[:, 1].reshape(gh, gw).astype(np.float32)
        # bilinear interpolation of the coarse grid at every root pixel
        fx, fy = np.meshgrid(np.arange(Wr, dtype=np.float32) * (gw - 1) / max(Wr - 1, 1),
                             np.arange(Hr, dtype=np.float32) * (gh - 1) / max(Hr - 1, 1))
        map_x = cv2.remap(grid_x, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        map_y = cv2.remap(grid_y, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(255, 255, 255))

    def boxes_to_root(self, boxes, page_shape, root_shape):
        """Relative (x, y, w, h) boxes on the page -> relative axis-aligned boxes in the root frame (via 4 corners)"""
        if not len(boxes):
            return np.zeros((0, 4))
        Hp, Wp = page_shape[:2]
        Hr, Wr = root_shape[:2]
        b = np.asarray(boxes, dtype=np.float64)
        x1, y1, x2, y2 = b[:, 0] * Wp, b[:, 1] * Hp, (b[:, 0] + b[:, 2]) * Wp, (b[:, 1] + b[:, 3]) * Hp
        corners = np.stack([np.stack([x1, y1], 1), np.stack([x2, y1], 1), np.stack([x2, y2], 1),
                            np.stack([x1, y2], 1)], axis=1).reshape(-1, 2)
        root = self.page_to_root(corners).reshape(-1, 4, 2)
        rx1, ry1 = root[:, :, 0].min(1) / Wr, root[:, :, 1].min(1) / Hr
        rx2, ry2 = root[:, :, 0].max(1) / Wr, root[:, :, 1].max(1) / Hr
        return np.stack([rx1, ry1, rx2 - rx1, ry2 - ry1], axis=1)


# ----------------------------------------------------------------------------------------------------------------
# Alignment of one split


def _align(images, roots, excluded_pairs=None, feature_cache_dir=None, edge_cache=None):
    """
    align_pages() of images to roots. Returns ({image path: result}, [(path_a, path_b, inliers)] graph edges,
    {root path: (n, 2) relative landmark positions})
    feature_cache_dir, edge_cache: features cached on disk and RANSAC results cached between the calls of a split,
    so that pages that are in several calls (every root in every batch, the components again for pooling) are not
    processed again (see page_alignment.build_edges_and_features_parallel())
    """
    from .config import config
    from .page_alignment import align_pages

    if not images or not roots:
        return {}, [], {}
    k = config["prefiltering"]["k"]
    config["prefiltering"]["k"] = max(1, min(k, len(images) + len(roots) - 2))  # NearestNeighbors needs k + 1 <= n
    try:
        result = align_pages(list(images), list(roots), None, excluded_pairs=excluded_pairs, return_edges=True,
                             feature_cache_dir=feature_cache_dir, edge_cache=edge_cache, return_landmarks=True)
    finally:
        config["prefiltering"]["k"] = k
    return ({}, [], {}) if result is None else (result[0], result[2], result[3])


def _keep_most_landmarks(landmarks, node_of_path, found):
    """Keep in landmarks ({root key: array}) the larger of the known and the found set of every root"""
    for path, points in found.items():
        key = node_of_path[str(path)]
        if key not in landmarks or len(points) > len(landmarks[key]):
            landmarks[key] = points


def connected_components(nodes, links):
    """Connected components (lists of nodes, in the order of nodes) of an undirected graph given as (a, b) links"""
    parent = {node: node for node in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    components = {}
    for node in nodes:
        components.setdefault(find(node), []).append(node)
    return list(components.values())


def _batches(items, batch_size):
    n_batches = max(1, int(np.ceil(len(items) / batch_size)))
    return [items[i::n_batches] for i in range(n_batches)]  # interleaved, so pages of one template spread out


def align_split(records, train_files, test_files, cache_dir, work_dir, batch_size=400, feature_cache_dir=None):
    """
    Alignment of one split. The alignment graph always has both the training and the test pages (as images: the
    annotations of the test pages are never used), so that alignment paths can go through test pages.

    a. Training page copies and test pages are aligned together to the training pages (roots). A copy is never
       aligned directly to its own root, so it aligns to another training page, possibly through test pages.
       The owner root of a test page is its closest template.
    b. Connected components of the pairwise alignment graph of a, over training and test pages (a copy is the same
       node as its root), for diagnostics, and assignment clusters: connected components of the graph with one link
       from every aligned page (test page or training copy) to the root that its final alignment in a chose.
    c. Pooling: for every closest template R, the other training pages and the test pages of R's assignment cluster
       are aligned to R (the only root). Only the results of the training pages are kept: the test pages are there
       so that paths to R can go through them.
       Assignment clusters and not pairwise graph components: in align_pages() with a single root, the root owns
       every page reachable from it, so the tracks of every page in the call become its landmarks. One spurious
       pairwise edge (e.g. page 0 and page 1 of a document sharing only a header stamp) joins different templates
       into one component, and the other template's tracks would then become "ghost" landmarks in R's frame, so that
       its pages align to R and their labels are pooled into R's frame. The final assignments of a were decided by
       the competition between the roots, so a cluster only holds pages that a assigned to one of its roots.

    Returns a dict:
      "test": {test key: {"root": closest template key, "result": align_pages() result}}
      "train_links": {training key: {"root": key, "result": ...}} alignment of each training page to another one
      "components": [[keys of training and test pages], ...] connected components of the alignment graph
      "assignment_clusters": [[keys of training and test pages], ...] connected components of the final assignments
      "pooled": {closest template key: {training key: {"result": ...}}} the other training pages of its assignment
                cluster aligned to it
      "landmarks": {root key: (n, 2) array} stable visual features of the root (alignment landmarks, relative x, y in
                the root frame), for the landmark count feature of the unary potential. A root is in several
                align_pages() calls (batches of a, and c); it keeps the largest landmark set of them.
    Keys are (filename, page). Results have transformation_to_root, post_transformation, inlier_count, mean_residual.
    feature_cache_dir: directory of cached image features (None: features are computed in every call).
    """
    edge_cache = {}  # pairwise RANSAC results, shared by all the align_pages() calls of the split
    train_keys = [(f, p["page_id"]) for f in train_files for p in records[f]["ocr"]["pages"]]
    test_keys = [(f, p["page_id"]) for f in test_files for p in records[f]["ocr"]["pages"]]
    root_paths = [image_path(cache_dir, *key) for key in train_keys]
    node_of_path = {path: key for path, key in zip(root_paths, train_keys)}
    test_path_of = {key: image_path(cache_dir, *key) for key in test_keys}
    node_of_path.update({path: key for key, path in test_path_of.items()})

    # copies (symlinks with another path) of the training pages, to align them as pages
    copy_dir = Path(work_dir) / "train_copies"
    copy_dir.mkdir(parents=True, exist_ok=True)
    copy_of_key = {}
    for key, path in zip(train_keys, root_paths):
        copy = copy_dir / Path(path).name
        if not copy.exists():
            os.symlink(os.path.abspath(path), copy)
        copy_of_key[key] = str(copy)
        node_of_path[str(copy)] = key  # a copy is the same graph node as its root
    is_copy = {copy for copy in copy_of_key.values()}

    # a. training copies and test pages together, to all training pages
    train_links, test_alignment, graph_links, landmarks = {}, {}, [], {}
    own_root = {copy_of_key[key]: path for key, path in zip(train_keys, root_paths)}
    images = [copy_of_key[key] for key in train_keys] + [test_path_of[key] for key in test_keys]
    for batch in _batches(images, batch_size):
        excluded = [(image, own_root[image]) for image in batch if image in is_copy]
        aligned, edges, found = _align(batch, root_paths, excluded_pairs=excluded,
                                       feature_cache_dir=feature_cache_dir, edge_cache=edge_cache)
        _keep_most_landmarks(landmarks, node_of_path, found)
        graph_links.extend((node_of_path[str(a)], node_of_path[str(b)]) for a, b, _ in edges)
        for path, result in aligned.items():
            entry = {"root": node_of_path[str(result["root_path"])], "result": _strip_result(result)}
            if str(path) in is_copy:
                train_links[node_of_path[str(path)]] = entry
            else:
                test_alignment[node_of_path[str(path)]] = entry

    # b. connected components of the alignment graph, over training and test pages (diagnostics), and clusters of
    # the final assignments: one link from every aligned page (test page or training copy) to its chosen root
    components = connected_components(train_keys + test_keys, graph_links)
    assignment_links = [(key, entry["root"]) for links in (train_links, test_alignment)
                        for key, entry in links.items()]
    assignment_clusters = connected_components(train_keys + test_keys, assignment_links)
    cluster_of = {key: cluster for cluster in assignment_clusters for key in cluster}

    # c. pooling: the other pages of the assignment cluster of every closest template aligned to it (it is the only
    # root), test pages included as images for the paths, only the training page results are kept
    train_set = set(train_keys)
    pooled = {}
    for root in sorted({value["root"] for value in test_alignment.values()}):
        pooled[root] = {}
        members = [key for key in cluster_of[root] if key != root]
        if not any(key in train_set for key in members):
            continue
        images = [copy_of_key[key] if key in train_set else test_path_of[key] for key in members]
        for batch in _batches(images, batch_size):
            if not any(image in is_copy for image in batch):
                continue
            aligned, _, found = _align(batch, [image_path(cache_dir, *root)], feature_cache_dir=feature_cache_dir,
                                       edge_cache=edge_cache)
            _keep_most_landmarks(landmarks, node_of_path, found)
            for path, result in aligned.items():
                if str(path) in is_copy:
                    pooled[root][node_of_path[str(path)]] = {"result": _strip_result(result)}
    return {"test": test_alignment, "train_links": train_links, "components": components,
            "assignment_clusters": assignment_clusters, "pooled": pooled, "landmarks": landmarks}


def _strip_result(result):
    """Picklable copy of an align_pages() result without the page path"""
    return {k: v for k, v in result.items() if k in ("transformation_to_root", "post_transformation",
                                                     "inlier_count", "mean_residual")}


# ----------------------------------------------------------------------------------------------------------------
# Page annotations in a root frame


def _relabel(page, keep_labels):
    """Copy of a labeled page where labels outside keep_labels become background (line items keep their boxes)"""
    new = {}
    boxes = []
    for box in page["boxes"]:
        copy = dict(box)
        if copy["label"] not in keep_labels:
            copy["label"] = BACKGROUND_LABEL
        new[id(box)] = copy
        boxes.append(copy)
    return {**page, "boxes": boxes, "line_items": [[new[id(box)] for box in item] for item in page["line_items"]]}


def _start(box):
    return box["segments"][0][0] if box["segments"] else 0


def occurrence_alias(field, k):
    """Label of the k-th occurrence (from 0) of a standard field on a page: the field itself, then aliases"""
    return field if k == 0 else f"{field}@{k + 1}"


def with_standard_item(page, standard_fields, alias_field):
    """
    Copy of a labeled page with one more line item made of all its standard field units (labels in standard_fields,
    see annotations_vrdu.record_to_pages(standard_fields=...)). The units of the k-th occurrence of a field on the
    page (box["occurrence"], see Annotator.labeled_page(), ranked in the order of the annotation) are relabeled
    occurrence_alias(field, k), so that several occurrences of a field are separate fields of the line item.
    alias_field: {label: field} lookup table, updated with every label used.
    Canonical order: by the position of the field in standard_fields, then occurrence, then OCR text order.
    A page without standard field units is returned unchanged.
    """
    order = {name: k for k, name in enumerate(standard_fields)}
    boxes = [box for box in page["boxes"] if box["label"] in order]
    if not boxes:
        return page
    # rank of every occurrence of a field on the page, in the order of the annotation
    on_page = {}
    for box in boxes:
        on_page.setdefault(box["label"], set()).add(box["occurrence"])
    rank = {id(box): sorted(on_page[box["label"]]).index(box["occurrence"]) for box in boxes}
    relabeled = {id(box): {**box, "label": occurrence_alias(box["label"], rank[id(box)])} for box in boxes}
    for box in boxes:
        alias_field[relabeled[id(box)]["label"]] = box["label"]
    item = [relabeled[id(box)] for box in sorted(boxes, key=lambda b: (order[b["label"]], rank[id(b)], _start(b)))]
    new_boxes = [relabeled.get(id(box), box) for box in page["boxes"]]
    line_items = [[relabeled.get(id(box), box) for box in old] for old in page["line_items"]]
    return {**page, "boxes": new_boxes, "line_items": line_items + [item]}


def pooled_training(training, options):
    """
    The pooled training pages of a closest template: only the first max_pooled templates are pooled (training is
    ordered from most to least inliers, the closest template first) for the line items of every mode and the
    standarditem standard fields
    """
    max_pooled = options.get("max_pooled")
    return training[:max_pooled] if max_pooled else training


def mode_training_pages(pooled, modes, line_fields, standard_fields):
    """
    ({mode: training pages of its PreparedTraining}, {standard field label or alias: field}) of the pooled training
    pages of a closest template: the standard mode trains the line items without the standard field labels, the
    standarditem mode with the standard fields of every page as one line item (with_standard_item())
    """
    pages, alias_field = {}, {}
    if "standard" in modes:
        pages["standard"] = [_relabel(page, line_fields) for page in pooled]
    if "standarditem" in modes:
        pages["standarditem"] = [with_standard_item(page, standard_fields, alias_field) for page in pooled]
    return pages, alias_field


def content_weights(options):
    """k-NN weights of the unary potential (the content feature weight, --written_content_weight, and the ink crossing
    weight, --ink_weight)"""
    return {"written_content": options.get("written_content_weight", DEFAULT_KNN_WEIGHTS["written_content"]),
            "ink": options.get("ink_weight", DEFAULT_KNN_WEIGHTS["ink"])}


class RootModel:
    """
    Everything the predictions of the test pages of one closest template need from its pooled training set, built
    once: the root image shape, the template boxes of the standard fields, and the line item models
    (PreparedTraining) of every mode. The training images are only needed to fit the models and are not kept.
    """

    def __init__(self, training, modes, line_fields, standard_fields, options, blank_images=None):
        """
        blank_images: unlabeled page images in the root frame (the test pages aligned to the root), added to the blank
        form of the unary content feature (see Annotator.root_model())
        options["content_regressions"]: {mode: {"token" | "unit": ContentRegression}} logistic regressions of the
        unary content feature fitted on every closest template (--content_model global, see
        fit_global_content_regressions()), used instead of fitting them on this template's pooled pages. Missing or
        None: fitted on this template's pooled pages (--content_model template).
        """
        self.root_shape = training[0]["image"].shape
        self.template_boxes = template_boxes([{"standard_boxes": page["standard_boxes"]} for page in training])
        # The standard mode template boxes still come from the first page of the whole pool that has the field.
        pooled = pooled_training(training, options)
        # smallest number of fields of a real training line item, for dropping small fitted line items in the
        # standarditem mode (the standard field line items are not counted)
        self.line_min_fields = min_line_item_fields(pooled)
        prepared_kwargs = {"skip_penalty": options["skip_penalty"],
                           "per_field_skip": options["per_field_skip"],
                           "skip_prior_weight": options["skip_prior_weight"],
                           "weights": content_weights(options),
                           "content_level": options.get("content_level", DEFAULT_CONTENT_LEVEL),
                           "blank_images": blank_images}
        regressions = options.get("content_regressions") or {}
        pages, alias_field = mode_training_pages(pooled, modes, line_fields, standard_fields)
        self.prepared = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if "standard" in modes:
                # line items trained without the standard field labels
                self.prepared["standard"] = PreparedTraining(pages["standard"], glue=options["glue"],
                                                             content_regressions=regressions.get("standard"),
                                                             **prepared_kwargs)
            if "standarditem" in modes:
                self.alias_field = alias_field  # standard field label or alias -> field
                # the standard fields (and their aliases) are expected once per page: each one is charged for being
                # missing whether or not a standard field line item is found (fit_model(presence_penalty=...)),
                # instead of by the chain of the standard field line item, which costs nothing when it is not there
                presence = set(self.alias_field) if options.get("standard_presence", True) else None
                # at most one standard field line item per page (fit_model(single_item_labels=...))
                self.prepared["standarditem"] = PreparedTraining(
                    pages["standarditem"], glue=options["glue"], presence_labels=presence,
                    single_item_labels=set(self.alias_field),
                    presence_penalty=options.get("standard_presence_penalty"),
                    content_regressions=regressions.get("standarditem"), **prepared_kwargs)


class Annotator:
    """Builds the page annotations of one split in root frames, with caches"""

    def __init__(self, records, meta, cache_dir, pooled, unit="tokens", root_cache_size=2, landmarks=None,
                 test_alignment=None):
        """
        pooled: {closest template: {training page: {"result": alignment of the page to the template}}}
        landmarks: {root: (n, 2) relative landmark positions in the root frame} (align_split()["landmarks"]). Every
            annotation in the frame of a root with landmarks gets them as "landmarks" (unary landmark count feature).
        test_alignment: {test key: {"root", "result"}} (align_split()["test"]). The test pages of a root, warped into
            its frame, are added to the pooled training pages for the blank form of the unary content feature (more
            votes; with a single training page they are what tells print from writing). Only their images are used.
        root_cache_size: number of RootModels kept (least recently used ones are dropped). Test pages are given to
            the workers grouped by closest template, so a small cache is enough.
        """
        self.records = records
        self.cache_dir = cache_dir
        self.unit = unit
        self.line_fields = line_item_fields_from_meta(meta)
        self.standard_fields = standard_field_names(meta)
        self.pooled = pooled
        self.landmarks = landmarks or {}
        self.test_alignment = test_alignment or {}
        self.root_cache_size = max(1, root_cache_size)
        self._labeled = {}
        self._root_models = collections.OrderedDict()
        self._ocr_pages = {}

    def image(self, key):
        img = cv2.imread(image_path(self.cache_dir, *key), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(image_path(self.cache_dir, *key))
        return img

    def labeled_page(self, key):
        """Labeled OCR units of a training page (line item fields and standard fields), in its own frame"""
        filename, page = key
        if filename not in self._labeled:
            pages = record_to_pages(self.records[filename], self.line_fields, self.unit,
                                    keep_pages_without_line_items=True, standard_fields=self.standard_fields)
            # standard field units: "occurrence" = the index of the annotated occurrence of the field that they
            # overlap (in the record's list of occurrences of the field), for with_standard_item()
            spans = {}
            for names, values in self.records[filename]["annotations"]:
                if not isinstance(names, list) and names in self.standard_fields:
                    spans[names] = [segments for _, _, segments in values]
            for labeled in pages.values():
                for box in labeled["boxes"]:
                    if box["label"] in spans:
                        box["occurrence"] = next(
                            (k for k, segments in enumerate(spans[box["label"]])
                             if any(s < e2 and s2 < e for s, e in segments for s2, e2 in box["segments"])), -1)
            self._labeled[filename] = pages
        return self._labeled[filename][page]

    def standard_boxes(self, key):
        """[(field, (x, y, w, h) relative)] annotated standard field occurrences on a page, in its own frame"""
        filename, page = key
        out = []
        for names, values in self.records[filename]["annotations"]:
            if isinstance(names, list) or names not in self.standard_fields:
                continue
            for _, bbox, _ in values:
                if bbox[0] == page:
                    out.append((names, (bbox[1], bbox[2], bbox[3] - bbox[1], bbox[4] - bbox[2])))
        return out

    def training_set(self, root):
        """
        Training pages pooled in the frame of root: the root itself, then the other training pages of its connected
        component that were aligned to it (most inliers first).
        Each is a labeled page annotation with "image" and "standard_boxes" (field, relative box) in the root frame.
        """
        root_image = self.image(root)
        pages = []
        aligned = self.pooled.get(root, {})
        members = sorted((k for k in aligned if k != root), key=lambda k: -aligned[k]["result"]["inlier_count"])
        for key in [root] + members:
            page = self.labeled_page(key)
            standard = self.standard_boxes(key)
            if key == root:
                image = root_image
            else:
                frame = RootFrame(aligned[key]["result"])
                image = self.image(key)
                # units and standard field boxes through the frame mapping in one call
                line_boxes = page.get("line_boxes", [])
                xywh = frame.boxes_to_root([[b["x"], b["y"], b["w"], b["h"]] for b in page["boxes"]]
                                           + [b for _, b in standard]
                                           + [[b["x"], b["y"], b["w"], b["h"]] for b in line_boxes],
                                           image.shape, root_image.shape)
                n = len(page["boxes"])
                n_standard = len(standard)
                moved = {}
                boxes = []
                for box, (x, y, w, h) in zip(page["boxes"], xywh[:n]):
                    copy = {**box, "x": x, "y": y, "w": w, "h": h}
                    moved[id(box)] = copy
                    boxes.append(copy)
                page = {**page, "boxes": boxes,
                        "line_items": [[moved[id(b)] for b in item] for item in page["line_items"]],
                        "line_boxes": [{"x": x, "y": y, "w": w, "h": h}
                                       for x, y, w, h in xywh[n + n_standard:]]}
                standard = [(name, tuple(b)) for (name, _), b in zip(standard, xywh[n:n + n_standard])]
                image = frame.warp_image(image, root_image.shape)
            pages.append({**page, "image": image, "standard_boxes": standard, "key": key,
                          **self._landmarks_of(root)})
        return pages

    def _landmarks_of(self, root):
        """{"landmarks": array} of a root with landmarks, else {} (the unary landmark feature is then off)"""
        return {"landmarks": self.landmarks[root]} if root in self.landmarks else {}

    def root_model(self, root, modes, options):
        """RootModel of a closest template, from the least recently used cache"""
        if root in self._root_models:
            self._root_models.move_to_end(root)
            return self._root_models[root]
        while len(self._root_models) >= self.root_cache_size:
            self._root_models.popitem(last=False)
        training, blank_images = self._training_and_blank_images(root, options)
        model = RootModel(training, modes, set(self.line_fields), self.standard_fields, options,
                          blank_images=blank_images)
        self._root_models[root] = model
        return model

    def _training_and_blank_images(self, root, options):
        """training_set() of a root and the test page images that its blank form adds to the pooled training pages"""
        training = self.training_set(root)
        n_pooled = len(pooled_training(training, options))
        # the blank form votes over the pooled training pages and the test pages of the root
        blank_images = self.blank_test_images(root, training[0]["image"].shape, max(0, BLANK_MAX_PAGES - n_pooled))
        return training, blank_images

    def content_training_data(self, root, modes, options):
        """
        {mode: {"token" | "unit": (X, y) or None}} training rows of the logistic regressions of the unary content
        feature that RootModel(root) would fit on its pooled training pages (prepared_content_training_data(), in the
        root frame with the root's landmark scale and blank form), for fit_global_content_regressions()
        """
        training, blank_images = self._training_and_blank_images(root, options)
        pooled = pooled_training(training, options)
        pages, _ = mode_training_pages(pooled, modes, set(self.line_fields), self.standard_fields)
        weights = content_weights(options)
        # the relabeled pages of every mode have the same images, so they share the blank form
        blank = training_blank_form(pooled, weights, extra_images=blank_images)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return {mode: prepared_content_training_data(mode_pages, glue=options["glue"], weights=weights,
                                                         blank=blank,
                                                         content_level=options.get("content_level",
                                                                                   DEFAULT_CONTENT_LEVEL))
                    for mode, mode_pages in pages.items()}

    def blank_test_images(self, root, root_shape, max_pages=BLANK_MAX_PAGES - 1):
        """
        Images of the test pages whose closest template is root, warped into its frame (most inliers first, at most
        max_pages), for the blank form of the root. No annotations are used.
        """
        keys = sorted((key for key, value in self.test_alignment.items() if value["root"] == root),
                      key=lambda key: (-self.test_alignment[key]["result"]["inlier_count"], key))[:max_pages]
        return [RootFrame(self.test_alignment[key]["result"]).warp_image(self.image(key), root_shape) for key in keys]

    def ocr_page(self, filename, page):
        if filename not in self._ocr_pages:
            self._ocr_pages = {filename: {p["page_id"]: p for p in self.records[filename]["ocr"]["pages"]}}
        return self._ocr_pages[filename][page]

    def test_annotation(self, key, alignment, root_shape):
        """Unlabeled OCR units of a test page in the frame of its root. Each unit keeps "orig" (its own frame)."""
        filename, page = key
        image = self.image(key)
        frame = RootFrame(alignment["result"])
        ocr_page = self.ocr_page(filename, page)
        boxes = ocr_boxes(ocr_page, self.unit)
        # OCR text lines, each with the indices of its units (unit start inside the line span)
        ocr_lines = [line for line in ocr_page.get("lines", []) if line.get("segments") and line["text"].strip()]
        # bounding boxes of all OCR text lines, indexed by the units' "line" (content feature per line)
        line_boxes = ocr_line_boxes(ocr_page)
        # units, lines and line boxes through the frame mapping in one call
        n_units, n_lines = len(boxes), len(ocr_lines)
        xywh = frame.boxes_to_root([[b["x"], b["y"], b["w"], b["h"]] for b in boxes]
                                   + [[l["bbox"][1], l["bbox"][2], l["bbox"][3] - l["bbox"][1],
                                       l["bbox"][4] - l["bbox"][2]] for l in ocr_lines]
                                   + [[b["x"], b["y"], b["w"], b["h"]] for b in line_boxes], image.shape, root_shape)
        unit_xywh, line_xywh = xywh[:n_units], xywh[n_units:n_units + n_lines]
        line_boxes = [{"x": x, "y": y, "w": w, "h": h} for x, y, w, h in xywh[n_units + n_lines:]]
        units = []
        for box, (x, y, w, h) in zip(boxes, unit_xywh):
            units.append({"x": x, "y": y, "w": w, "h": h, "text": box["text"], "segments": box["segments"],
                          "glued": box["glued"], "line": box["line"], "page": page,
                          "orig": (box["x"], box["y"], box["w"], box["h"])})
        # line of each unit by binary search over the (disjoint) line spans
        members = [[] for _ in ocr_lines]
        if ocr_lines:
            starts = np.array([l["segments"][0][0] for l in ocr_lines])
            ends = np.array([l["segments"][-1][1] for l in ocr_lines])
            order = np.argsort(starts, kind="stable")
            sorted_starts = starts[order]
            for i, unit in enumerate(units):
                if not unit["segments"]:
                    continue
                start = unit["segments"][0][0]
                pos = np.searchsorted(sorted_starts, start, side="right") - 1
                if pos >= 0 and start < ends[order[pos]]:
                    members[order[pos]].append(i)
        lines = [{"x": x, "y": y, "w": w, "h": h, "units": m} for (x, y, w, h), m in zip(line_xywh, members) if m]
        return {"image": frame.warp_image(image, root_shape), "boxes": units, "lines": lines, "line_boxes": line_boxes,
                **self._landmarks_of(alignment["root"])}


# ----------------------------------------------------------------------------------------------------------------
# Predictions of one test page


def entity_of(tokens):
    """VRDU entity [text, [page, x1, y1, x2, y2], [[start, end], ...]] of OCR tokens, in OCR text order"""
    tokens = sorted(tokens, key=lambda t: t["segments"][0][0] if t["segments"] else 0)
    text = "".join(t["text"] for t in tokens).strip()
    x1 = min(t["orig"][0] for t in tokens)
    y1 = min(t["orig"][1] for t in tokens)
    x2 = max(t["orig"][0] + t["orig"][2] for t in tokens)
    y2 = max(t["orig"][1] + t["orig"][3] for t in tokens)
    segments = [list(s) for t in tokens for s in t["segments"]]
    return [text, [int(tokens[0]["page"]), float(x1), float(y1), float(x2), float(y2)], segments]


def template_boxes(training_pages):
    """
    {field: [(x, y, w, h), ...]} template boxes of the standard fields in the root frame: the annotated occurrences
    of each field on the first training page that has the field (the root page first). That page is the template of
    the field, even if its box turns out empty on a test page.
    """
    out = {}
    for page in training_pages:
        fields_here = {}
        for name, box in page["standard_boxes"]:
            fields_here.setdefault(name, []).append(box)
        for name, boxes in fields_here.items():
            out.setdefault(name, boxes)
    return out


def _xyxy(items):
    return np.array([[u["x"], u["y"], u["x"] + u["w"], u["y"] + u["h"]] for u in items], dtype=np.float64)


def line_overlap_scores(lines_xyxy, x1, y1, x2, y2, threshold):
    """
    cli_helpers.line_overlap_score() for axis-aligned boxes, vectorized over lines:
    0.5 * inter / line area + 0.5 * inter / box area, where each part below threshold counts as 0
    """
    ix = np.clip(np.minimum(lines_xyxy[:, 2], x2) - np.maximum(lines_xyxy[:, 0], x1), 0, None)
    iy = np.clip(np.minimum(lines_xyxy[:, 3], y2) - np.maximum(lines_xyxy[:, 1], y1), 0, None)
    inter = ix * iy
    line_area = (lines_xyxy[:, 2] - lines_xyxy[:, 0]) * (lines_xyxy[:, 3] - lines_xyxy[:, 1])
    line_rel = np.where(line_area > 0, inter / np.maximum(line_area, 1e-12), 0.0)
    ann_rel = inter / max((x2 - x1) * (y2 - y1), 1e-12)
    line_rel = np.where(line_rel < threshold, 0.0, line_rel)
    ann_rel = np.where(ann_rel < threshold, 0.0, ann_rel)
    return np.where(inter > 0, 0.5 * line_rel + 0.5 * ann_rel, 0.0)


def overlap_standard_fields(units, lines, training_pages, threshold=0.03, clip_min_token_fraction=0.5, boxes=None):
    """
    Silhouette association of the SfRD CLI: every OCR text line whose overlap score with the template box of a field
    (see line_overlap_scores(), as cli.py with --association_overlap_threshold) is at least threshold belongs to the
    field, clipped between the left and right sides of the box (as cli_helpers.clip_line_to_ann_complex(), unbounded
    vertically). Clipping is done on OCR units: a unit of the line is kept if at least clip_min_token_fraction of its
    width lies between the sides. With several occurrences, the first with text wins.
    lines: [{"x", "y", "w", "h", "units": [unit indices]}] in the frame of the template boxes
    boxes: template_boxes(training_pages) if already computed
    Returns {field: entity}
    """
    if not units or not lines:
        return {}
    lb = _xyxy(lines)
    ub = _xyxy(units)
    width = np.maximum(ub[:, 2] - ub[:, 0], 1e-12)
    out = {}
    for name, field_boxes in (template_boxes(training_pages) if boxes is None else boxes).items():
        for x, y, w, h in field_boxes:
            scores = line_overlap_scores(lb, x, y, x + w, y + h, threshold)
            chosen = []
            for k in np.nonzero(scores >= threshold)[0]:
                for i in lines[k]["units"]:
                    between = max(0.0, min(ub[i, 2], x + w) - max(ub[i, 0], x))
                    if between / width[i] >= clip_min_token_fraction:
                        chosen.append(i)
            if chosen:
                entity = entity_of([units[i] for i in sorted(set(chosen))])
                if entity[0]:
                    out[name] = entity
                    break
    return out


def drop_small_real_line_items(result, line_fields, min_fields):
    """
    drop_small_line_items() of the fitted line items with real line item fields only, with min_fields from the real
    training line items: the standard field line items are kept whatever their size. Returns a new result.
    """
    labels = result["labels"]
    real = [item for item in result["line_items"] if any(labels[p] in line_fields for p in item)]
    other = [item for item in result["line_items"] if not any(labels[p] in line_fields for p in item)]
    labels, kept = drop_small_line_items(labels, real, min_fields)
    return {**result, "labels": labels, "line_items": sorted(kept + other)}


def line_item_entities(result, line_fields, scores=False):
    """
    Fitted line items as lists of (field, entity), fields in OCR text order.
    scores: (field, entity, score) instead, score = the mean unary log probability of the field's label over the
    units of the field (result["U"] of label_page_prepared()), so that copies of a field can be compared
    """
    index = {label: a for a, label in enumerate(result["label_list"])} if scores else None
    items = []
    for item in result["line_items"]:
        by_field = {}
        for p in item:
            label = result["labels"][p]
            if label in line_fields:
                by_field.setdefault(label, []).append(p)
        fields = []
        for label, units in by_field.items():
            entity = entity_of([token for p in units for token in result["units"][p]["tokens"]])
            if not entity[0]:
                continue
            if scores:
                fields.append((label, entity, float(np.mean([result["U"][p, index[label]] for p in units]))))
            else:
                fields.append((label, entity))
        if fields:
            fields.sort(key=lambda f: f[1][2][0][0] if f[1][2] else 0)
            items.append(fields)
    items.sort(key=lambda fields: (min(f[1][1][2] for f in fields), min(f[1][1][1] for f in fields)))
    return items


# worker globals (fork)
_W = {}


def knn_page_record(result, root):
    """--save_knn record of one page and mode, from label_page_prepared(explain=True)"""
    knn, units = result["knn"], result["units"]
    out_units = []
    for unit, label in zip(units, result["labels"]):
        tokens = unit.get("tokens", [unit])
        x0 = min(t["orig"][0] for t in tokens)
        y0 = min(t["orig"][1] for t in tokens)
        x1 = max(t["orig"][0] + t["orig"][2] for t in tokens)
        y1 = max(t["orig"][1] + t["orig"][3] for t in tokens)
        out_units.append({"text": unit.get("text", ""), "label": label,
                          "box": [float(unit["x"]), float(unit["y"]), float(unit["w"]), float(unit["h"])],
                          "orig": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]})
    fit = result.get("fit") or {}
    ink_costs, ink_paths = knn.get("ink_costs"), knn.get("ink_paths")
    return {"root": root, "units": out_units, "features": np.asarray(knn["features"], np.float32),
            "ink_costs": None if ink_costs is None else np.asarray(ink_costs, np.float32),
            "ink_paths": None if ink_paths is None else np.asarray(ink_paths, np.float32),
            "neighbours": np.asarray(knn["neighbours"], np.int32),
            "distances": np.asarray(knn["distances"], np.float32), "votes": np.asarray(knn["votes"], np.float32),
            "log_U": np.asarray(knn["U"], np.float32),
            "line_items": [[int(p) for p in item] for item in result["line_items"]],
            "edges": [[int(p), int(q), a, b] for p, q, a, b in fit.get("edges", [])],
            "fit_status": fit.get("status"), "fit_value": fit.get("value")}


def knn_training_record(prepared):
    """--save_knn training table of a root's model of one mode (float32 features), with its pairwise potential"""
    table = prepared.unit_unary.training_table()
    pairwise = None
    if prepared.pairwise is not None:
        defaults = {name: p.default for name, p in inspect.signature(fit_model).parameters.items()
                    if p.default is not inspect.Parameter.empty}
        pairs = sorted(prepared.pairwise.pairs)
        pair_set = set(pairs)
        presence = prepared.presence_penalty or {}
        # the chains charge the presence fields nothing (as fit_model() does)
        penalties = chain_penalties(skip_penalty_per_field(prepared.skip_penalty, pair_set), presence)
        line_labels = sorted({label for pair in pairs for label in pair})
        pairwise = {"pairs": [list(pair) for pair in pairs],
                    "params": [prepared.pairwise.params[pair] for pair in pairs],
                    "skip_costs": [float(skipped_fields(pair_set, a, b, penalties)) for a, b in pairs],
                    "before": {label: float(fields_before(pair_set, label, penalties)) for label in line_labels},
                    "after": {label: float(fields_after(pair_set, label, penalties)) for label in line_labels},
                    "unary_weight": float(defaults["unary_weight"]),
                    "pairwise_weight": float(defaults["pairwise_weight"]),
                    "skip_penalty": penalties,
                    "presence_penalty": {label: float(value) for label, value in presence.items()},
                    "single_item_labels": sorted(prepared.single_item_labels or [])}
    return {**table, "feature_scales": np.asarray(table["feature_scales"], np.float64),
            "features": np.asarray(table["features"], np.float32), "pairwise": pairwise}


def _content_training_data_of_root(root):
    """Annotator.content_training_data() of a closest template, in a worker"""
    return root, _W["annotator"].content_training_data(root, _W["modes"], _W["options"])


def fit_global_content_regressions(roots, processes=1):
    """
    --content_model global: the logistic regressions of the unary content feature fitted on the training boxes of the
    pooled training sets of every closest template in roots together (each in its own root frame, with its own
    landmark scale and blank form), one per mode and level ("token" for gluing, "unit"), from the annotator, modes and
    options in _W. Returns {mode: {level: ContentRegression}} for RootModel (options["content_regressions"]); a level
    without data (content feature off) is left out, and its closest templates fit their own regression.
    """
    roots = sorted(roots)
    data = {}
    if processes > 1 and len(roots) > 1:
        with mp.get_context("fork").Pool(processes, initializer=_init_predict_worker) as pool:
            results = list(pool.imap_unordered(_content_training_data_of_root, roots))
    else:
        _init_predict_worker()
        results = [_content_training_data_of_root(root) for root in roots]
    for _, by_mode in sorted(results, key=lambda result: result[0]):  # deterministic stacking order
        for mode, by_level in by_mode.items():
            for level, rows in by_level.items():
                data.setdefault(mode, {}).setdefault(level, []).append(rows)
    regressions = {}
    for mode, by_level in data.items():
        for level, rows in by_level.items():
            regression = ContentRegression.from_training_data(rows)
            if regression is not None:
                regressions.setdefault(mode, {})[level] = regression
    return regressions


def _predict_page(key):
    """Predictions of every mode for one aligned test page"""
    ann, alignment, modes, options = _W["annotator"], _W["test_alignment"][key], _W["modes"], _W["options"]
    t0 = time.time()
    model = ann.root_model(alignment["root"], modes, options)
    test = ann.test_annotation(key, alignment, model.root_shape)
    inliers = int(alignment["result"]["inlier_count"])
    out = {"key": key, "root": alignment["root"], "inliers": inliers, "n_units": len(test["boxes"])}
    line_fields = set(ann.line_fields)
    fit_kwargs = {"time_limit": options["fit_time_limit"]}
    save_knn = options.get("save_knn", False)
    if save_knn:
        # the training table of a root goes out once per worker and mode (run_split() keeps one per root)
        sent = _W.setdefault("knn_sent", set())
        out["knn"], out["knn_training"] = {}, {}
        for mode, prepared in model.prepared.items():
            if not prepared.empty and (alignment["root"], mode) not in sent:
                sent.add((alignment["root"], mode))
                out["knn_training"][mode] = knn_training_record(prepared)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "standard" in model.prepared:
            # line items trained without the standard field labels, standard fields from the template annotations
            result = label_page_prepared(test, model.prepared["standard"], drop_small=options["drop_small"],
                                         fit_kwargs=fit_kwargs, explain=save_knn)
            if save_knn and "knn" in result:
                out["knn"]["standard"] = knn_page_record(result, alignment["root"])
            out["standard"] = {"standard": overlap_standard_fields(
                                   test["boxes"], test["lines"], None, boxes=model.template_boxes,
                                   threshold=options["association_overlap_threshold"],
                                   clip_min_token_fraction=options["clip_min_token_fraction"]),
                               "line_items": line_item_entities(result, line_fields)}
        if "standarditem" in model.prepared:
            # the standard fields of each training page as one line item; small line items are dropped among the
            # real line items only
            result = label_page_prepared(test, model.prepared["standarditem"], drop_small=False, fit_kwargs=fit_kwargs,
                                         explain=save_knn)
            if options["drop_small"]:
                result = drop_small_real_line_items(result, line_fields, model.line_min_fields)
            if save_knn and "knn" in result:
                out["knn"]["standarditem"] = knn_page_record(result, alignment["root"])
            # every fitted standard field line item gives its copy of the standard fields, one entity per occurrence,
            # with its unary score for choosing between the copies of a document (see document_predictions())
            out["standarditem"] = {"standard": [(model.alias_field[label], entity, score)
                                                for item in line_item_entities(result, set(model.alias_field),
                                                                               scores=True)
                                                for label, entity, score in item],
                                   "line_items": line_item_entities(result, line_fields)}
    out["seconds"] = time.time() - t0
    return out


def _predict_chunk(keys):
    """Predictions of test pages that share a closest template (one RootModel for all of them)"""
    return [_predict_page(key) for key in keys]


def prediction_chunks(test_alignment, processes):
    """
    The aligned test pages grouped by closest template, in chunks for the workers: a template's pages are split
    into at most `processes` chunks (so that a large template still uses every worker), largest chunks first.
    """
    by_root = {}
    for key in sorted(test_alignment):
        by_root.setdefault(test_alignment[key]["root"], []).append(key)
    chunks = []
    for keys in by_root.values():
        n_chunks = min(len(keys), max(1, processes))
        size = int(np.ceil(len(keys) / n_chunks))
        chunks.extend(keys[i:i + size] for i in range(0, len(keys), size))
    return sorted(chunks, key=len, reverse=True)


# ----------------------------------------------------------------------------------------------------------------
# Documents


def order_line_items_for_grouping(items):
    """
    Order line items so that the VRDU toolkit (benchmark_utils.group_repeated_entities_into_nested_entities) splits
    the flat list back into the same line items: a new line item starts only when a field name repeats, so every
    line item should start with a field of the previous line item. Greedy, keeping the reading order where possible.
    Returns (ordered items, number of line items that will be merged with the previous one by the toolkit)
    """
    remaining = list(items)
    ordered, merges = [], 0
    while remaining:
        if ordered:
            previous = {name for name, _ in ordered[-1]}
            pick = next((i for i, item in enumerate(remaining) if item[0][0] in previous), None)
            if pick is None:
                pick = 0
                merges += 1
        else:
            pick = 0
        ordered.append(remaining.pop(pick))
    return ordered, merges


def document_predictions(page_predictions, mode, standard_fields, standard_copy="unary"):
    """
    VRDU extraction list of one document from its page predictions (in page order).
    Standard fields: standard mode takes the field from the best aligned page (most inliers) where it is not empty.
    standarditem mode lists the copies of every page: with standard_copy="unary" ordered by decreasing unary score
    (mean unary log probability of the field over its units; ties keep page order), so that the copy the VRDU
    toolkit keeps (the first one of each field, benchmark_utils.remove_redundant_unrepeated_entities) is the most
    confident one rather than the one on the earliest page; with standard_copy="first" in page order.
    Line items: all pages, one after another.
    """
    if standard_copy not in ("unary", "first"):
        raise ValueError(f"standard_copy must be 'unary' or 'first', got {standard_copy!r}")
    best, copies, items = {}, [], []
    for pred in page_predictions:
        if mode not in pred:
            continue
        if mode == "standard":
            for name, entity in pred[mode]["standard"].items():
                if name not in best or pred["inliers"] > best[name][0]:
                    best[name] = (pred["inliers"], entity)
        else:
            copies.extend(pred[mode]["standard"])  # (name, entity, score)
        items.extend(pred[mode]["line_items"])
    if standard_copy == "unary":
        copies.sort(key=lambda copy: -copy[2])  # stable: equal scores keep page order
    extractions = [[name, best[name][1]] for name in standard_fields if name in best]
    extractions += [[name, entity] for name, entity, _ in copies]
    ordered, merges = order_line_items_for_grouping(items)
    for item in ordered:
        extractions.extend([name, entity] for name, entity in item)
    return extractions, merges


# ----------------------------------------------------------------------------------------------------------------
# Splits


def eval_files_of_split(split, eval_set):
    """The documents of a split that are predicted and evaluated: its "test" or "valid" list, as is."""
    return list(split[eval_set])


def run_split(split_file, dataset_dir, meta, records, args):
    split_name = Path(split_file).stem
    with open(split_file, encoding="utf-8") as f:
        split = json.load(f)
    # test_files: the evaluated documents, the test or the validation documents of the split (--eval_set)
    train_files, test_files = list(split["train"]), eval_files_of_split(split, args.eval_set)
    if not test_files:
        print(f"=== {split_name}: no {args.eval_set} documents, skipped", flush=True)
        return None
    print(f"=== {split_name}: {len(train_files)} training and {len(test_files)} {args.eval_set} documents", flush=True)
    t0 = time.time()

    cache_dir = Path(args.cache_dir or Path(args.output_dir) / "page_images")
    render_pages(dataset_dir, records, train_files + test_files, cache_dir, args.dpi, args.processes)

    work_dir = Path(args.output_dir) / "work"
    alignment_file = work_dir / (f"{split_name}-alignment.pkl" if args.eval_set == "test"
                                 else f"{split_name}-valid-alignment.pkl")
    if args.reuse_alignment and alignment_file.exists():
        with open(alignment_file, "rb") as f:
            alignment = pickle.load(f)
    else:
        feature_cache_dir = None if args.no_feature_cache else Path(args.feature_cache_dir or cache_dir / "features")
        alignment = align_split(records, train_files, test_files, cache_dir, work_dir, args.batch_size,
                                feature_cache_dir=feature_cache_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        with open(alignment_file, "wb") as f:
            pickle.dump(alignment, f)
    test_alignment = alignment["test"]
    t_align = time.time() - t0

    annotator = Annotator(records, meta, cache_dir, alignment["pooled"], args.unit,
                          root_cache_size=args.root_cache_size, landmarks=alignment.get("landmarks"),
                          test_alignment=test_alignment)
    _W.update(annotator=annotator, test_alignment=test_alignment, modes=args.standard_fields,
              options={"glue": not args.no_glue, "drop_small": not args.keep_small,
                       "fit_time_limit": args.fit_time_limit,
                       "association_overlap_threshold": args.association_overlap_threshold,
                       "clip_min_token_fraction": args.clip_min_token_fraction,
                       "max_pooled": args.max_pooled, "skip_penalty": args.skip_penalty,
                       "per_field_skip": not args.uniform_skip_penalty,
                       "skip_prior_weight": args.skip_prior_weight,
                       "written_content_weight": args.written_content_weight, "ink_weight": args.ink_weight, "save_knn": args.save_knn,
                       "content_level": args.content_level,
                       "standard_presence": not args.chain_standard_skip,
                       "standard_presence_penalty": args.standard_presence_penalty})
    # --content_model global: one logistic regression of the unary content feature per mode and level, fitted on the
    # pooled training sets of every closest template, before the workers that use it are forked
    content_summary = None
    if args.content_model == "global" and args.written_content_weight > 0:
        t_content = time.time()
        regressions = fit_global_content_regressions({value["root"] for value in test_alignment.values()},
                                                     args.processes)
        _W["options"]["content_regressions"] = regressions
        content_summary = {mode: {level: regression.summary() for level, regression in by_level.items()}
                           for mode, by_level in regressions.items()}
        print(f"  global content models fitted in {time.time() - t_content:.1f} s: "
              f"{json.dumps(content_summary)}", flush=True)
    # pages of one closest template go to a worker together, so that its RootModel is built once per worker
    chunks = prediction_chunks(test_alignment, args.processes)
    predictions = {}
    if args.processes > 1:
        with mp.get_context("fork").Pool(args.processes, initializer=_init_predict_worker) as pool:
            done = 0
            for chunk_predictions in pool.imap_unordered(_predict_chunk, chunks):
                for pred in chunk_predictions:
                    predictions[pred["key"]] = pred
                done, before = done + len(chunk_predictions), done
                if done // 50 > before // 50:
                    print(f"  predicted {done}/{len(test_alignment)} pages", flush=True)
    else:
        _init_predict_worker()
        for chunk in chunks:
            for pred in _predict_chunk(chunk):
                predictions[pred["key"]] = pred

    # documents
    train_set = set(train_files)
    n_test_pages = sum(len(records[f]["ocr"]["pages"]) for f in test_files)
    diagnostics = {"split": split_name, "eval_set": args.eval_set, "train_documents": len(train_files),
                   "test_documents": len(test_files),
                   "train_pages": sum(len(records[f]["ocr"]["pages"]) for f in train_files),
                   "train_pages_aligned_to_other_training_pages": len(alignment["train_links"]),
                   "components_with_training_pages": sum(any(k[0] in train_set for k in c)
                                                         for c in alignment["components"]),
                   "component_sizes_train_test": sorted(([sum(k[0] in train_set for k in c),
                                                          sum(k[0] not in train_set for k in c)]
                                                         for c in alignment["components"]), reverse=True),
                   "assignment_cluster_sizes_train_test": sorted(([sum(k[0] in train_set for k in c),
                                                                   sum(k[0] not in train_set for k in c)]
                                                                  for c in alignment.get("assignment_clusters", [])
                                                                  if len(c) > 1), reverse=True),
                   "closest_templates_used": len(alignment["pooled"]),
                   "pooled_pages_per_closest_template": round(float(np.mean(
                       [1 + len(v) for v in alignment["pooled"].values()])), 2) if alignment["pooled"] else None,
                   "test_pages": n_test_pages, "test_pages_aligned": len(test_alignment),
                   "test_documents_with_no_aligned_page": sum(
                       not any((f, p["page_id"]) in test_alignment for p in records[f]["ocr"]["pages"])
                       for f in test_files),
                   "seconds_alignment": round(t_align, 1),
                   "content_model": args.content_model, "global_content_models": content_summary,
                   "seconds_prediction_per_page": round(float(np.mean([p["seconds"] for p in predictions.values()])), 2)
                   if predictions else None}
    standard_fields = standard_field_names(meta)
    for mode in args.standard_fields:
        results, merges = {}, 0
        for filename in test_files:
            pages = [predictions[(filename, p["page_id"])] for p in records[filename]["ocr"]["pages"]
                     if (filename, p["page_id"]) in predictions]
            results[filename], m = document_predictions(pages, mode, standard_fields, args.standard_copy)
            merges += m
        out_dir = Path(args.output_dir) / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {"meta": {"method": f"sfrd-{mode}", "split": split_name, "unit": args.unit,
                            "standard_fields": mode, "eval_set": args.eval_set,
                            "max_pooled": args.max_pooled, "skip_penalty": args.skip_penalty,
                            "per_field_skip": not args.uniform_skip_penalty,
                            "skip_prior_weight": args.skip_prior_weight, "standard_copy": args.standard_copy,
                            "standard_presence": not args.chain_standard_skip,
                            "standard_presence_penalty": args.standard_presence_penalty,
                            "written_content_weight": args.written_content_weight, "ink_weight": args.ink_weight,
                            "content_model": args.content_model, "content_level": args.content_level},
                   "results": results}
        with open(out_dir / f"{split_name}-{args.eval_set}_predictions.json", "w", encoding="utf-8") as f:
            json.dump(payload, f)
        if args.save_knn:
            knn = {"meta": {"split": split_name, "eval_set": args.eval_set, "mode": mode, "unit": args.unit,
                            "glue": not args.no_glue, "format": 1},
                   "training": {}, "pages": {}}
            for key, pred in predictions.items():
                if mode in pred.get("knn", {}):
                    knn["pages"][key] = pred["knn"][mode]
                training = pred.get("knn_training", {}).get(mode)
                if training is not None:
                    knn["training"].setdefault(pred["root"], training)
            with gzip.open(out_dir / f"{split_name}-{args.eval_set}_knn.pkl.gz", "wb", compresslevel=3) as f:
                pickle.dump(knn, f, protocol=pickle.HIGHEST_PROTOCOL)
        diagnostics[f"{mode}_line_items_merged_by_toolkit_grouping"] = merges
    diagnostics["seconds_total"] = round(time.time() - t0, 1)
    diag_dir = Path(args.output_dir) / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    diag_name = split_name if args.eval_set == "test" else f"{split_name}-{args.eval_set}"
    with open(diag_dir / f"{diag_name}.json", "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=1)
    print(json.dumps(diagnostics), flush=True)
    return diagnostics


def _init_predict_worker():
    cv2.setNumThreads(1)
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def main():
    # disable threading because we are using multiprocessing
    cv2.setNumThreads(1)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    parser = argparse.ArgumentParser(description="VRDU few-shot split predictions with SfRD alignment")
    parser.add_argument("--dataset_dir", required=True, help="VRDU dataset, e.g. vrdu/ad-buy-form "
                        "(with main/ and few_shot-splits/)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--splits", nargs="*", default=["*"],
                        help="split names or glob patterns (without .json), e.g. 'DeepForm-kno_template-*'")
    parser.add_argument("--standard_fields", nargs="+", choices=MODES, default=list(MODES),
                        help="standard: OCR lines associated with the template box of the closest template by "
                             "overlap score and clipped to its sides (as the SfRD CLI); standarditem: the standard fields of "
                             "each training page form one line item, and the line item model labels and links them "
                             "on the test page. One output directory per mode")
    parser.add_argument("--association_overlap_threshold", type=float, default=0.03,
                        help="standard mode: min overlap score of an OCR line and a template box "
                             "(as in the SfRD CLI)")
    parser.add_argument("--clip_min_token_fraction", type=float, default=0.5,
                        help="standard mode: min fraction of a unit's width between the box sides to keep it")
    parser.add_argument("--config", default="", help="SfRD alignment config TOML (overrides the defaults)")
    parser.add_argument("--cache_dir", default=None, help="rendered page images (default <output_dir>/page_images)")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--processes", type=int, default=2, help="workers for rendering and per-page prediction")
    parser.add_argument("--batch_size", type=int, default=1500, help="pages to align per align_pages() call")
    parser.add_argument("--reuse_alignment", action="store_true", help="reuse <output_dir>/work/*-alignment.pkl")
    parser.add_argument("--feature_cache_dir", default=None,
                        help="cached SIFT features of the page images, shared by all splits and runs "
                             "(default <cache_dir>/features; about 1.5 MB per page)")
    parser.add_argument("--no_feature_cache", action="store_true",
                        help="compute the features in every align_pages() call instead of caching them on disk")
    parser.add_argument("--max_pooled", type=int, default=None,
                        help="pool only the N templates with the most inliers (the closest template counts as one, "
                             "1 = only the closest template) for the line items of every mode and "
                             "the standarditem standard fields; default all of the component")
    parser.add_argument("--root_cache_size", type=int, default=2,
                        help="closest templates whose prepared training set (models, regions) a worker keeps")
    parser.add_argument("--unit", default="tokens", help="OCR unit: tokens | lines | paragraphs | blocks")
    parser.add_argument("--no_glue", action="store_true", help="do not glue OCR sub-tokens into words")
    parser.add_argument("--keep_small", action="store_true",
                        help="keep fitted line items with fewer fields than any training line item")
    parser.add_argument("--eval_set", choices=("test", "valid"), default="test",
                        help="valid: predict all validation documents of each split instead of its test documents "
                             "and write <split>-valid_predictions.json (evaluate with vrdu.evaluate --eval_set valid)")
    parser.add_argument("--fit_time_limit", type=float, default=None, help="time limit (s) of fit_model() per page")
    parser.add_argument("--skip_penalty", type=float, default=5.0,
                        help="fit_model() penalty of a line item field missing from a line item (standard field line "
                             "items included), scaled per field unless --uniform_skip_penalty")
    parser.add_argument("--uniform_skip_penalty", action="store_true",
                        help="the same --skip_penalty for every field, instead of scaling it per field by the "
                             "probability that a line item has the field, by the rule of succession over the training "
                             "line items (lineitems.potentials.field_skip_penalties)")
    parser.add_argument("--standard_copy", choices=("unary", "first"), default="unary",
                        help="standarditem mode: which copy of a standard field the toolkit gets first when several "
                             "pages (or line items) have one: the one with the highest mean unary log probability "
                             "(unary) or the one on the earliest page (first, the previous behaviour)")
    parser.add_argument("--skip_prior_weight", type=float, default=1.0,
                        help="pseudo-count on each side of the rule of succession of the per field skip penalty: "
                             "this many pseudo-line items with and without the field (1 = Laplace's rule, "
                             "0 = raw training fractions)")
    parser.add_argument("--ink_weight", type=float, default=DEFAULT_KNN_WEIGHTS["ink"],
                        help="weight of the ink crossing cost of the manhattan path between unit centroids over the "
                             "blank form (the length of the path on template ink such as ruled lines, relative to "
                             "the longer page side), added to the manhattan distance of the k-NN features (0 = off)")
    parser.add_argument("--content_level", choices=CONTENT_LEVELS, default=DEFAULT_CONTENT_LEVEL,
                        help="level of analysis of the unary content feature: line (default) measures the landmark "
                             "density and new ink of every OCR text line and gives its probability to each unit on "
                             "the line; unit measures them on each unit's own box (unstable for small tokens)")
    parser.add_argument("--written_content_weight", "--landmark_weight", dest="written_content_weight", type=float,
                        default=DEFAULT_KNN_WEIGHTS["written_content"],
                        help="k-NN weight of the unary content feature: P(not background) of a logistic regression "
                             "per closest template on the landmark density (stable visual features of the root per "
                             "unit area) and the new ink fraction (with the 25th percentile of the training box areas as a prior area "
                             "added to every box) against the blank form of the pooled training pages "
                             "(and their interaction; the density alone with a single pooled page), 0..1 (0 = off). "
                             "See --content_model for which training boxes the regression is fitted on")
    parser.add_argument("--content_model", choices=CONTENT_MODEL_SCOPES, default="global",
                        help="unary content feature: fit its logistic regression once on the pooled training boxes of "
                             "every closest template together (global, the default; the inputs are still computed "
                             "per closest template, in its root frame with its landmark scale and blank form) and use "
                             "it for every closest template, or fit one per closest template on its own pooled "
                             "training pages (template, the previous behaviour)")
    parser.add_argument("--chain_standard_skip", action="store_true",
                        help="standarditem mode: charge missing standard fields through the chain of the standard "
                             "field line item, as for real line items (the previous behaviour: no cost when no "
                             "standard field line item is found), instead of charging each missing standard field "
                             "its presence penalty on every page (the per field skip penalty scaled by the fraction "
                             "of pooled training pages that have the field)")
    parser.add_argument("--standard_presence_penalty", type=float, default=None,
                        help="standarditem mode: base penalty of a missing standard field (scaled per field like "
                             "--skip_penalty unless --uniform_skip_penalty), default --skip_penalty. A field is "
                             "filled with units whose summed unary loss against background is below its penalty, so a "
                             "large one fills fields that the page does not have (e.g. N/A answers)")
    parser.add_argument("--save_knn", action="store_true",
                        help="also write <mode>/<split>-<eval set>_knn.pkl.gz: the unary k-NN feature vectors (with "
                             "feature names), neighbours, distances, votes and label probabilities of the units of "
                             "every predicted page, and the training features of every closest template")
    
    args = parser.parse_args()

    if args.config:
        from .config import config

        config.load_config(args.config)

    meta, records = load_dataset(args.dataset_dir)
    split_dir = Path(args.dataset_dir) / "few_shot-splits"
    names = sorted(p.stem for p in split_dir.glob("*.json"))
    selected = [n for n in names if any(fnmatch.fnmatch(n, pattern) for pattern in args.splits)]
    if not selected:
        raise SystemExit(f"no split matches {args.splits} in {split_dir}")
    print(f"{len(selected)} splits: {selected}")
    for name in selected:
        run_split(split_dir / f"{name}.json", args.dataset_dir, meta, records, args)


if __name__ == "__main__":
    main()
