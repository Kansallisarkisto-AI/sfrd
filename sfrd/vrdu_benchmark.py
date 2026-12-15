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
#   4. Standard (unrepeated) fields, three modes:
#      "standard":  the template is applied mechanically, with the association of the SfRD CLI (cli.py,
#                   --association_overlap_threshold). The template box of a field is its annotated box on the first
#                   page of the training set that has the field (R itself first, then the pooled pages). An OCR text
#                   line belongs to the field if its overlap score with the box (cli_helpers.line_overlap_score:
#                   0.5 * inter / line area + 0.5 * inter / box area, each part zeroed below the threshold) is at
#                   least the threshold, and it is then clipped between the left and right sides of the box
#                   (cli_helpers.clip_line_to_ann_complex, unbounded vertically), here at OCR unit level: the units of
#                   the line with at least clip_min_token_fraction of their width between the sides.
#      "hull":      as "standard", but the region of a field is made from its pooled annotations: the template box
#                   together with the annotated boxes of the field on all the pooled training pages (in the frame of
#                   R), so that it covers the content area seen on every page of the template, not only on one.
#                   --hull_shape union (default): the union of the boxes; convex: their convex hull.
#                   A field with several occurrences per page (e.g. property) gets one hull per occurrence of the
#                   template page, each pooled box going to the hull of its nearest template occurrence (box centers).
#                   OCR lines are associated with the region by the same overlap score (intersection with the region
#                   polygon), and clipped to the horizontal extent of the region at the height of the line (the
#                   x intervals of the region inside the line's horizontal band, several for a union with separate
#                   parts), at OCR unit level as in "standard".
#      "lineitem1": the standard fields are treated as line items of length 1. Their OCR units are labeled with the
#                   field on the pooled training pages, and fit_model() gives a unit the field on its unary potential
#                   alone (a field of length 1 has no pairwise potential). VRDU annotates only the written content of
#                   a field on each page, not the maximum writable area of the template, so the box of one template
#                   page does not cover longer content on other pages; labeling units does not have that limit.
#                   A field's value is the run of consecutive units with that label with the highest sum of unary
#                   probabilities, on any page of the document.
#   5. The predictions are written in the format of the VRDU evaluation toolkit
#      (vrdu.evaluate --extraction_path): <output_dir>/<mode>/<split name>-test_predictions.json with
#      {"meta": {...}, "results": {filename: [[entity_name, [text, [page, x1, y1, x2, y2], [[start, end], ...]]], ...]}}
#      Line item fields are listed one line item after another, each in OCR text order, which is the order of the
#      nested entity names in the VRDU annotations. The toolkit regroups the flat list into line items, starting a
#      new line item when a field name repeats, so line items are ordered such that every line item starts with a
#      field of the previous one where possible (see order_line_items_for_grouping()).
#
# Usage:
#   python -m sfrd.vrdu_benchmark --dataset_dir /path/to/vrdu/ad-buy-form --output_dir out \
#       [--splits 'DeepForm-kno_template-*'] [--standard_fields standard lineitem1] [--processes 2]
# then (the toolkit reads main/dataset.jsonl, uncompressed: gunzip -k main/dataset.jsonl.gz):
#   python -m vrdu.evaluate --base_dirpath /path/to/vrdu/ad-buy-form --extraction_path out/standard \
#       --eval_output_path out/standard-results.tsv
#
# Validation set (--eval_set valid): instead of the test documents of a split, n documents sampled at random from its
# validation documents are predicted, n = the number of test documents (at most all validation documents; seeded by
# --valid_seed and the split name). The toolkit scores only the documents in the "test" list of the split file, so
# <output_dir>/eval_base/ is written with main/ (a link to the dataset's main/) and few_shot-splits/ with split
# files of the same names whose "test" list is the sampled validation documents. Evaluate with
#   python -m vrdu.evaluate --base_dirpath out/eval_base --extraction_path out/standard ...

import argparse
import collections
import fnmatch
import gzip
import json
import multiprocessing as mp
import os
import pickle
import random
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

from .annotations_vrdu import line_item_fields_from_meta, ocr_boxes, record_to_pages
from .lineitems.inference import PreparedTraining, label_page_prepared
from .lineitems.potentials import BACKGROUND_LABEL

MODES = ("standard", "hull", "lineitem1")
TEMPLATE_MODES = ("standard", "hull")  # modes that associate OCR lines with regions from the template annotations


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
    align_pages() of images to roots. Returns ({image path: result}, [(path_a, path_b, inliers)] graph edges)
    feature_cache_dir, edge_cache: features cached on disk and RANSAC results cached between the calls of a split,
    so that pages that are in several calls (every root in every batch, the components again for pooling) are not
    processed again (see page_alignment.build_edges_and_features_parallel())
    """
    from .config import config
    from .page_alignment import align_pages

    if not images or not roots:
        return {}, []
    k = config["prefiltering"]["k"]
    config["prefiltering"]["k"] = max(1, min(k, len(images) + len(roots) - 2))  # NearestNeighbors needs k + 1 <= n
    try:
        result = align_pages(list(images), list(roots), None, excluded_pairs=excluded_pairs, return_edges=True,
                             feature_cache_dir=feature_cache_dir, edge_cache=edge_cache)
    finally:
        config["prefiltering"]["k"] = k
    return ({}, []) if result is None else (result[0], result[2])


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
       node as its root).
    c. Pooling: for every closest template R, the other training pages and the test pages of R's component are
       aligned to R (the only root). Only the results of the training pages are kept: the test pages are there so
       that paths to R can go through them.

    Returns a dict:
      "test": {test key: {"root": closest template key, "result": align_pages() result}}
      "train_links": {training key: {"root": key, "result": ...}} alignment of each training page to another one
      "components": [[keys of training and test pages], ...] connected components of the alignment graph
      "pooled": {closest template key: {training key: {"result": ...}}} the other training pages of its component
                aligned to it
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
    train_links, test_alignment, graph_links = {}, {}, []
    own_root = {copy_of_key[key]: path for key, path in zip(train_keys, root_paths)}
    images = [copy_of_key[key] for key in train_keys] + [test_path_of[key] for key in test_keys]
    for batch in _batches(images, batch_size):
        excluded = [(image, own_root[image]) for image in batch if image in is_copy]
        aligned, edges = _align(batch, root_paths, excluded_pairs=excluded, feature_cache_dir=feature_cache_dir,
                                edge_cache=edge_cache)
        graph_links.extend((node_of_path[str(a)], node_of_path[str(b)]) for a, b, _ in edges)
        for path, result in aligned.items():
            entry = {"root": node_of_path[str(result["root_path"])], "result": _strip_result(result)}
            if str(path) in is_copy:
                train_links[node_of_path[str(path)]] = entry
            else:
                test_alignment[node_of_path[str(path)]] = entry

    # b. connected components of the alignment graph, over training and test pages
    components = connected_components(train_keys + test_keys, graph_links)
    component_of = {key: component for component in components for key in component}

    # c. pooling: the other pages of the component of every closest template aligned to it (it is the only root),
    # test pages included as images for the paths, only the training page results are kept
    train_set = set(train_keys)
    pooled = {}
    for root in sorted({value["root"] for value in test_alignment.values()}):
        pooled[root] = {}
        members = [key for key in component_of[root] if key != root]
        if not any(key in train_set for key in members):
            continue
        images = [copy_of_key[key] if key in train_set else test_path_of[key] for key in members]
        for batch in _batches(images, batch_size):
            if not any(image in is_copy for image in batch):
                continue
            aligned, _ = _align(batch, [image_path(cache_dir, *root)], feature_cache_dir=feature_cache_dir,
                                edge_cache=edge_cache)
            for path, result in aligned.items():
                if str(path) in is_copy:
                    pooled[root][node_of_path[str(path)]] = {"result": _strip_result(result)}
    return {"test": test_alignment, "train_links": train_links, "components": components, "pooled": pooled}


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


class RootModel:
    """
    Everything the predictions of the test pages of one closest template need from its pooled training set, built
    once: the root image shape, the template boxes and hull regions of the standard fields, and the line item models
    (PreparedTraining) of every mode. The training images are only needed to fit the models and are not kept.
    """

    def __init__(self, training, modes, line_fields, options):
        self.root_shape = training[0]["image"].shape
        self.standard_pages = [{"standard_boxes": page["standard_boxes"]} for page in training]
        self.template_boxes = template_boxes(self.standard_pages)
        # Only the first max_pooled templates are pooled (training is ordered from most to least inliers, the closest
        # template first) for the line items of every mode, the hull regions and the lineitem1 standard fields.
        # The standard mode template boxes still come from the first page of the whole pool that has the field.
        max_pooled = options.get("max_pooled")
        pooled = training[:max_pooled] if max_pooled else training
        self.hull_pages = self.standard_pages[:len(pooled)]
        self._hull_regions = {}
        unary_kwargs = {"appearance": options["appearance"]}
        self.prepared = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if any(mode in modes for mode in TEMPLATE_MODES):
                # line items trained without the standard field labels (shared by the template modes)
                self.prepared["template"] = PreparedTraining([_relabel(page, line_fields) for page in pooled],
                                                             glue=options["glue"], **unary_kwargs)
            if "lineitem1" in modes:
                self.prepared["lineitem1"] = PreparedTraining(pooled, glue=options["glue"], **unary_kwargs)

    def hull_regions(self, shape):
        if shape not in self._hull_regions:
            self._hull_regions[shape] = hull_regions(self.hull_pages, shape)
        return self._hull_regions[shape]


class Annotator:
    """Builds the page annotations of one split in root frames, with caches"""

    def __init__(self, records, meta, cache_dir, pooled, unit="tokens", root_cache_size=2):
        """
        pooled: {closest template: {training page: {"result": alignment of the page to the template}}}
        root_cache_size: number of RootModels kept (least recently used ones are dropped). Test pages are given to
            the workers grouped by closest template, so a small cache is enough.
        """
        self.records = records
        self.cache_dir = cache_dir
        self.unit = unit
        self.line_fields = line_item_fields_from_meta(meta)
        self.standard_fields = standard_field_names(meta)
        self.pooled = pooled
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
            self._labeled[filename] = record_to_pages(self.records[filename], self.line_fields, self.unit,
                                                      keep_pages_without_line_items=True,
                                                      standard_fields=self.standard_fields)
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
                xywh = frame.boxes_to_root([[b["x"], b["y"], b["w"], b["h"]] for b in page["boxes"]]
                                           + [b for _, b in standard], image.shape, root_image.shape)
                n = len(page["boxes"])
                moved = {}
                boxes = []
                for box, (x, y, w, h) in zip(page["boxes"], xywh[:n]):
                    copy = {**box, "x": x, "y": y, "w": w, "h": h}
                    moved[id(box)] = copy
                    boxes.append(copy)
                page = {**page, "boxes": boxes,
                        "line_items": [[moved[id(b)] for b in item] for item in page["line_items"]]}
                standard = [(name, tuple(b)) for (name, _), b in zip(standard, xywh[n:])]
                image = frame.warp_image(image, root_image.shape)
            pages.append({**page, "image": image, "standard_boxes": standard, "key": key})
        return pages

    def root_model(self, root, modes, options):
        """RootModel of a closest template, from the least recently used cache"""
        if root in self._root_models:
            self._root_models.move_to_end(root)
            return self._root_models[root]
        while len(self._root_models) >= self.root_cache_size:
            self._root_models.popitem(last=False)
        model = RootModel(self.training_set(root), modes, set(self.line_fields), options)
        self._root_models[root] = model
        return model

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
        # units and lines through the frame mapping in one call
        xywh = frame.boxes_to_root([[b["x"], b["y"], b["w"], b["h"]] for b in boxes]
                                   + [[l["bbox"][1], l["bbox"][2], l["bbox"][3] - l["bbox"][1],
                                       l["bbox"][4] - l["bbox"][2]] for l in ocr_lines], image.shape, root_shape)
        unit_xywh, line_xywh = xywh[:len(boxes)], xywh[len(boxes):]
        units = []
        for box, (x, y, w, h) in zip(boxes, unit_xywh):
            units.append({"x": x, "y": y, "w": w, "h": h, "text": box["text"], "segments": box["segments"],
                          "glued": box["glued"], "page": page, "orig": (box["x"], box["y"], box["w"], box["h"])})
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
        return {"image": frame.warp_image(image, root_shape), "boxes": units, "lines": lines}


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


def _cli_overlap_score(inter, line_area, ann_area, threshold):
    """cli_helpers.line_overlap_score() from areas: 0.5 * inter / line + 0.5 * inter / annotation, parts < threshold -> 0"""
    if inter <= 0 or line_area <= 0 or ann_area <= 0:
        return 0.0
    line_rel, ann_rel = inter / line_area, inter / ann_area
    line_rel = 0.0 if line_rel < threshold else line_rel
    ann_rel = 0.0 if ann_rel < threshold else ann_rel
    return 0.5 * line_rel + 0.5 * ann_rel


HULL_SHAPES = ("union", "convex")


def hull_regions(training_pages, shape="union"):
    """
    {field: [region (shapely geometry), ...]} for the standard fields in the root frame, one region per occurrence
    of the field on its template page (see template_boxes()). Every annotated box of the field on every pooled
    training page (the template page included) goes to the region of the nearest template occurrence (box centers).
    shape: "union" of the boxes of a region, or their "convex" hull.
    """
    from shapely.geometry import MultiPoint, box as shapely_box
    from shapely.ops import unary_union

    if shape not in HULL_SHAPES:
        raise ValueError(f"shape must be one of {HULL_SHAPES}, not {shape!r}")
    templates = template_boxes(training_pages)
    centers = {name: np.array([[x + w / 2, y + h / 2] for x, y, w, h in boxes]) for name, boxes in templates.items()}
    groups = {name: [[] for _ in boxes] for name, boxes in templates.items()}
    for page in training_pages:
        for name, (x, y, w, h) in page["standard_boxes"]:
            if name not in templates:
                continue
            k = int(np.argmin(np.linalg.norm(centers[name] - [x + w / 2, y + h / 2], axis=1)))
            groups[name][k].append((x, y, x + w, y + h))
    regions = {}
    for name, group_boxes in groups.items():
        regions[name] = []
        for boxes in group_boxes:
            if shape == "union":
                regions[name].append(unary_union([shapely_box(*b) for b in boxes]))
            else:
                corners = [(x, y) for x1, y1, x2, y2 in boxes for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
                regions[name].append(MultiPoint(corners).convex_hull)
    return regions


def _x_intervals(geometry):
    """Merged x intervals [(x1, x2), ...] of the parts of a shapely geometry"""
    parts = sorted(g.bounds[::2] for g in getattr(geometry, "geoms", [geometry]) if not g.is_empty)
    merged = []
    for x1, x2 in parts:
        if merged and x1 <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], x2))
        else:
            merged.append((x1, x2))
    return merged


def hull_standard_fields(units, lines, training_pages, threshold=0.03, clip_min_token_fraction=0.5, shape="union",
                         regions=None):
    """
    As overlap_standard_fields(), with a region made from the pooled annotations of each field (see hull_regions():
    the union of the boxes or their convex hull) as the annotation region: an OCR text line belongs to the field if
    its overlap score with the region is at least threshold, and it is clipped to the x intervals of the region
    inside the line's horizontal band (as clip_line_to_ann_complex() is unbounded along the sides): the units of the
    line with at least clip_min_token_fraction of their width inside those intervals are kept. With several
    occurrences, the first with text wins.
    regions: hull_regions(training_pages, shape) if already computed
    Returns {field: entity}
    """
    if not units or not lines:
        return {}
    from shapely.geometry import box as shapely_box

    ub = _xyxy(units)
    width = np.maximum(ub[:, 2] - ub[:, 0], 1e-12)
    lb = _xyxy(lines)
    line_boxes = [shapely_box(*b) for b in lb]
    out = {}
    for name, hulls in (hull_regions(training_pages, shape) if regions is None else regions).items():
        for hull in hulls:
            if hull.is_empty or hull.area <= 0:
                continue
            hx1, hy1, hx2, hy2 = hull.bounds
            # only lines whose box meets the bounding box of the region can meet the region
            near = np.nonzero((lb[:, 0] <= hx2) & (lb[:, 2] >= hx1) & (lb[:, 1] <= hy2) & (lb[:, 3] >= hy1))[0]
            chosen = []
            for k in near:
                line, line_box = lines[k], line_boxes[k]
                if not line_box.intersects(hull):
                    continue
                score = _cli_overlap_score(line_box.intersection(hull).area, line_box.area, hull.area, threshold)
                if score < threshold:
                    continue
                band = hull.intersection(shapely_box(hx1 - 1.0, line["y"], hx2 + 1.0, line["y"] + line["h"]))
                if band.is_empty:
                    continue
                intervals = _x_intervals(band)
                for i in line["units"]:
                    between = sum(max(0.0, min(ub[i, 2], bx2) - max(ub[i, 0], bx1)) for bx1, bx2 in intervals)
                    if between / width[i] >= clip_min_token_fraction:
                        chosen.append(i)
            if chosen:
                entity = entity_of([units[i] for i in sorted(set(chosen))])
                if entity[0]:
                    out[name] = entity
                    break
    return out


def length_one_field_values(result, fields, max_gap=0):
    """
    Fields of length 1 from the labeling: for every field, the run of units with that label (consecutive in OCR
    order, allowing max_gap other units in between) with the highest sum of unary probabilities.
    Returns {field: (score, tokens)}
    """
    labels, units, U, label_list = result["labels"], result["units"], result["U"], result["label_list"]
    out = {}
    for name in fields:
        if name not in label_list:
            continue
        a = label_list.index(name)
        idx = [p for p, label in enumerate(labels) if label == name]
        runs, current = [], []
        for p in idx:
            if current and p - current[-1] > max_gap + 1:
                runs.append(current)
                current = []
            current.append(p)
        if current:
            runs.append(current)
        best = None
        for run in runs:
            score = float(np.exp(U[run, a]).sum())
            tokens = [t for p in run for t in units[p]["tokens"]]
            if best is None or score > best[0]:
                best = (score, tokens)
        if best is not None:
            out[name] = best
    return out


def line_item_entities(result, line_fields):
    """Fitted line items as lists of (field, entity), fields in OCR text order"""
    items = []
    for item in result["line_items"]:
        by_field = {}
        for p in item:
            label = result["labels"][p]
            if label in line_fields:
                by_field.setdefault(label, []).extend(result["units"][p]["tokens"])
        fields = [(label, entity_of(tokens)) for label, tokens in by_field.items()]
        fields = [(label, e) for label, e in fields if e[0]]
        if fields:
            fields.sort(key=lambda f: f[1][2][0][0] if f[1][2] else 0)
            items.append(fields)
    items.sort(key=lambda fields: (min(e[1][2] for _, e in fields), min(e[1][1] for _, e in fields)))
    return items


# worker globals (fork)
_W = {}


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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "template" in model.prepared:
            # line items trained without the standard field labels (shared by the template modes), standard fields
            # from the template annotations
            result = label_page_prepared(test, model.prepared["template"], drop_small=options["drop_small"],
                                         fit_kwargs=fit_kwargs)
            items = line_item_entities(result, line_fields)
            association = {"threshold": options["association_overlap_threshold"],
                           "clip_min_token_fraction": options["clip_min_token_fraction"]}
            if "standard" in modes:
                out["standard"] = {"standard": overlap_standard_fields(test["boxes"], test["lines"], None,
                                                                       boxes=model.template_boxes, **association),
                                   "line_items": items}
            if "hull" in modes:
                regions = model.hull_regions(options["hull_shape"])
                out["hull"] = {"standard": hull_standard_fields(test["boxes"], test["lines"], None, **association,
                                                                shape=options["hull_shape"], regions=regions),
                               "line_items": items}
        if "lineitem1" in model.prepared:
            result = label_page_prepared(test, model.prepared["lineitem1"], drop_small=options["drop_small"],
                                         fit_kwargs=fit_kwargs)
            values = length_one_field_values(result, ann.standard_fields)
            out["lineitem1"] = {"standard": {name: (score, entity_of(tokens))
                                             for name, (score, tokens) in values.items()},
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


def document_predictions(page_predictions, mode, standard_fields):
    """
    VRDU extraction list of one document from its page predictions (in page order).
    Standard fields: standard and hull modes take the field from the best aligned page (most inliers) where it is
    not empty,
    lineitem1 mode from the page with the highest score. Line items: all pages, one after another.
    """
    best = {}
    items = []
    for pred in page_predictions:
        if mode not in pred:
            continue
        for name, value in pred[mode]["standard"].items():
            score, entity = (pred["inliers"], value) if mode in TEMPLATE_MODES else value
            if name not in best or score > best[name][0]:
                best[name] = (score, entity)
        items.extend(pred[mode]["line_items"])
    extractions = [[name, best[name][1]] for name in standard_fields if name in best]
    ordered, merges = order_line_items_for_grouping(items)
    for item in ordered:
        extractions.extend([name, entity] for name, entity in item)
    return extractions, merges


# ----------------------------------------------------------------------------------------------------------------
# Splits


def sample_validation(split, split_name, seed=0):
    """
    n documents sampled at random (without replacement) from the validation documents of a split, n = the number of
    test documents of the split, at most all validation documents. Deterministic for a seed and split name.
    """
    valid = list(split["valid"])
    n = min(len(split["test"]), len(valid))
    return random.Random(f"{seed}-{split_name}").sample(valid, n)


def write_eval_split(eval_base, dataset_dir, split_name, split, eval_files):
    """
    Evaluation base directory for the VRDU toolkit: main/ linked to the dataset's main/, and the split file with the
    evaluated documents as its "test" list (the toolkit scores only those), training documents unchanged.
    """
    eval_base = Path(eval_base)
    (eval_base / "few_shot-splits").mkdir(parents=True, exist_ok=True)
    main = eval_base / "main"
    if not main.exists():
        os.symlink(os.path.abspath(Path(dataset_dir) / "main"), main)
    used = set(eval_files)
    derived = {"train": list(split["train"]), "valid": [f for f in split["valid"] if f not in used],
               "test": list(eval_files)}
    with open(eval_base / "few_shot-splits" / f"{split_name}.json", "w", encoding="utf-8") as f:
        json.dump(derived, f)


def run_split(split_file, dataset_dir, meta, records, args):
    split_name = Path(split_file).stem
    with open(split_file, encoding="utf-8") as f:
        split = json.load(f)
    train_files, test_files = list(split["train"]), list(split["test"])
    n_test = len(test_files)
    if args.eval_set == "valid":
        test_files = sample_validation(split, split_name, args.valid_seed)
        write_eval_split(Path(args.output_dir) / "eval_base", dataset_dir, split_name, split, test_files)
        if len(test_files) < n_test:
            print(f"  validation set has {len(test_files)} documents, fewer than the {n_test} test documents: "
                  f"using all of them", flush=True)
    print(f"=== {split_name}: {len(train_files)} training and {len(test_files)} {args.eval_set} documents", flush=True)
    t0 = time.time()

    cache_dir = Path(args.cache_dir or Path(args.output_dir) / "page_images")
    render_pages(dataset_dir, records, train_files + test_files, cache_dir, args.dpi, args.processes)

    work_dir = Path(args.output_dir) / "work"
    alignment_file = work_dir / (f"{split_name}-alignment.pkl" if args.eval_set == "test"
                                 else f"{split_name}-valid_SD_{args.valid_seed}-alignment.pkl")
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
                          root_cache_size=args.root_cache_size)
    _W.update(annotator=annotator, test_alignment=test_alignment, modes=args.standard_fields,
              options={"appearance": args.appearance, "glue": not args.no_glue, "drop_small": not args.keep_small,
                       "fit_time_limit": args.fit_time_limit,
                       "association_overlap_threshold": args.association_overlap_threshold,
                       "clip_min_token_fraction": args.clip_min_token_fraction,
                       "hull_shape": args.hull_shape,
                       "max_pooled": args.max_pooled})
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
                   **({"valid_seed": args.valid_seed, "split_test_documents": n_test,
                       "split_valid_documents": len(split["valid"])} if args.eval_set == "valid" else {}),
                   "train_pages": sum(len(records[f]["ocr"]["pages"]) for f in train_files),
                   "train_pages_aligned_to_other_training_pages": len(alignment["train_links"]),
                   "components_with_training_pages": sum(any(k[0] in train_set for k in c)
                                                         for c in alignment["components"]),
                   "component_sizes_train_test": sorted(([sum(k[0] in train_set for k in c),
                                                          sum(k[0] not in train_set for k in c)]
                                                         for c in alignment["components"]), reverse=True),
                   "closest_templates_used": len(alignment["pooled"]),
                   "pooled_pages_per_closest_template": round(float(np.mean(
                       [1 + len(v) for v in alignment["pooled"].values()])), 2) if alignment["pooled"] else None,
                   "test_pages": n_test_pages, "test_pages_aligned": len(test_alignment),
                   "test_documents_with_no_aligned_page": sum(
                       not any((f, p["page_id"]) in test_alignment for p in records[f]["ocr"]["pages"])
                       for f in test_files),
                   "seconds_alignment": round(t_align, 1),
                   "seconds_prediction_per_page": round(float(np.mean([p["seconds"] for p in predictions.values()])), 2)
                   if predictions else None}
    standard_fields = standard_field_names(meta)
    for mode in args.standard_fields:
        results, merges = {}, 0
        for filename in test_files:
            pages = [predictions[(filename, p["page_id"])] for p in records[filename]["ocr"]["pages"]
                     if (filename, p["page_id"]) in predictions]
            results[filename], m = document_predictions(pages, mode, standard_fields)
            merges += m
        out_dir = Path(args.output_dir) / mode
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {"meta": {"method": f"sfrd-{mode}", "split": split_name, "unit": args.unit,
                            "appearance": args.appearance, "standard_fields": mode, "eval_set": args.eval_set,
                            **({"valid_seed": args.valid_seed} if args.eval_set == "valid" else {}),
                            **({"hull_shape": args.hull_shape} if mode == "hull" else {}),
                            "max_pooled": args.max_pooled},
                   "results": results}
        with open(out_dir / f"{split_name}-test_predictions.json", "w", encoding="utf-8") as f:
            json.dump(payload, f)
        diagnostics[f"{mode}_line_items_merged_by_toolkit_grouping"] = merges
    diagnostics["seconds_total"] = round(time.time() - t0, 1)
    diag_dir = Path(args.output_dir) / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    with open(diag_dir / f"{split_name}.json", "w", encoding="utf-8") as f:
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
                             "overlap score and clipped to its sides (as the SfRD CLI); hull: the same with a region "
                             "made from the field's pooled annotations (see --hull_shape); lineitem1: label standard "
                             "fields as line items of length 1 (unary potential only). One output directory per mode")
    parser.add_argument("--association_overlap_threshold", type=float, default=0.03,
                        help="standard and hull modes: min overlap score of an OCR line and a template box or hull "
                             "(as in the SfRD CLI)")
    parser.add_argument("--hull_shape", choices=HULL_SHAPES, default="union",
                        help="hull mode: region of the pooled annotation boxes of a field, their union (default) or "
                             "their convex hull")
    parser.add_argument("--clip_min_token_fraction", type=float, default=0.5,
                        help="standard and hull modes: min fraction of a unit's width between the box (hull) sides to keep it")
    parser.add_argument("--config", default="", help="SfRD alignment config TOML (overrides the defaults)")
    parser.add_argument("--cache_dir", default=None, help="rendered page images (default <output_dir>/page_images)")
    parser.add_argument("--dpi", type=int, default=100)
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
                             "1 = only the closest template) for the line items of every mode, the hull regions and "
                             "the lineitem1 standard fields; default all of the component")
    parser.add_argument("--root_cache_size", type=int, default=2,
                        help="closest templates whose prepared training set (models, regions) a worker keeps")
    parser.add_argument("--unit", default="tokens", help="OCR unit: tokens | lines | paragraphs | blocks")
    parser.add_argument("--appearance", default="pca", help="unary appearance features: hog | pca | none")
    parser.add_argument("--no_glue", action="store_true", help="do not glue OCR sub-tokens into words")
    parser.add_argument("--keep_small", action="store_true",
                        help="keep fitted line items with fewer fields than any training line item")
    parser.add_argument("--eval_set", choices=("test", "valid"), default="test",
                        help="valid: predict n random validation documents instead of the test documents, n = the "
                             "number of test documents of the split (at most all validation documents), and write "
                             "<output_dir>/eval_base/ to evaluate them with vrdu.evaluate --base_dirpath")
    parser.add_argument("--valid_seed", type=int, default=0, help="seed of the validation sample")
    parser.add_argument("--fit_time_limit", type=float, default=None, help="time limit (s) of fit_model() per page")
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
