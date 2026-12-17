# Inference on one page: label the OCR units of a test annotation and link them into line items.
# Same steps as the scoring in sfrd/lineitems/tests.py (evaluate()), without any ground truth:
#   1. optionally glue OCR sub-tokens into words (sfrd.lineitems.preprocessing)
#   2. unary potential (k-NN) and pairwise potential (offsets inside line items) from the training pages
#   3. fit_model(): every unit gets one label, line item labels are linked into chains
#   4. optionally drop fitted line items with fewer fields than any training line item
#
# Labels of the training pages that are in no training line item (e.g. unrepeated VRDU fields such as advertiser,
# see annotations_vrdu.record_to_pages(standard_fields=...)) are "line items of length 1": they have no pairwise
# potential and fit_model() gives them to units on their unary potential alone.

import numpy as np

from .optimization import fit_model
from .postprocessing import drop_small_line_items
from .potentials import (BACKGROUND_LABEL, allowed_pairs, field_skip_penalties, fit_pairwise, fit_unary,
                         min_line_item_fields, pairwise_potential, unary_potential)
from .preprocessing import glue_test_annotation, glue_training_page


class PreparedTraining:
    """
    Everything label_page() derives from the training pages alone, done once so that many test pages can be labeled
    with the same training pages (see label_page_prepared()): the glued training pages, the fitted unary potentials
    (on tokens for gluing and on the glued units) and the fitted pairwise potential.
    skip_penalty: fit_model() penalty of a missing line item field. With per_field_skip it is scaled per field by how
    often the training line items have the field (see potentials.field_skip_penalties(), smoothed with
    skip_prior_weight), and self.skip_penalty is the resulting {label: penalty} dict; otherwise it is the number as is.
    A skip_penalty in the fit_kwargs of label_page_prepared() overrides self.skip_penalty.
    """

    def __init__(self, train_pages, glue=True, glue_min_prob=0.3, skip_penalty=5.0, per_field_skip=False,
                 skip_prior_weight=1.0, **unary_kwargs):
        self.glue, self.glue_min_prob = glue, glue_min_prob
        self.skip_penalty = skip_penalty
        self.empty = not train_pages
        if self.empty:
            return
        self.token_unary = fit_unary(train_pages, **unary_kwargs) if glue else None
        unit_pages = [glue_training_page(page) for page in train_pages] if glue else train_pages
        self.unit_unary = fit_unary(unit_pages, **unary_kwargs)
        self.pairwise = fit_pairwise(unit_pages) if allowed_pairs(unit_pages) else None
        self.min_fields = min_line_item_fields(unit_pages)
        if per_field_skip:
            self.skip_penalty = field_skip_penalties(unit_pages, skip_penalty, skip_prior_weight)


def label_page_prepared(test_annotation, prepared, drop_small=True, fit_kwargs=None, explain=False):
    """
    label_page() with the training side already done (PreparedTraining), same result.
    explain: the result also has "knn", the k-NN details of the unary potential of the units
    (UnaryModel.explain(): features, neighbours, distances, votes; its training side is prepared.unit_unary), and,
    when there is a pairwise potential, "fit": the edges chosen by fit_model() ([(p, q, label_a, label_b)], before
    small line items are dropped), the solver status and the objective value
    """
    fit_kwargs = {"skip_penalty": prepared.skip_penalty, **(fit_kwargs or {})}
    boxes = test_annotation["boxes"]
    if not boxes or prepared.empty:
        return {"units": [], "labels": [], "line_items": [], "U": np.zeros((0, 0)), "label_list": []}

    if prepared.glue:
        test_annotation = glue_test_annotation(test_annotation, None, min_prob=prepared.glue_min_prob,
                                               unary=lambda annotation, _: prepared.token_unary(annotation))
    else:
        test_annotation = {**test_annotation,
                           "boxes": [{**box, "tokens": box.get("tokens", [box])} for box in boxes]}
    units = test_annotation["boxes"]

    if explain:
        knn = prepared.unit_unary.explain(test_annotation)
        U, labels = knn["U"], knn["labels"]
    else:
        knn = None
        U, labels = prepared.unit_unary(test_annotation)
    fit = None
    if prepared.pairwise is not None:
        P = prepared.pairwise(test_annotation)
        if explain:
            fitted, fitted_items, value, edges, status = fit_model((U, labels), P, return_edges=True, **fit_kwargs)
            fit = {"edges": edges, "status": status, "value": float(value)}
        else:
            fitted, fitted_items, _ = fit_model((U, labels), P, **fit_kwargs)
    else:
        # no training line items: every label is a field of length 1 (or background), the optimum is the argmax
        fitted, fitted_items = [labels[a] for a in np.argmax(U, axis=1)], []
    if drop_small:
        fitted, fitted_items = drop_small_line_items(fitted, fitted_items, prepared.min_fields)
    result = {"units": units, "labels": list(fitted), "line_items": fitted_items, "U": U, "label_list": labels}
    if knn is not None:
        result["knn"] = knn
    if fit is not None:
        result["fit"] = fit
    return result


def label_page(test_annotation, train_pages, glue=True, glue_min_prob=0.3, drop_small=True, fit_kwargs=None,
               unary=unary_potential, pairwise=pairwise_potential, skip_penalty=5.0, per_field_skip=False,
               skip_prior_weight=1.0, **unary_kwargs):
    """
    test_annotation: {"image", "boxes"} with unlabeled OCR units (x, y, w, h relative, and "text", "segments",
                     "glued" if available), in the frame of the training pages
    train_pages: labeled page annotations in the same frame (see sfrd.annotations_vrdu)
    Returns a dict:
      "units": the units that were labeled (glued words if glue, each with "tokens": the test boxes it was made from)
      "labels": fitted label of every unit, "line_items": fitted line items as lists of unit indices
      "U", "label_list": the unary potential of the units and its label axis
    skip_penalty, per_field_skip, skip_prior_weight: skip penalty of fit_model(), see PreparedTraining (a skip_penalty
    in fit_kwargs overrides them)
    To label many pages with the same training pages, prepare them once: PreparedTraining + label_page_prepared().
    """
    if unary is unary_potential and pairwise is pairwise_potential:
        if not test_annotation["boxes"] or not train_pages:
            return label_page_prepared(test_annotation, PreparedTraining([]))
        prepared = PreparedTraining(train_pages, glue=glue, glue_min_prob=glue_min_prob, skip_penalty=skip_penalty,
                                    per_field_skip=per_field_skip, skip_prior_weight=skip_prior_weight,
                                    **unary_kwargs)
        return label_page_prepared(test_annotation, prepared, drop_small=drop_small, fit_kwargs=fit_kwargs)

    # custom potential functions
    fit_kwargs = fit_kwargs or {}
    boxes = test_annotation["boxes"]
    if not boxes or not train_pages:
        return {"units": [], "labels": [], "line_items": [], "U": np.zeros((0, 0)), "label_list": []}

    if glue:
        test_annotation = glue_test_annotation(test_annotation, train_pages, min_prob=glue_min_prob,
                                               unary=unary, **unary_kwargs)
        train_pages = [glue_training_page(page) for page in train_pages]
    else:
        test_annotation = {**test_annotation,
                           "boxes": [{**box, "tokens": box.get("tokens", [box])} for box in boxes]}
    units = test_annotation["boxes"]

    U, labels = unary(test_annotation, train_pages, **unary_kwargs)
    if per_field_skip:
        skip_penalty = field_skip_penalties(train_pages, skip_penalty, skip_prior_weight)
    fit_kwargs = {"skip_penalty": skip_penalty, **fit_kwargs}
    if allowed_pairs(train_pages):
        P = pairwise(test_annotation, train_pages)
        fitted, fitted_items, _ = fit_model((U, labels), P, **fit_kwargs)
    else:
        # no training line items: every label is a field of length 1 (or background), the optimum is the argmax
        fitted, fitted_items = [labels[a] for a in np.argmax(U, axis=1)], []
    if drop_small:
        fitted, fitted_items = drop_small_line_items(fitted, fitted_items, min_line_item_fields(train_pages))
    return {"units": units, "labels": list(fitted), "line_items": fitted_items, "U": U, "label_list": labels}


def length_one_fields(train_pages):
    """Labels of training units that are in no training line item (fields of length 1), without background"""
    in_items = {box["label"] for page in train_pages for item in page["line_items"] for box in item}
    return sorted({box["label"] for page in train_pages for box in page["boxes"]}
                  - in_items - {BACKGROUND_LABEL})
