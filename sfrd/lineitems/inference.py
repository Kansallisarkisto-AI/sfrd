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
from .potentials import (BACKGROUND_LABEL, DEFAULT_CONTENT_LEVEL, allowed_pairs, content_training_data,
                         field_presence_penalties,
                         field_skip_penalties, fit_pairwise, fit_unary, min_line_item_fields, pairwise_potential,
                         training_blank_form, unary_potential)
from .preprocessing import glue_test_annotation, glue_training_page


class PreparedTraining:
    """
    Everything label_page() derives from the training pages alone, done once so that many test pages can be labeled
    with the same training pages (see label_page_prepared()): the glued training pages, the fitted unary potentials
    (on tokens for gluing and on the glued units) and the fitted pairwise potential.
    skip_penalty: fit_model() penalty of a missing line item field. With per_field_skip it is scaled per field by how
    likely the training line items make the field (see potentials.field_skip_penalties(): the rule of succession, with
    skip_prior_weight pseudo-line items with and without the field), and self.skip_penalty is the resulting
    {label: penalty} dict; otherwise it is the number as is.
    A skip_penalty in the fit_kwargs of label_page_prepared() overrides self.skip_penalty.
    presence_labels: labels of fields that are expected once per page (e.g. the standard field line item of the VRDU
    standarditem mode). They are charged by their presence instead of by the chains (fit_model(presence_penalty=...)):
    self.presence_penalty = field_presence_penalties() of the glued training pages, from skip_penalty (with
    per_field_skip scaled by the probability that a page has the field, by the rule of succession over the training
    pages with skip_prior_weight pseudo-pages with and without it). None: no presence penalties (every line item field
    is charged by the chains).
    presence_penalty: the base penalty of the presence fields (None: skip_penalty). It is weighed against the unary
    evidence: a field is filled with units whose unary loss (log P(background) - log P(field), summed over the units,
    minus the pairwise reward) is below its penalty, so a large one fills fields that are absent from the page.
    The blank form of the training pages (for the content feature of the unary potential) is computed once and shared
    by the token and the unit level unary models. blank_images: unlabeled pages of the template in the frame of the
    training pages, added to the blank form (training_blank_form(extra_images=...)), e.g. aligned test pages when
    there is a single training page.
    unary_kwargs go to fit_unary() (both levels), e.g. content_level="line" | "unit", the level of analysis of the
    content feature (potentials.content_boxes(); line level needs "line_boxes" on the pages and "line" on the units).
    single_item_labels: labels with at most one line item per page (fit_model(single_item_labels=...)), e.g. the
    standard field line item of the VRDU standarditem mode. None: no limit.
    content_regressions: {"token": ContentRegression, "unit": ContentRegression} logistic regressions of the content
    feature shared by several template components (fitted on the content_training_data() of all of them, see
    prepared_content_training_data()), used by the token and the unit level unary models instead of fitting one on
    these training pages. A missing level or None (default): fitted on these training pages.
    """

    def __init__(self, train_pages, glue=True, glue_min_prob=0.3, skip_penalty=5.0, per_field_skip=False,
                 skip_prior_weight=1.0, presence_labels=None, presence_penalty=None, blank_images=None,
                 single_item_labels=None, content_regressions=None, **unary_kwargs):
        self.glue, self.glue_min_prob = glue, glue_min_prob
        self.skip_penalty = skip_penalty
        self.presence_penalty = None
        self.single_item_labels = set(single_item_labels) if single_item_labels else None
        self.empty = not train_pages
        if self.empty:
            return
        if "blank" not in unary_kwargs:
            unary_kwargs = {**unary_kwargs, "blank": training_blank_form(train_pages, unary_kwargs.get("weights"),
                                                                         extra_images=blank_images)}
        content_regressions = content_regressions or {}
        self.token_unary = fit_unary(train_pages, content_regression=content_regressions.get("token"),
                                     **unary_kwargs) if glue else None
        unit_pages = [glue_training_page(page) for page in train_pages] if glue else train_pages
        self.unit_unary = fit_unary(unit_pages, content_regression=content_regressions.get("unit"), **unary_kwargs)
        self.pairwise = fit_pairwise(unit_pages) if allowed_pairs(unit_pages) else None
        self.min_fields = min_line_item_fields(unit_pages)
        if per_field_skip:
            self.skip_penalty = field_skip_penalties(unit_pages, skip_penalty, skip_prior_weight)
        if presence_labels is not None:
            self.presence_penalty = field_presence_penalties(
                unit_pages, presence_labels, skip_penalty if presence_penalty is None else presence_penalty,
                skip_prior_weight, per_field=per_field_skip)


def prepared_content_training_data(train_pages, glue=True, blank_images=None, weights=None, blank=None,
                                   content_level=DEFAULT_CONTENT_LEVEL):
    """
    The training rows of the content logistic regressions that PreparedTraining(train_pages, glue=glue,
    blank_images=blank_images, weights=weights) fits: {"token": (X, y), "unit": (X, y)} (content_training_data() of
    the training pages and of the glued training pages, with the same blank form; "token" only with glue). A level is
    None when the content feature is not used. Stacked over template components, they fit regressions shared by all
    of them (ContentRegression.from_training_data(), PreparedTraining(content_regressions=...)).
    blank: the blank form, if already computed (else from the training pages and blank_images).
    content_level: level of analysis of the content feature, "line" or "unit" (potentials.content_boxes()); must be
    the content_level of the PreparedTraining that uses the regressions (an unary_kwargs entry there).
    """
    if not train_pages:
        return {"token": None, "unit": None} if glue else {"unit": None}
    if blank is None:
        blank = training_blank_form(train_pages, weights, extra_images=blank_images)
    out = {}
    if glue:
        out["token"] = content_training_data(train_pages, weights, blank, content_level)
    unit_pages = [glue_training_page(page) for page in train_pages] if glue else train_pages
    out["unit"] = content_training_data(unit_pages, weights, blank, content_level)
    return out


def label_page_prepared(test_annotation, prepared, drop_small=True, fit_kwargs=None, explain=False):
    """
    label_page() with the training side already done (PreparedTraining), same result.
    explain: the result also has "knn", the k-NN details of the unary potential of the units
    (UnaryModel.explain(): features, neighbours, distances, votes; its training side is prepared.unit_unary), and,
    when there is a pairwise potential, "fit": the edges chosen by fit_model() ([(p, q, label_a, label_b)], before
    small line items are dropped), the solver status and the objective value
    """
    fit_kwargs = {"skip_penalty": prepared.skip_penalty, "presence_penalty": prepared.presence_penalty,
                  "single_item_labels": prepared.single_item_labels, **(fit_kwargs or {})}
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
