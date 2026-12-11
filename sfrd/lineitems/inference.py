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
from .potentials import BACKGROUND_LABEL, allowed_pairs, min_line_item_fields, pairwise_potential, unary_potential
from .preprocessing import glue_test_annotation, glue_training_page


def label_page(test_annotation, train_pages, glue=True, glue_min_prob=0.3, drop_small=True, fit_kwargs=None,
               unary=unary_potential, pairwise=pairwise_potential, **unary_kwargs):
    """
    test_annotation: {"image", "boxes"} with unlabeled OCR units (x, y, w, h relative, and "text", "segments",
                     "glued" if available), in the frame of the training pages
    train_pages: labeled page annotations in the same frame (see sfrd.annotations_vrdu)
    Returns a dict:
      "units": the units that were labeled (glued words if glue, each with "tokens": the test boxes it was made from)
      "labels": fitted label of every unit, "line_items": fitted line items as lists of unit indices
      "U", "label_list": the unary potential of the units and its label axis
    """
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
