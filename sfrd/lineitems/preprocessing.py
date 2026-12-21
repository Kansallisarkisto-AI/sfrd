# Preprocessing of OCR units before the potentials: glue OCR sub-tokens into words.
#
# OCR engines often split one word into several tokens without whitespace between them, e.g. a date into
# "05", "/", "26", "/", "20". Every token is a node of a line item chain in fit_model(), so a five token date needs
# four extra links, and each link is a chance for the chain to break (the rest of the line item then ends up in a
# separate, fragmented line item). Gluing such tokens into one unit makes chains shorter and units more
# distinctive (a whole date instead of a lone "/"), without changing the potentials or the model.
#
# A token can be glued to the next one if it has no trailing whitespace and the next token is on the same OCR line
# (box["glued"], set by sfrd.annotations_vrdu.ocr_boxes()). Field boundaries do not always fall on whitespace,
# e.g. VRDU annotates the date range "02/21/20-02/25/20" as start date "02/21/", background "20-02" and end date
# "/25/20". So a glued run is also cut where the label changes:
# - training pages (glue_training_page): where the annotated label or line item changes
# - test pages (glue_test_annotation): where the unary potential of the tokens (fitted on token level training
#   pages) confidently predicts two different labels
# Idea adapted from vrdu_lineitems (candidates.py: glue sub-tokens into words except where their unary labels differ).

import numpy as np

from .potentials import unary_potential


def merge_boxes(boxes):
    """
    One unit from consecutive OCR units: union box, concatenated text and segments, "glued" of the last unit.
    "tokens" lists the units it was made from (their own "tokens" if they were already merged). "line": the OCR text
    line of the units if they share one (glued runs never cross lines), else None.
    """
    x0 = min(box["x"] for box in boxes)
    y0 = min(box["y"] for box in boxes)
    x1 = max(box["x"] + box["w"] for box in boxes)
    y1 = max(box["y"] + box["h"] for box in boxes)
    merged = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
              "text": "".join(box.get("text", "") for box in boxes),
              "segments": [segment for box in boxes for segment in box.get("segments", [])],
              "glued": boxes[-1].get("glued", False),
              "tokens": [token for box in boxes for token in box.get("tokens", [box])]}
    if "label" in boxes[0]:
        merged["label"] = boxes[0]["label"]
    lines = {box.get("line") for box in boxes}
    if any("line" in box for box in boxes):
        merged["line"] = lines.pop() if len(lines) == 1 else None
    return merged


def glue_runs(boxes, cut=None):
    """
    Index runs of boxes to glue: box i and box i + 1 are in the same run if box i is glued (no whitespace before
    the next box on the same OCR line) and cut(i) is False. Returns a list of lists of box indices, in order.
    """
    runs, current = [], []
    for i, box in enumerate(boxes):
        current.append(i)
        if not (box.get("glued", False) and i + 1 < len(boxes) and not (cut and cut(i))):
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def glue_training_page(page):
    """
    Glue the OCR units of an annotated page into words, cutting where the label or the line item changes.
    Returns a new page dict (other keys kept) with the merged "boxes" and "line_items" (line items keep their
    canonical field order: units are ordered as their first token was).
    """
    boxes = page["boxes"]
    item_of = {id(box): k for k, item in enumerate(page["line_items"]) for box in item}

    def key(i):
        return boxes[i]["label"], item_of.get(id(boxes[i]))

    runs = glue_runs(boxes, cut=lambda i: key(i) != key(i + 1))
    merged = [boxes[run[0]] if len(run) == 1 else merge_boxes([boxes[i] for i in run]) for run in runs]
    unit_of = {id(boxes[i]): unit for run, unit in zip(runs, merged) for i in run}

    line_items = []
    for item in page["line_items"]:
        units, seen = [], set()
        for box in item:
            unit = unit_of[id(box)]
            if id(unit) not in seen:
                seen.add(id(unit))
                units.append(unit)
        line_items.append(units)
    return {**page, "boxes": merged, "line_items": line_items}


def glue_test_annotation(test_annotation, token_training_annotations, min_prob=0.3, unary=unary_potential,
                         **unary_kwargs):
    """
    Glue the OCR units of a test annotation (no labels) into words. The labels are predicted on token level:
    unary(test_annotation, token_training_annotations, **unary_kwargs), with the training pages NOT glued.
    A glued run is cut between two tokens if both have a most probable label with probability >= min_prob and
    the labels differ (an uncertain token, e.g. a lone "/", does not cut).
    Returns a new annotation dict with the merged "boxes" (each with "tokens", the test boxes it was made from).
    """
    boxes = test_annotation["boxes"]
    if not boxes:
        return {**test_annotation, "boxes": []}
    U, _ = unary(test_annotation, token_training_annotations, **unary_kwargs)
    best = np.argmax(U, axis=1)
    confident = np.exp(U[np.arange(len(U)), best]) >= min_prob

    def cut(i):
        return confident[i] and confident[i + 1] and best[i] != best[i + 1]

    runs = glue_runs(boxes, cut)
    merged = [merge_boxes([boxes[i] for i in run]) for run in runs]
    return {**test_annotation, "boxes": merged}
