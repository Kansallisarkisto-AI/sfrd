# Postprocessing of the labeling of fit_model(). Does not change the model or its optimum, only filters the result.

from .potentials import BACKGROUND_LABEL


def drop_small_line_items(labels, line_items, min_fields):
    """
    Drop fitted line items with fewer than min_fields distinct fields, and label their units BACKGROUND_LABEL.

    Every training line item has at least min_line_item_fields(training annotations) distinct fields, so a fitted
    line item with fewer is implausible: in practice it is a header row ("Ch | Start | End"), an address or a
    total line that looks like a short piece of a line item. fit_model() can make such chains because a chain only
    needs two units, and the skip penalty of the missing fields is smaller than the unary and pairwise reward.

    labels, line_items: as returned by fit_model() (labels of all units, line items as lists of unit indices)
    min_fields: e.g. min_line_item_fields(pooled_training_annotations). 0 or 1 keeps every line item.
    Returns (labels, line_items) with the small line items removed (labels is a new list).
    """
    labels = list(labels)
    kept = []
    for item in line_items:
        if len({labels[p] for p in item}) >= min_fields:
            kept.append(item)
        else:
            for p in item:
                labels[p] = BACKGROUND_LABEL
    return labels, kept
