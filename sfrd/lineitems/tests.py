# Test by loading a random VRDU document with at least two pages with line items, selecting one at random as the test page
# and calculating unary and pairwise potentials based on the rest.
# The test page is given only its OCR units (tokens by default) and image, as at inference: its annotations are not
# passed to the potentials and are only used afterwards as ground truth for scoring.
# Training can be limited to a number of pages and line items per page, down to one page with one line item
# (the tokens of removed line items are removed from the page, as if it had fewer rows).
# test_minimal_sample() also checks every appearance mode with one line item and no other boxes (too few for PCA).
# Raw VRDU pages are used as is (pages of one document share a template, in practice they would be aligned with SfRD first).
# By default OCR sub-tokens are glued into words before the potentials (training pages with their annotations, the
# test page with a token level unary potential, see sfrd/lineitems/preprocessing.py), and fitted line items with fewer
# fields than any training line item are dropped (see sfrd/lineitems/postprocessing.py).
# Line items are scored by exact string matching of every field against the annotated VRDU texts.
#
# Usage: python -m sfrd.lineitems.tests /path/to/vrdu/ad-buy-form [--seed 0] [--runs 1] [--unit tokens]
#            [--appearance hog] [--train_pages N] [--train_line_items M] [--no_glue] [--glue_min_prob 0.3] [--keep_small]
#            [--benchmark]

import argparse
import random
import warnings
from collections import Counter

import numpy as np

from sfrd.annotations_vrdu import find_line_item_documents, add_images
from sfrd.lineitems import unary_potential, pairwise_potential, allowed_pairs, min_line_item_fields, BACKGROUND_LABEL
from sfrd.lineitems.optimization import fit_model
from sfrd.lineitems.preprocessing import glue_test_annotation, glue_training_page
from sfrd.lineitems.postprocessing import drop_small_line_items


def limit_training(pages, max_pages=None, max_line_items=None):
    """Keep the first max_pages pages and their first max_line_items line items (None keeps all)"""
    limited = []
    for page in pages[:max_pages]:
        kept = page["line_items"][:max_line_items]
        kept_ids = {id(box) for item in kept for box in item}
        dropped = {id(box) for item in page["line_items"] for box in item if id(box) not in kept_ids}
        limited.append({**page, "boxes": [box for box in page["boxes"] if id(box) not in dropped], "line_items": kept})
    return limited


def check_potentials(U, labels, P, pairs, n):
    """Shapes, finiteness and normalization"""
    assert U.shape == (n, len(labels)) and np.all(np.isfinite(U))
    assert np.allclose(np.exp(U).sum(axis=1), 1.0)
    assert set(P) == pairs
    for (a, b), potential in P.items():
        assert BACKGROUND_LABEL not in (a, b)
        assert potential.shape == (n, n)


def unit_ground_truth(test_page, units):
    """
    Ground truth label and line item index of each unit of the test page, from the token annotations: units are
    test page boxes, or glued units with "token_index" (the indices in test_page["boxes"] of the tokens they were
    made from). A glued unit gets the label and line item of the majority of its tokens.
    Returns (labels, items), items[p] is None for units in no line item.
    """
    item_of = {id(box): k for k, item in enumerate(test_page["line_items"]) for box in item}
    token_truth = [(box["label"], item_of.get(id(box))) for box in test_page["boxes"]]
    labels, items = [], []
    for p, unit in enumerate(units):
        if "token_index" not in unit:
            label, item = token_truth[p]
        else:
            votes = Counter(token_truth[t] for t in unit["token_index"])
            label, item = votes.most_common(1)[0][0]
        labels.append(label)
        items.append(item)
    return labels, items


def line_item_texts(units, fitted_labels, fitted_items):
    """
    Field texts of fitted line items: the texts of the units of each field concatenated in OCR text order,
    stripped of surrounding whitespace. Returns [{field: text}, ...]
    """
    texts = []
    for item in fitted_items:
        fields = {}
        for p in sorted(item, key=lambda p: (units[p]["segments"][0][0] if units[p].get("segments") else p)):
            fields[fitted_labels[p]] = fields.get(fitted_labels[p], "") + units[p].get("text", "")
        texts.append({label: text.strip() for label, text in fields.items()})
    return texts


def true_line_item_texts(test_page):
    """
    Ground truth field texts of the test page line items. VRDU pages have the annotated texts
    ("line_item_texts", see sfrd.annotations_vrdu), otherwise they are built from the token line items.
    """
    if "line_item_texts" in test_page:
        return test_page["line_item_texts"]
    index = {id(box): p for p, box in enumerate(test_page["boxes"])}
    return line_item_texts(test_page["boxes"], [box["label"] for box in test_page["boxes"]],
                           [[index[id(box)] for box in item] for item in test_page["line_items"]])


def count_matching_line_items(fitted, true):
    """
    Number of fitted line items that exactly match a true line item, as in the VRDU evaluation toolkit
    (benchmark_utils.get_matching_result_per_doc) but with exact string matching: a fitted line item is correct
    only if it has exactly the fields of a true line item and the text of every field is exactly the annotated
    text (after stripping surrounding whitespace). No partial credit. Each true line item can be matched once
    (multiset intersection, so identical line items on one page are counted correctly).
    """
    def key(item):
        return tuple(sorted(item.items()))
    return sum((Counter(map(key, fitted)) & Counter(map(key, true))).values())


def evaluate(test_page, train_pages, unary=unary_potential, pairwise=pairwise_potential, glue=True,
             glue_min_prob=0.3, drop_small=True, **unary_kwargs):
    """
    Potentials for test_page from train_pages, scored against the test page annotations.
    glue: glue OCR sub-tokens into words before the potentials (see sfrd.lineitems.preprocessing). Training pages
    are glued with their annotations, the test page with the token level unary potential (glue_min_prob).
    drop_small: drop fitted line items with fewer fields than any training line item (see
    sfrd.lineitems.postprocessing.drop_small_line_items()).
    Returns [field correct, field total, background correct, background total, pairs correct, pairs total]
    for the unary potential and the pairwise potential, followed by the same six counts for the labeling of fit_model(),
    followed by [line items correct, line items extracted, line items true] for the line items of fit_model()
    (see line_item_f1()). The first twelve counts are per unit (glued units take the majority annotation of their
    tokens), the line item counts compare field texts exactly (see count_matching_line_items()).
    """
    # inference input: OCR units and image only, annotations discarded
    test_annotation = {"image": test_page["image"],
                       "boxes": [{key: box[key] for key in ("x", "y", "w", "h", "text", "segments", "glued")
                                  if key in box} for box in test_page["boxes"]]}
    if glue:
        token_index = {id(box): p for p, box in enumerate(test_annotation["boxes"])}
        test_annotation = glue_test_annotation(test_annotation, train_pages, min_prob=glue_min_prob,
                                               unary=unary, **unary_kwargs)
        for unit in test_annotation["boxes"]:
            unit["token_index"] = [token_index[id(token)] for token in unit["tokens"]]
        train_pages = [glue_training_page(page) for page in train_pages]
    units = test_annotation["boxes"]

    # ground truth, only for scoring
    true_labels, true_unit_item = unit_ground_truth(test_page, units)
    true_item = {p: k for p, k in enumerate(true_unit_item) if k is not None}  # unit index -> line item index
    true_items = [[] for _ in test_page["line_items"]]  # units of each true line item, in unit order
    for p, k in true_item.items():
        true_items[k].append(p)
    n = len(units)

    U, labels = unary(test_annotation, train_pages, **unary_kwargs)
    P = pairwise(test_annotation, train_pages)
    #check_potentials(U, labels, P, allowed_pairs(train_pages), n)

    # unary: how often the most probable label is the true label, separately for field and background units
    # (field labels never seen in training count as misses)
    predicted = [labels[np.argmax(U[p])] for p in range(n)]
    fields = [p for p in range(n) if true_labels[p] != BACKGROUND_LABEL]
    background = [p for p in range(n) if true_labels[p] == BACKGROUND_LABEL]
    field_correct = sum(predicted[p] == true_labels[p] for p in fields)
    background_correct = sum(predicted[p] == BACKGROUND_LABEL for p in background)

    # pairwise: for each true pair (p with label a, q with label b) inside a test line item, is the best scoring
    # partner of p (pairwise + unary of the partner) a unit with label b in the same line item
    # (pairs that are not allowed count as misses)
    pair_total = pair_correct = 0
    for item in true_items:
        for i in range(len(item)):
            for j in range(i + 1, len(item)):
                p, q = item[i], item[j]
                a, b = true_labels[p], true_labels[q]
                pair_total += 1
                if (a, b) not in P:
                    continue
                best = np.argmax(P[(a, b)][p] + U[:, labels.index(b)])
                pair_correct += true_item.get(best) == true_item[p] and true_labels[best] == b

    # labeling: fit_model() on the potentials, scored like the unary labels. A true pair counts as correct if both of
    # its units got their true labels and are in the same fitted line item
    fitted, fitted_items, _ = fit_model((U, labels), P)
    if drop_small:
        fitted, fitted_items = drop_small_line_items(fitted, fitted_items, min_line_item_fields(train_pages))
    fit_field_correct = sum(fitted[p] == true_labels[p] for p in fields)
    fit_background_correct = sum(fitted[p] == BACKGROUND_LABEL for p in background)
    fitted_item = {p: k for k, item in enumerate(fitted_items) for p in item}
    fit_pair_correct = 0
    for item in true_items:
        for i in range(len(item)):
            for j in range(i + 1, len(item)):
                p, q = item[i], item[j]
                fit_pair_correct += (fitted[p] == true_labels[p] and fitted[q] == true_labels[q]
                                     and p in fitted_item and fitted_item[p] == fitted_item.get(q))

    # line items: exact string match of every field against the annotated texts (see count_matching_line_items())
    fitted_texts = line_item_texts(units, fitted, fitted_items)
    true_texts = true_line_item_texts(test_page)
    items_correct = count_matching_line_items(fitted_texts, true_texts)

    return np.array([field_correct, len(fields), background_correct, len(background), pair_correct, pair_total,
                     fit_field_correct, len(fields), fit_background_correct, len(background), fit_pair_correct,
                     pair_total, items_correct, len(fitted_texts), len(true_texts)])


def line_item_f1(scores):
    """Micro precision, recall and F1 of line items from the counts of evaluate() (summed over pages), as in VRDU"""
    correct, extracted, true = scores[12:15]
    precision = correct / extracted if extracted else 0.0
    recall = correct / true if true else 0.0
    f1 = 2 * correct / (extracted + true) if extracted + true else 0.0
    return precision, recall, f1


def format_scores(scores):
    precision, recall, f1 = line_item_f1(scores)
    return (f"unary accuracy: fields {scores[0]}/{scores[1]}, background {scores[2]}/{scores[3]}; "
            f"pairwise best partner accuracy {scores[4]}/{scores[5]}; "
            f"labeling accuracy: fields {scores[6]}/{scores[7]}, background {scores[8]}/{scores[9]}, "
            f"pairs {scores[10]}/{scores[11]}; "
            f"line items: {scores[12]} correct of {scores[13]} extracted and {scores[14]} true, "
            f"precision {precision:.3f}, recall {recall:.3f}, F1 {f1:.3f}")


def test_potentials(dataset_dir, documents, rng, max_pages=None, max_line_items=None, appearance="hog", glue=True,
                    glue_min_prob=0.3, drop_small=True):
    filename, pages = rng.choice(documents)
    pages = add_images(dataset_dir, pages)
    test_page = rng.choice(pages)
    train_pages = limit_training([page for page in pages if page is not test_page], max_pages, max_line_items)

    scores = evaluate(test_page, train_pages, appearance=appearance, glue=glue, glue_min_prob=glue_min_prob,
                      drop_small=drop_small)
    print(f"{filename} page {test_page['page']} (trained on {len(train_pages)} pages, "
          f"{sum(len(page['line_items']) for page in train_pages)} line items): {len(test_page['boxes'])} units, "
          f"{len(test_page['line_items'])} line items")
    print("  " + format_scores(scores))
    return scores


def benchmark(dataset_dir, documents, rng, runs, appearances=("hog", "pca", "none"),
              scenarios=((None, None), (1, None), (1, 1)), glue=True, glue_min_prob=0.3, drop_small=True):
    """Compare appearance modes with all / limited training (max pages, max line items) on the same random test pages"""
    cases = []
    for filename, pages in rng.sample(documents, min(runs, len(documents))):
        pages = add_images(dataset_dir, pages)
        test_page = rng.choice(pages)
        cases.append((test_page, [page for page in pages if page is not test_page]))

    print(f"benchmark on {len(cases)} documents (fraction correct: unary fields, unary background, pairwise best partner, "
          "labeling fields, labeling background, labeling pairs; line item F1)")
    for max_pages, max_line_items in scenarios:
        for appearance in appearances:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scores = sum(evaluate(test_page, limit_training(train_pages, max_pages, max_line_items),
                                      appearance=appearance, glue=glue, glue_min_prob=glue_min_prob,
                                      drop_small=drop_small)
                             for test_page, train_pages in cases)
            print(f"  pages {max_pages or 'all'}, line items {max_line_items or 'all'}, {appearance:4s}: "
                  f"{scores[0] / scores[1]:.3f} {scores[2] / scores[3]:.3f} {scores[4] / scores[5]:.3f}  "
                  f"{scores[6] / scores[7]:.3f} {scores[8] / scores[9]:.3f} {scores[10] / scores[11]:.3f}  "
                  f"{line_item_f1(scores)[2]:.3f}")


def test_minimal_sample(dataset_dir, documents, rng):
    """One training page with one line item and nothing else on it: every appearance mode must still work"""
    filename, pages = rng.choice(documents)
    pages = add_images(dataset_dir, pages[:2])
    train = limit_training(pages[:1], 1, 1)
    train[0]["boxes"] = list(train[0]["line_items"][0])  # only the boxes of the one line item
    test = {"image": pages[1]["image"], "boxes": [{key: box[key] for key in "xywh"} for box in pages[1]["boxes"]]}

    pairs = allowed_pairs(train)
    P = pairwise_potential(test, train)
    for appearance in ("hog", "pca", "none"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            U, labels = unary_potential(test, train, appearance=appearance)
        #check_potentials(U, labels, P, pairs, len(test["boxes"]))
        assert (appearance == "pca") == bool(caught)  # PCA is skipped with a warning
    print(f"minimal sample ok ({filename}: {len(train[0]['boxes'])} training boxes, {len(labels)} labels)")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", help="VRDU dataset with line items, e.g. vrdu/ad-buy-form")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--runs", type=int, default=1, help="number of random documents to test")
    parser.add_argument("--unit", default="tokens", help="OCR unit to classify: tokens | lines | paragraphs | blocks")
    parser.add_argument("--appearance", default="hog", help="appearance features: hog | pca | none")
    parser.add_argument("--train_pages", type=int, default=None, help="max number of training pages")
    parser.add_argument("--train_line_items", type=int, default=None, help="max number of line items per training page")
    parser.add_argument("--no_glue", action="store_true",
                        help="classify the OCR units as they are, without gluing sub-tokens into words")
    parser.add_argument("--glue_min_prob", type=float, default=0.3,
                        help="min token unary probability for a label change to cut a glued word on the test page")
    parser.add_argument("--keep_small", action="store_true",
                        help="keep fitted line items with fewer fields than any training line item")
    parser.add_argument("--benchmark", action="store_true",
                        help="compare appearance modes with all training pages, 1 page, and 1 page with 1 line item")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    documents = find_line_item_documents(args.dataset_dir, min_pages=2, unit=args.unit)
    print(f"{len(documents)} documents with line items on at least two pages")

    test_minimal_sample(args.dataset_dir, documents, rng)

    if args.benchmark:
        benchmark(args.dataset_dir, documents, rng, args.runs, glue=not args.no_glue, glue_min_prob=args.glue_min_prob,
                  drop_small=not args.keep_small)
        return

    totals = np.zeros(15, dtype=int)
    for _ in range(args.runs):
        totals += test_potentials(args.dataset_dir, documents, rng, args.train_pages, args.train_line_items,
                                  args.appearance, not args.no_glue, args.glue_min_prob, not args.keep_small)

    if args.runs > 1:
        print("total: " + format_scores(totals))


if __name__ == "__main__":
    main()