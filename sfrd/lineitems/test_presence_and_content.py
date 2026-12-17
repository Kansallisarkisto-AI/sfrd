# Tests of the presence penalties of fit_model() (fields expected once per page, e.g. the VRDU standard field line
# item) and of the content feature of the unary potential (blank form, new ink, ContentModel). Synthetic pages only.
#
#   python -m pytest sfrd/lineitems/test_presence_and_content.py

import numpy as np
import pytest

from . import optimization
from .inference import PreparedTraining, label_page_prepared
from .optimization import fit_model
from .potentials import (BACKGROUND_LABEL, ContentModel, blank_form, field_presence_penalties, fit_unary,
                         ink_mask, ink_threshold, new_ink_fraction, training_blank_form)

H, W = 200, 400


def blank_image():
    return np.full((H, W, 3), 255, np.uint8)


def ink(image, box, value=0):
    """Fill a relative x, y, w, h box with ink"""
    x, y, w, h = box
    image[int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)] = value
    return image


def as_box(xywh, label=BACKGROUND_LABEL):
    x, y, w, h = xywh
    return {"label": label, "x": x, "y": y, "w": w, "h": h}


PRINTED = [(0.05, 0.1, 0.15, 0.04), (0.05, 0.3, 0.15, 0.04), (0.05, 0.5, 0.15, 0.04), (0.55, 0.1, 0.15, 0.04)]


def form_page(written, label="field", landmarks=True):
    """A page of the form: printed labels (background, with landmarks) and written boxes (label, no landmarks)"""
    image = blank_image()
    for box in PRINTED:
        ink(image, box)
    for box in written:
        ink(image, box)
    boxes = [as_box(b) for b in PRINTED] + [as_box(b, label) for b in written]
    page = {"image": image, "boxes": boxes, "line_items": []}
    if landmarks:
        page["landmarks"] = np.array([[x + w * fx, y + h * fy] for x, y, w, h in PRINTED
                                      for fx in (0.25, 0.75) for fy in (0.25, 0.75)])
    return page


# --- blank form and new ink -----------------------------------------------------------------------------------------

def test_blank_form_keeps_print_and_drops_writing():
    pages = [form_page([(0.3, 0.1 + 0.2 * k, 0.1, 0.04)]) for k in range(3)]
    blank = blank_form([p["image"] for p in pages], grow=1)
    for x, y, w, h in PRINTED:
        assert (blank[int((y + h / 2) * H), int((x + w / 2) * W)]) == 0
    for k in range(3):  # every page's writing is light on the other pages
        assert blank[int((0.12 + 0.2 * k) * H), int(0.35 * W)] == 255
    # a single page is its own blank form (all its ink, writing included); no pages, no blank form
    single = blank_form([pages[0]["image"]], grow=1)
    np.testing.assert_array_equal(single == 0, pages[0]["image"][:, :, 0] == 0)
    assert blank_form([]) is None


def test_blank_form_vote():
    # 10 pages, a mark on k of them: template ink with a majority (more than half), or above ink_fraction
    centre = (int(0.45 * H), int(0.45 * W))
    for k, expected in [(5, 255), (6, 0)]:
        images = [ink(blank_image(), (0.4, 0.4, 0.1, 0.1)) if i < k else blank_image() for i in range(10)]
        assert blank_form(images, grow=1)[centre] == expected
    images = [ink(blank_image(), (0.4, 0.4, 0.1, 0.1)) if i < 6 else blank_image() for i in range(10)]
    assert blank_form(images, ink_fraction=0.7, grow=1)[centre] == 255


def test_blank_form_outvotes_outlier_pages():
    # 3 pages: one faded (no ink at all) and one misaligned by 20 pixels; the print of the other two still wins the
    # vote with the faded one, and the misaligned page does not add a shifted copy of the print
    good = [form_page([])["image"] for _ in range(2)]
    faded = blank_image()
    shifted = np.roll(form_page([])["image"], 20, axis=1)
    blank = blank_form(good + [faded, shifted], grow=5)
    x, y, w, h = PRINTED[0]
    assert blank[int((y + h / 2) * H), int((x + w / 2) * W)] == 0  # 3 of 4 pages (dilated) have the print
    assert blank[int((y + h / 2) * H), int((x + w) * W) + 15] == 255  # the shifted copy is only on 1 page
    # a minimum over the pages (ink on every page) would have lost the print to the faded page
    pages = good + [faded]
    assert blank_form(pages, ink_fraction=0.99, grow=5)[int((y + h / 2) * H), int((x + w / 2) * W)] == 255


def test_new_ink_fraction_and_misalignment():
    pages = [form_page([(0.3, 0.1 + 0.2 * k, 0.1, 0.04)]) for k in range(3)]
    blank = blank_form([p["image"] for p in pages])
    # the test page is shifted by 2 pixels: the grown blank form still explains its print
    test = np.roll(form_page([(0.3, 0.7, 0.1, 0.04)])["image"], 2, axis=1)
    boxes = [as_box(PRINTED[0]), as_box((0.3, 0.7, 0.1, 0.04)), as_box((0.8, 0.8, 0.1, 0.1))]
    fraction = new_ink_fraction(test, boxes, blank)
    # print, writing (the box is not shifted with the page: 38 of its 40 pixel columns are covered), no ink
    assert fraction[0] < 0.05 and fraction[1] == pytest.approx(38 / 40) and fraction[2] == 0


def test_new_ink_is_per_pixel_of_the_box():
    # one new ink pixel in a 10 x 10 pixel box is 1 / 100, not 1; half the box written is 0.5
    blank = np.full((H, W), 255, np.uint8)
    image = blank_image()
    image[50, 100] = 0
    image[100:105, 200:210] = 0
    boxes = [{"x": 100 / W, "y": 50 / H, "w": 10 / W, "h": 10 / H},
             {"x": 200 / W, "y": 100 / H, "w": 10 / W, "h": 10 / H}]
    np.testing.assert_allclose(new_ink_fraction(image, boxes, blank), [0.01, 0.5])
    # the same ink under template ink is not new
    np.testing.assert_allclose(new_ink_fraction(image, boxes, np.zeros((H, W), np.uint8)), [0, 0])


# --- content model ------------------------------------------------------------------------------------------------

def test_content_model_uses_new_ink():
    # no landmarks anywhere: the density cannot tell print from writing, the new ink can
    pages = [form_page([(0.3, 0.1 + 0.2 * k, 0.1, 0.04)]) for k in range(3)]
    for page in pages:
        page["landmarks"] = np.zeros((0, 2))
    model = ContentModel(pages, 1.0, blank_form([p["image"] for p in pages]))
    assert model.feature_names == ["density", "new_ink", "density_x_new_ink"]
    p = model.probability(np.vstack([model.inputs(page) for page in pages]))
    labels = np.array([box["label"] != BACKGROUND_LABEL for page in pages for box in page["boxes"]])
    assert p[labels].min() > 0.5 > p[~labels].max()
    assert model.summary()["coef"] is not None


def test_content_model_single_page_and_constant():
    page = form_page([(0.3, 0.1, 0.1, 0.04)])
    scale = 0.5 / (0.15 * 0.04)
    # the page alone is its own blank form: no new ink on it, the ink terms get no weight
    model = ContentModel([page], scale, None)
    assert model.feature_names == ["density", "new_ink", "density_x_new_ink"]
    assert model.inputs(page).shape == (len(page["boxes"]), 3) and not model.inputs(page)[:, 1].any()
    assert model.summary()["coef"][1] == pytest.approx(0) and model.summary()["coef"][2] == pytest.approx(0)
    p = model.probability(model.inputs(page))
    assert p[-1] > 0.5 > p[:-1].max()
    only_background = form_page([], label=BACKGROUND_LABEL)
    constant = ContentModel([only_background], 1.0, None)
    assert constant.summary()["constant"] == 0.0
    assert constant.probability(np.zeros((3, 1))).tolist() == [0.0, 0.0, 0.0]


def test_unary_content_feature_finds_moved_writing():
    # training: the field is written right of the printed label at (0.05, 0.3); on the test page it is written just
    # under the label, where geometry alone says background (the label is the nearest training box)
    train = [form_page([(0.3, 0.3 + 0.01 * k, 0.1, 0.04)]) for k in range(3)]
    moved = (0.06, 0.36, 0.12, 0.04)
    test_page = form_page([moved])
    test = {"image": test_page["image"], "boxes": [as_box(moved)],
            "landmarks": test_page["landmarks"]}
    without = fit_unary(train, k=3, appearance="none", weights={"landmarks": 0})
    U, labels = without(test)
    assert labels[U[0].argmax()] == BACKGROUND_LABEL
    model = fit_unary(train, k=3, appearance="none")
    assert model.use_landmarks and model.content.blank is not None
    U, labels = model(test)
    assert labels[U[0].argmax()] == "field"
    assert model.training_table()["content_model"]["inputs"][1] == "new_ink"
    assert model.content_probability(test)[0] > 0.5


def test_unary_content_needs_test_landmarks():
    train = [form_page([(0.3, 0.3, 0.1, 0.04)]) for _ in range(2)]
    model = fit_unary(train, appearance="none")
    with pytest.raises(ValueError, match="landmarks"):
        model({"image": blank_image(), "boxes": [as_box((0.3, 0.3, 0.1, 0.04))]})


# --- presence penalties ---------------------------------------------------------------------------------------------

def chain_problem():
    """
    Fields A -> B -> C of a once-per-page line item. Boxes 0 and 1 are two tokens of A (they favour A), the other
    boxes are background; nothing fits B or C.
    """
    labels = ["A", "B", "C", BACKGROUND_LABEL]
    n = 6
    U = np.full((n, 4), np.log(0.001))
    U[:, 3] = np.log(0.997)
    U[0:2, 0], U[0:2, 3] = np.log(0.85), np.log(0.05)
    P = {pair: np.full((n, n), -10.0, np.float32) for pair in
         [("A", "A"), ("A", "B"), ("A", "C"), ("B", "B"), ("B", "C"), ("C", "C")]}
    P[("A", "A")][0, 1] = 2.0
    return (U, labels), P


def test_presence_keeps_a_lone_field():
    unary, P = chain_problem()
    # chain costs: the chain of A pays for the missing B and C (2 * 5), more than A gains, so all background
    labels, items, value = fit_model(unary, P, skip_penalty=5.0)
    assert labels[:2] == [BACKGROUND_LABEL] * 2 and items == []
    # presence: A is kept, and B and C pay their own absence
    presence = {"A": 5.0, "B": 5.0, "C": 5.0}
    labels, items, value = fit_model(unary, P, skip_penalty=5.0, presence_penalty=presence)
    assert labels[:2] == ["A", "A"] and items == [[0, 1]]
    U = unary[0]
    expected = U[:2, 0].sum() + U[2:, 3].sum() + 0.1 * 2.0 - 10.0  # unary + pairwise - missing B and C
    assert value == pytest.approx(expected, abs=1e-6)


def test_presence_reward_can_buy_a_weak_field():
    # the presence penalty is weighed against the unary evidence: when it is larger than the unary loss of labeling
    # two background units B -> C (here 2 * log(0.85 / 0.05) + pairwise), the solver labels them to avoid it
    unary, P = chain_problem()
    U = unary[0].copy()
    U[2:, :3], U[2:, 3] = np.log(0.05), np.log(0.85)
    P[("B", "C")][2, 5] = 0.0
    labels, _, _ = fit_model((U, unary[1]), P, presence_penalty={"A": 5.0, "B": 5.0, "C": 5.0})
    assert labels[2] == "B" and labels[5] == "C"
    labels, _, _ = fit_model((U, unary[1]), P, presence_penalty={"A": 5.0, "B": 2.0, "C": 2.0})
    assert labels[2] == labels[5] == BACKGROUND_LABEL


def test_presence_charges_missing_fields_without_any_item():
    unary, P = chain_problem()
    U = unary[0].copy()
    U[0:2, 0], U[0:2, 3] = np.log(0.05), np.log(0.85)  # nothing fits A either
    labels, items, value = fit_model((U, unary[1]), P, presence_penalty={"A": 1.0, "B": 2.0, "C": 3.0})
    assert set(labels) == {BACKGROUND_LABEL} and items == []
    assert value == pytest.approx(U[:, 3].sum() - 6.0, abs=1e-6)
    # unknown labels are ignored, negative penalties are refused
    fit_model((U, unary[1]), P, presence_penalty={"Z": 1.0})
    with pytest.raises(ValueError):
        fit_model((U, unary[1]), P, presence_penalty={"A": -1.0})


def test_chain_penalties():
    assert optimization.chain_penalties({"a": 1.0, "b": 2.0}, {"b": 5.0}) == {"a": 1.0, "b": 0.0}
    assert optimization.chain_penalties({"a": 1.0}, None) == {"a": 1.0}


@pytest.mark.parametrize("seed", range(8))
def test_pruning_keeps_the_optimum_with_presence(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    labels = ["A", "B", "C", "D", BACKGROUND_LABEL]  # D: a field outside line items
    n = 9
    U = np.log(rng.dirichlet(np.ones(len(labels)) * 0.5, n))
    pairs = [("A", "A"), ("A", "B"), ("A", "C"), ("B", "B"), ("B", "C"), ("C", "C")]
    P = {pair: rng.normal(0, 4, (n, n)).astype(np.float32) for pair in pairs}
    presence = dict(zip(["A", "B", "C"], rng.uniform(0, 6, 3)))
    kwargs = {"skip_penalty": dict(zip(["A", "B", "C"], rng.uniform(0, 6, 3))), "presence_penalty": presence,
              "pairwise_weight": 1.0}
    _, _, pruned = fit_model((U, labels), P, **kwargs)
    monkeypatch.setattr(optimization, "prune_dominated_edges", lambda edges, *args, **kw: edges)
    _, _, full = fit_model((U, labels), P, **kwargs)
    assert pruned == pytest.approx(full, abs=1e-4)


def test_field_presence_penalties():
    pages = [{"boxes": [as_box(PRINTED[0], "A"), as_box(PRINTED[1], "B")]},
             {"boxes": [as_box(PRINTED[0], "A")]},
             {"boxes": [as_box(PRINTED[0], BACKGROUND_LABEL)]}]
    penalties = field_presence_penalties(pages, {"A", "B", "C"}, skip_penalty=4.0, prior_weight=1.0)
    assert penalties == pytest.approx({"A": 4.0 * 3 / 4, "B": 4.0 * 2 / 4})  # C is on no page
    assert field_presence_penalties(pages, {"A", "B"}, 4.0, per_field=False) == {"A": 4.0, "B": 4.0}
    assert field_presence_penalties(pages, {"A"}, 4.0, prior_weight=0) == pytest.approx({"A": 4.0 * 2 / 3})


def test_prepared_training_presence_and_shared_blank():
    pages = []
    for k in range(3):
        page = form_page([(0.3, 0.3, 0.06, 0.04), (0.37, 0.3, 0.06, 0.04), (0.6, 0.5, 0.1, 0.04)])
        for box, label in zip(page["boxes"][-3:], ["A", "A", "B"]):
            box["label"] = label
            box["segments"] = []
        page["line_items"] = [page["boxes"][-3:]]
        pages.append(page)
    prepared = PreparedTraining(pages, glue=True, skip_penalty=5.0, per_field_skip=True, presence_labels={"A", "B"},
                                appearance="none")
    assert prepared.presence_penalty == pytest.approx({"A": 5.0, "B": 5.0})
    assert prepared.unit_unary.content.blank is prepared.token_unary.content.blank is not None
    assert PreparedTraining(pages, glue=False, appearance="none").presence_penalty is None
    test = form_page([(0.3, 0.3, 0.06, 0.04), (0.37, 0.3, 0.06, 0.04)])  # only A is written
    test = {"image": test["image"], "landmarks": test["landmarks"],
            "boxes": [{**as_box((b["x"], b["y"], b["w"], b["h"])), "segments": [], "glued": False}
                      for b in test["boxes"]]}
    for box in test["boxes"]:
        del box["label"]
    result = label_page_prepared(test, prepared, drop_small=False)
    assert result["labels"][-2:] == ["A", "A"]


# --- per image ink threshold ----------------------------------------------------------------------------------------

def scan(page_image, paper, ink_level):
    """A page image as if scanned with other tones: white -> paper, black -> ink_level"""
    gray = page_image[:, :, 0].astype(np.float64) / 255
    out = (ink_level + gray * (paper - ink_level)).astype(np.uint8)
    return np.dstack([out] * 3)


def test_ink_threshold_follows_the_scan():
    page = form_page([(0.3, 0.3, 0.1, 0.04)])["image"]
    for paper, ink_level in [(255, 0), (190, 120), (235, 170)]:  # clean, dark scan, faint ink on light paper
        image = scan(page, paper, ink_level)
        t = ink_threshold(image[:, :, 0])
        assert ink_level <= t < paper
        np.testing.assert_array_equal(ink_mask(image), page[:, :, 0] == 0)
    # a blank page has no ink, a number is a fixed threshold, other strings are refused
    assert not ink_mask(np.full((50, 50), 240, np.uint8)).any()
    assert ink_threshold(np.zeros((5, 5), np.uint8), 100) == 100
    with pytest.raises(ValueError):
        ink_threshold(np.zeros((5, 5), np.uint8), "mean")


def test_new_ink_with_differently_exposed_pages():
    # the training pages and the test page are scanned with different tones; a fixed threshold of 128 sees no ink on
    # the faint scans (ink at 170 and 175)
    tones = [(255, 0), (200, 110), (240, 170)]
    pages = [scan(form_page([(0.3, 0.1 + 0.2 * k, 0.1, 0.04)])["image"], *tone) for k, tone in enumerate(tones)]
    blank = blank_form(pages)
    test = scan(form_page([(0.3, 0.7, 0.1, 0.04)])["image"], 245, 175)
    fraction = new_ink_fraction(test, [as_box(PRINTED[0]), as_box((0.3, 0.7, 0.1, 0.04))], blank)
    assert fraction[0] < 0.05 and fraction[1] > 0.95
    fixed = new_ink_fraction(test, [as_box((0.3, 0.7, 0.1, 0.04))], blank_form(pages, threshold=128), threshold=128)
    assert fixed[0] == 0  # the faint writing is not ink at a fixed 128


# --- blank form with unlabeled pages --------------------------------------------------------------------------------

def test_single_training_page_with_unlabeled_pages():
    # one annotated page plus unlabeled pages of the template (e.g. aligned test pages) in the blank form: the
    # annotated page's own writing is new ink, so the regression learns from it, even without any landmarks
    page = form_page([(0.3, 0.3, 0.1, 0.04)])
    page["landmarks"] = np.zeros((0, 2))
    others = [form_page([(0.3, 0.5 + 0.1 * k, 0.1, 0.04)])["image"] for k in range(3)]
    blank = training_blank_form([page], extra_images=others)
    inputs_with = ContentModel([page], 1.0, blank).inputs(page)
    assert inputs_with[-1, 1] > 0.95 and inputs_with[:-1, 1].max() < 0.05
    model = ContentModel([page], 1.0, blank)
    p = model.probability(model.inputs(page))
    assert p[-1] > 0.5 > p[:-1].max()
    assert model.summary()["coef"][1] > 0


def test_prepared_training_blank_images():
    pages = [form_page([(0.3, 0.3, 0.1, 0.04)])]
    others = [form_page([(0.3, 0.5, 0.1, 0.04)])["image"], form_page([(0.3, 0.7, 0.1, 0.04)])["image"]]
    prepared = PreparedTraining(pages, glue=False, appearance="none", blank_images=others)
    blank = prepared.unit_unary.content.blank
    np.testing.assert_array_equal(blank, training_blank_form(pages, extra_images=others))
    assert blank[int(0.32 * H), int(0.35 * W)] == 255  # the training page's writing is not template ink


def test_annotator_blank_test_images(monkeypatch):
    vrdu = pytest.importorskip("sfrd.vrdu_benchmark")
    ann = vrdu.Annotator.__new__(vrdu.Annotator)  # only the test image lookup, no dataset
    ann.test_alignment = {("a", 0): {"root": "R", "result": None}, ("b", 0): {"root": "R", "result": None},
                          ("c", 0): {"root": "S", "result": None}}
    inliers = {("a", 0): 10, ("b", 0): 30, ("c", 0): 50}

    class Frame:  # identity frame (the page images are already in the root frame)
        def __init__(self, result):
            pass

        def warp_image(self, image, shape):
            return image

    monkeypatch.setattr(vrdu, "RootFrame", Frame)
    for key, value in ann.test_alignment.items():
        value["result"] = {"inlier_count": inliers[key]}
    ann.image = lambda key: np.full((4, 4, 3), inliers[key], np.uint8)
    images = ann.blank_test_images("R", (4, 4, 3))
    assert [int(image[0, 0, 0]) for image in images] == [30, 10]  # the root's test pages, most inliers first
    assert len(ann.blank_test_images("R", (4, 4, 3), max_pages=1)) == 1
    assert ann.blank_test_images("T", (4, 4, 3)) == []
