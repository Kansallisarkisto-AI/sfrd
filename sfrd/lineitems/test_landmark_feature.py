# Tests of the landmark feature of the unary potential (count_points_in_boxes(), landmark_counts(), landmark_density(),
# UnaryModel
# with "landmarks") and of its plumbing helpers in the VRDU benchmark. No alignment or end-to-end runs.
#
#   python -m pytest sfrd/lineitems/test_landmark_feature.py      or      python -m sfrd.lineitems.test_landmark_feature
# (the latter also prints a timing of count_points_in_boxes() against brute force)

import time

import numpy as np
import pytest

from . import potentials
from .potentials import BACKGROUND_LABEL, count_points_in_boxes, fit_unary, landmark_counts, landmark_density


def brute_force(points, boxes):
    points, boxes = np.asarray(points, float).reshape(-1, 2), np.asarray(boxes, float).reshape(-1, 4)
    px, py = points[:, 0][None, :], points[:, 1][None, :]
    x, y, w, h = (boxes[:, k][:, None] for k in range(4))
    return ((px >= x) & (px <= x + w) & (py >= y) & (py <= y + h)).sum(axis=1)


def random_boxes(rng, n, wide=True):
    w = rng.uniform(0.005, 0.06, n) if wide else rng.uniform(0.001, 0.01, n)
    h = rng.uniform(0.003, 0.015, n) if wide else rng.uniform(0.01, 0.08, n)
    return np.stack([rng.uniform(-0.05, 1, n), rng.uniform(-0.05, 1, n), w, h], axis=1)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("wide", [True, False])  # both choices of the sorted axis
def test_count_matches_brute_force(seed, wide):
    rng = np.random.default_rng(seed)
    points = rng.uniform(0, 1, (rng.integers(1, 3000), 2))
    points[:50] = np.round(points[:50], 2)  # repeated coordinates and points on box borders
    boxes = random_boxes(rng, rng.integers(1, 800), wide)
    boxes[:20, :2] = np.round(boxes[:20, :2], 2)
    np.testing.assert_array_equal(count_points_in_boxes(points, boxes), brute_force(points, boxes))


def test_borders_included_and_degenerate_boxes():
    points = [[0.1, 0.1], [0.2, 0.2], [0.2, 0.1], [0.5, 0.5]]
    boxes = [[0.1, 0.1, 0.1, 0.1],   # all four corners / edges -> the 3 points on it
             [0.5, 0.5, 0.0, 0.0],   # zero size box on a point
             [0.6, 0.6, 0.1, 0.1],   # empty
             [0.3, 0.3, -0.1, 0.1]]  # negative width: nothing
    np.testing.assert_array_equal(count_points_in_boxes(points, boxes), [3, 1, 0, 0])


def test_empty_inputs():
    assert count_points_in_boxes(np.zeros((0, 2)), [[0, 0, 1, 1]]).tolist() == [0]
    assert count_points_in_boxes([[0.5, 0.5]], np.zeros((0, 4))).shape == (0,)


def test_chunking(monkeypatch):
    # large boxes with many candidates each, processed in small chunks (including a single box above the limit)
    monkeypatch.setattr(potentials, "_MAX_CANDIDATES", 37)
    rng = np.random.default_rng(7)
    points = rng.uniform(0, 1, (500, 2))
    boxes = np.concatenate([[[0, 0, 1, 1]], np.stack([rng.uniform(0, 0.5, 200), rng.uniform(0, 0.5, 200),
                                                      rng.uniform(0.1, 0.5, 200), rng.uniform(0.1, 0.5, 200)], 1)])
    np.testing.assert_array_equal(count_points_in_boxes(points, boxes), brute_force(points, boxes))


def test_landmark_counts():
    ann = {"boxes": [{"x": 0, "y": 0, "w": 0.5, "h": 0.5}, {"x": 0.6, "y": 0.6, "w": 0.1, "h": 0.1}],
           "landmarks": np.array([[0.1, 0.1], [0.2, 0.3], [0.9, 0.9]])}
    assert landmark_counts(ann).tolist() == [2, 0]
    assert landmark_counts({"boxes": ann["boxes"]}) is None


def test_landmark_density():
    # counts divided by the box area; a zero size box uses MIN_LANDMARK_AREA
    ann = {"boxes": [{"x": 0, "y": 0, "w": 0.5, "h": 0.5}, {"x": 0.6, "y": 0.6, "w": 0.1, "h": 0.1},
                     {"x": 0.9, "y": 0.9, "w": 0, "h": 0}],
           "landmarks": np.array([[0.1, 0.1], [0.2, 0.3], [0.65, 0.65], [0.9, 0.9]])}
    np.testing.assert_allclose(landmark_density(ann), [2 / 0.25, 1 / 0.01, 1 / potentials.MIN_LANDMARK_AREA])
    assert landmark_density({"boxes": ann["boxes"]}) is None
    # a box twice as large with the same landmarks per area has the same density
    big = {"boxes": [{"x": 0, "y": 0, "w": 0.2, "h": 0.1}, {"x": 0, "y": 0, "w": 0.4, "h": 0.1}],
           "landmarks": np.array([[0.1, 0.05], [0.3, 0.05]])}
    np.testing.assert_allclose(landmark_density(big), [50, 50])


# --- UnaryModel ---------------------------------------------------------------------------------------------------

def _page(boxes, landmarks=True):
    """Page with two kinds of boxes at the same place: background on top of landmarks, fields without"""
    page = {"image": np.full((200, 200, 3), 255, np.uint8), "boxes": boxes, "line_items": []}
    if landmarks:
        # 4 landmarks inside every background box, none inside the field boxes
        page["landmarks"] = np.array([[b["x"] + b["w"] * fx, b["y"] + b["h"] * fy]
                                      for b in boxes if b["label"] == BACKGROUND_LABEL
                                      for fx in (0.2, 0.8) for fy in (0.2, 0.8)])
    return page


def _training(landmarks=True):
    rng = np.random.default_rng(0)
    pages = []
    for _ in range(3):
        boxes = []
        for i in range(10):
            # background and field boxes are mixed over the same area, so geometry does not separate them
            x, y = rng.uniform(0.1, 0.8, 2)
            boxes.append({"label": BACKGROUND_LABEL if i % 2 else "field", "x": x, "y": y, "w": 0.05, "h": 0.02})
        pages.append(_page(boxes, landmarks))
    return pages


NO_GEOMETRY = {"x0": 0, "y0": 0, "x1": 0, "y1": 0, "w": 0, "h": 0}


def test_unary_uses_landmark_feature():
    model = fit_unary(_training(), k=3, appearance="none", weights={**NO_GEOMETRY, "landmarks": 1.0},
                      label_balance=0)
    assert model.use_landmarks
    # 95th percentile of the training densities: 0, or 4 landmarks / (0.05 * 0.02) area
    assert model.landmark_scale == pytest.approx(4000.0)
    test = {"image": np.full((200, 200, 3), 255, np.uint8),
            "boxes": [{"x": 0.3, "y": 0.3, "w": 0.05, "h": 0.02}, {"x": 0.6, "y": 0.6, "w": 0.05, "h": 0.02}],
            "landmarks": np.array([[0.31, 0.31], [0.32, 0.31], [0.33, 0.315], [0.34, 0.31], [0.345, 0.31]])}
    U, labels = model(test)
    best = [labels[a] for a in U.argmax(axis=1)]
    assert best == [BACKGROUND_LABEL, "field"]  # 5 landmarks (density 5000, clipped to 1) vs none

    # the feature is a column of the k-NN features in 0..weight: P(not background) of the content model, which
    # falls with the landmark density (blank pages: no new ink anywhere)
    assert model.content.feature_names == ["density", "new_ink", "density_x_new_ink"]
    p = model.content.probability(np.array([[0, 0, 0], [0.5, 0, 0], [1, 0, 0]], dtype=float))
    assert p[0] > 0.5 > p[2] and p[0] > p[1] > p[2]
    feats = model._content_feature(np.array([[0, 0, 0], [1, 0, 0]], dtype=float)).ravel()
    np.testing.assert_allclose(feats, p[[0, 2]] * model.weights["landmarks"])


def test_unary_landmark_scale_fallback():
    # fewer than 5% of the training boxes have landmarks: the 95th percentile is 0, the max density is used
    pages = _training(landmarks=False)
    for page in pages:
        page["landmarks"] = np.zeros((0, 2))
    b = pages[0]["boxes"][1]
    pages[0]["landmarks"] = np.array([[b["x"] + 0.01, b["y"] + 0.01]])
    model = fit_unary(pages, appearance="none", weights={"landmarks": 1.0})
    assert model.landmark_scale == pytest.approx(1 / (0.05 * 0.02))
    # no landmark anywhere: scale 1 (all features 0)
    for page in pages:
        page["landmarks"] = np.zeros((0, 2))
    assert fit_unary(pages, appearance="none", weights={"landmarks": 1.0}).landmark_scale == 1.0


def test_unary_landmark_feature_off():
    weights = {**NO_GEOMETRY, "landmarks": 1.0}
    test = {"image": np.full((200, 200, 3), 255, np.uint8), "boxes": [{"x": 0.3, "y": 0.3, "w": 0.05, "h": 0.02}]}
    # training pages without landmarks: off, and test pages need none
    model = fit_unary(_training(landmarks=False), appearance="none", weights=weights)
    assert not model.use_landmarks
    model(test)
    # weight 0: off
    model = fit_unary(_training(), appearance="none", weights={"landmarks": 0})
    assert not model.use_landmarks
    model(test)
    # used in training, missing on the test page: error rather than counts of 0
    model = fit_unary(_training(), appearance="none", weights=weights)
    with pytest.raises(ValueError, match="landmarks"):
        model(test)


def test_unary_landmarks_survive_gluing():
    # glue_training_page / glue_test_annotation keep the annotation keys, so the glued units get the feature too
    from .preprocessing import glue_test_annotation, glue_training_page
    page = _training()[0]
    assert glue_training_page(page)["landmarks"] is page["landmarks"]
    test = {"image": page["image"], "boxes": [{"x": 0.3, "y": 0.3, "w": 0.05, "h": 0.02, "glued": False}],
            "landmarks": page["landmarks"]}
    model = fit_unary(_training(), appearance="none")
    glued = glue_test_annotation(test, None, unary=lambda a, _: model(a))
    assert glued["landmarks"] is page["landmarks"]


# --- VRDU benchmark plumbing --------------------------------------------------------------------------------------

def test_keep_most_landmarks_and_annotator_lookup():
    vrdu = pytest.importorskip("sfrd.vrdu_benchmark")
    landmarks = {}
    node_of_path = {"/r/a.png": ("a", 0), "/r/b.png": ("b", 0)}
    vrdu._keep_most_landmarks(landmarks, node_of_path, {"/r/a.png": np.zeros((5, 2)), "/r/b.png": np.zeros((2, 2))})
    vrdu._keep_most_landmarks(landmarks, node_of_path, {"/r/a.png": np.zeros((3, 2)), "/r/b.png": np.zeros((9, 2))})
    assert {k: len(v) for k, v in landmarks.items()} == {("a", 0): 5, ("b", 0): 9}

    ann = vrdu.Annotator.__new__(vrdu.Annotator)  # only the landmark lookup, no dataset
    ann.landmarks = landmarks
    assert ann._landmarks_of(("a", 0))["landmarks"].shape == (5, 2)
    assert ann._landmarks_of(("c", 0)) == {}


# --- timing -------------------------------------------------------------------------------------------------------

def benchmark(n_boxes=5000, n_points=20000, repeats=5):
    rng = np.random.default_rng(0)
    points, boxes = rng.uniform(0, 1, (n_points, 2)), random_boxes(rng, n_boxes)
    count_points_in_boxes(points, boxes)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fast = count_points_in_boxes(points, boxes)
    t_fast = (time.perf_counter() - t0) / repeats
    t0 = time.perf_counter()
    slow = brute_force(points, boxes)
    t_slow = time.perf_counter() - t0
    assert np.array_equal(fast, slow)
    print(f"{n_boxes} boxes x {n_points} points: count_points_in_boxes {t_fast * 1e3:.2f} ms, "
          f"brute force {t_slow * 1e3:.1f} ms ({t_slow / t_fast:.0f}x)")


if __name__ == "__main__":
    import sys
    benchmark(500, 3000)
    benchmark()
    sys.exit(pytest.main([__file__, "-q"]))
