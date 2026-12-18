import numpy as np
from sklearn.neighbors import NearestNeighbors

from sfrd.lineitems.potentials import BACKGROUND_LABEL, InkCrossing, fit_unary

H = W = 400


def _page_with_line(h=H, w=W, width=4):
    """white page with a horizontal ruled line at y = 0.5"""
    image = np.full((h, w, 3), 255, np.uint8)
    image[h // 2 - width // 2:h // 2 + width - width // 2, :] = 0
    return image


def _blank(image):
    return np.where(image[..., 0] == 0, 0, 255).astype(np.uint8)


def test_white_paper_costs_nothing():
    ink = InkCrossing(np.full((H, W), 255, np.uint8))
    cost, _ = ink.costs([[0.1, 0.1]], [[0.9, 0.8], [0.1, 0.1]])
    np.testing.assert_allclose(cost, 0)


def test_crossing_a_line_costs_its_width():
    ink = InkCrossing(_blank(_page_with_line(width=4)), thickness=0.01)
    cost, _ = ink.costs([[0.5, 0.4]], [[0.5, 0.6], [0.8, 0.4], [0.2, 0.7]])
    # across the line: about its width (4 px of 400), on the same side: nothing, wherever the corner is
    assert abs(cost[0, 0] - 4 / W) < 1 / W
    assert cost[0, 1] == 0
    assert abs(cost[0, 2] - 4 / W) < 1 / W


def test_cheaper_l_shape_is_used():
    # a vertical wall at x = 0.5 that stops at y = 0.5: from (0.3, 0.2) to (0.7, 0.8) the path that goes down first and
    # then right passes under the wall, the one that goes right first crosses it
    image = np.full((H, W), 255, np.uint8)
    image[:H // 2, W // 2 - 2:W // 2 + 2] = 0
    ink = InkCrossing(image, thickness=0.01)
    cost, horizontal_first = ink.costs([[0.3, 0.2]], [[0.7, 0.8]])
    assert cost[0, 0] == 0 and not horizontal_first[0, 0]
    path = ink.paths([[0.3, 0.2]], [[0.7, 0.8]], horizontal_first[0])
    np.testing.assert_allclose(path[0], [[0.3, 0.2], [0.3, 0.8], [0.7, 0.8]], atol=1e-6)
    # the reverse direction is the same path backwards
    back, back_hf = ink.costs([[0.7, 0.8]], [[0.3, 0.2]])
    assert back[0, 0] == 0 and back_hf[0, 0]


def test_costs_are_symmetric():
    rng = np.random.default_rng(0)
    image = np.where(rng.random((H, W)) < 0.05, 0, 255).astype(np.uint8)
    ink = InkCrossing(image)
    pts = rng.random((20, 2))
    cost, _ = ink.costs(pts, pts)
    np.testing.assert_allclose(cost, cost.T, atol=1e-9)
    assert np.all(np.diag(cost) >= 0)


def _box(label, cx, cy, w=0.04, h=0.02):
    return {"label": label, "x": cx - w / 2, "y": cy - h / 2, "w": w, "h": h}


def _training():
    # the field value is far right in its cell (above the line), a background token is just below the line
    return [{"image": _page_with_line(),
             "boxes": [_box("field", 0.85, 0.45), _box(BACKGROUND_LABEL, 0.5, 0.56),
                       _box(BACKGROUND_LABEL, 0.1, 0.9)]}]


def test_ink_separates_cells():
    test = {"image": _page_with_line(), "boxes": [_box(None, 0.5, 0.45)]}
    without = fit_unary(_training(), k=1, weights={"ink": 0}).explain(test)
    with_ink = fit_unary(_training(), k=1, weights={"ink": 50.0}).explain(test)
    assert without["neighbours"][0, 0] == 1  # the background token across the line is nearest by position
    assert with_ink["neighbours"][0, 0] == 0  # the field in the same cell is nearest with the ink term
    assert with_ink["labels"][int(np.argmax(with_ink["U"][0]))] == "field"


def test_without_ink_is_manhattan():
    model = fit_unary(_training(), k=2, weights={"ink": 0})
    assert not model.use_ink
    test = {"image": _page_with_line(), "boxes": [_box(None, 0.3, 0.3), _box(None, 0.7, 0.8)]}
    details = model.explain(test)
    assert details["ink_costs"] is None and details["ink_paths"] is None
    ref = NearestNeighbors(n_neighbors=2, metric="manhattan").fit(model.train_feats)
    dist, nb = ref.kneighbors(details["features"])
    np.testing.assert_array_equal(details["neighbours"], nb)
    np.testing.assert_allclose(details["distances"], dist)


def test_ink_adds_to_manhattan_and_has_paths():
    w = 20.0
    model = fit_unary(_training(), k=3, weights={"ink": w})
    test = {"image": _page_with_line(), "boxes": [_box(None, 0.3, 0.3), _box(None, 0.6, 0.7)]}
    details = model.explain(test)
    assert details["ink_paths"].shape == (2, 3, 3, 2)
    for i, c in enumerate([[0.3, 0.3], [0.6, 0.7]]):
        nb = details["neighbours"][i]
        manhattan = np.abs(details["features"][i] - model.train_feats[nb]).sum(axis=1)
        np.testing.assert_allclose(details["distances"][i], manhattan + w * details["ink_costs"][i])
        for j, path in zip(nb, details["ink_paths"][i]):
            np.testing.assert_allclose(path[0], c, atol=1e-6)
            np.testing.assert_allclose(path[-1], model.train_centroids[j], atol=1e-6)
    assert model(test)[0].shape == (2, len(model.labels))


def test_ink_inside_the_boxes_is_not_counted():
    # two printed words (ink blocks) on one row with paper between them: the path between their centroids runs over
    # both words, but only the paper between the boxes counts; a ruled line between them still counts
    image = np.full((H, W), 255, np.uint8)
    image[190:210, 40:120] = 0  # word a: x 0.1..0.3
    image[190:210, 280:360] = 0  # word b: x 0.7..0.9
    ink = InkCrossing(image, thickness=0.01)
    a, b = [[0.2, 0.5]], [[0.8, 0.5]]
    box_a, box_b = [[0.1, 0.475, 0.2, 0.05]], [[0.7, 0.475, 0.2, 0.05]]
    without_boxes, _ = ink.costs(a, b)
    with_boxes, _ = ink.costs(a, b, box_a, box_b)
    assert abs(without_boxes[0, 0] - 80 / W) < 2 / W  # half of each word
    assert with_boxes[0, 0] < 1 / W
    image[:, 199:203] = 0  # a vertical ruled line at x = 0.5
    ink = InkCrossing(image, thickness=0.01)
    with_line, _ = ink.costs(a, b, box_a, box_b)
    assert abs(with_line[0, 0] - 4 / W) < 1.5 / W
    # overlapping boxes: the overlap is not removed twice (the cost stays >= 0 and equals the outside part)
    same, _ = ink.costs(a, a, box_a, box_a)
    assert same[0, 0] == 0
