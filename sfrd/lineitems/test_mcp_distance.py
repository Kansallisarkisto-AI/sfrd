import numpy as np
from sklearn.neighbors import NearestNeighbors

from sfrd.lineitems.potentials import BACKGROUND_LABEL, fit_unary, mcp_cost_image, mcp_distances

H = W = 400
SIDE = 128  # small cost images, so that the tests are fast


def _page_with_line(h=H, w=W):
    """white page with a horizontal ruled line at y = 0.5"""
    image = np.full((h, w, 3), 255, np.uint8)
    image[h // 2 - 2:h // 2 + 2, :] = 0
    return image


def _blank(image):
    return np.where(image[..., 0] == 0, 0, 255).astype(np.uint8)


def test_cost_image_keeps_aspect_ratio():
    assert mcp_cost_image(np.full((400, 200), 255, np.uint8), max_side=SIDE).shape == (128, 64)
    assert mcp_cost_image(np.full((200, 400), 255, np.uint8), max_side=SIDE).shape == (64, 128)


def test_white_paper_is_about_euclidean():
    cost = mcp_cost_image(np.full((H, W), 255, np.uint8), max_side=SIDE)
    d = mcp_distances(cost, [0.2, 0.2], [[0.6, 0.5]])[0]
    assert abs(d - np.hypot(0.4, 0.3)) < 0.03


def test_white_paper_is_relative_to_the_longer_side():
    # a page twice as tall as wide: a vertical move of 0.5 of the height is 0.5 of the longer side, a horizontal move
    # of 0.5 of the width is 0.25 of it
    cost = mcp_cost_image(np.full((400, 200), 255, np.uint8), max_side=SIDE)
    down, right = mcp_distances(cost, [0.25, 0.25], [[0.25, 0.75], [0.75, 0.25]])
    assert abs(down - 0.5) < 0.03 and abs(right - 0.25) < 0.03


def test_crossing_ink_is_expensive():
    cost = mcp_cost_image(_blank(_page_with_line()), max_side=SIDE)
    same_side, across = mcp_distances(cost, [0.5, 0.45], [[0.7, 0.45], [0.5, 0.55]])
    assert across > same_side + 0.1  # 0.1 away across the line vs 0.2 away on the same side


def _box(label, cx, cy, w=0.04, h=0.02):
    return {"label": label, "x": cx - w / 2, "y": cy - h / 2, "w": w, "h": h}


def _training():
    # the field value is far right in its cell (above the line), a background token is just below the line
    return [{"image": _page_with_line(),
             "boxes": [_box("field", 0.85, 0.45), _box(BACKGROUND_LABEL, 0.5, 0.56),
                       _box(BACKGROUND_LABEL, 0.1, 0.9)]}]


def test_mcp_separates_cells():
    test = {"image": _page_with_line(), "boxes": [_box(None, 0.5, 0.45)]}
    without = fit_unary(_training(), k=1, weights={"mcp": 0}).explain(test)
    with_mcp = fit_unary(_training(), k=1, weights={"mcp": 1.0}, mcp_max_side=SIDE).explain(test)
    assert without["neighbours"][0, 0] == 1  # the background token across the line is nearest by position
    assert with_mcp["neighbours"][0, 0] == 0  # the field in the same cell is nearest with the mcp term
    assert with_mcp["labels"][int(np.argmax(with_mcp["U"][0]))] == "field"


def test_without_mcp_is_manhattan():
    model = fit_unary(_training(), k=2, weights={"mcp": 0})
    assert not model.use_mcp
    test = {"image": _page_with_line(), "boxes": [_box(None, 0.3, 0.3), _box(None, 0.7, 0.8)]}
    details = model.explain(test)
    assert details["mcp_distances"] is None and details["mcp_paths"] is None
    ref = NearestNeighbors(n_neighbors=2, metric="manhattan").fit(model.train_feats)
    dist, nb = ref.kneighbors(details["features"])
    np.testing.assert_array_equal(details["neighbours"], nb)
    np.testing.assert_allclose(details["distances"], dist)


def test_mcp_adds_to_manhattan_and_has_paths():
    w = 0.5
    model = fit_unary(_training(), k=3, weights={"mcp": w}, mcp_max_side=SIDE)
    test = {"image": _page_with_line(), "boxes": [_box(None, 0.3, 0.3), _box(None, 0.3, 0.3)]}  # one shared pixel
    details = model.explain(test)
    for i in range(2):
        nb = details["neighbours"][i]
        manhattan = np.abs(details["features"][i] - model.train_feats[nb]).sum(axis=1)
        np.testing.assert_allclose(details["distances"][i], manhattan + w * details["mcp_distances"][i])
        assert np.all(np.diff(details["distances"][i]) >= 0)
        paths = details["mcp_paths"][i]
        assert len(paths) == 3
        for j, path in zip(nb, paths):
            b = model.train_boxes[j]
            np.testing.assert_allclose(path[0], [0.3, 0.3], atol=2 / SIDE)
            np.testing.assert_allclose(path[-1], [b["x"] + b["w"] / 2, b["y"] + b["h"] / 2], atol=2 / SIDE)
    assert model(test)[0].shape == (2, len(model.labels))
