import numpy as np
from sklearn.neighbors import NearestNeighbors

from sfrd.lineitems.potentials import (BACKGROUND_LABEL, fit_unary, mcp_cost_image, mcp_distance_maps,
                                       mcp_grid_index)

H = W = 400


def _page_with_line():
    """white page with a horizontal ruled line at y = 0.5"""
    image = np.full((H, W, 3), 255, np.uint8)
    image[H // 2 - 2:H // 2 + 2, :] = 0
    return image


def _lookup(maps, index, i, point, grid):
    rows, cols = mcp_grid_index([point], grid)
    return float(maps[index[i], rows[0], cols[0]])


def test_white_paper_is_about_euclidean():
    blank = np.full((H, W), 255, np.uint8)
    cost = mcp_cost_image(blank, grid=128)
    maps, index = mcp_distance_maps(cost, [[0.2, 0.2]])
    d = _lookup(maps, index, 0, [0.6, 0.5], 128)
    assert abs(d - np.hypot(0.4, 0.3)) < 0.03


def test_crossing_ink_is_expensive():
    blank = np.where(_page_with_line()[..., 0] == 0, 0, 255).astype(np.uint8)
    cost = mcp_cost_image(blank, grid=128)
    maps, index = mcp_distance_maps(cost, [[0.5, 0.45]])
    same_side = _lookup(maps, index, 0, [0.5 + 0.2, 0.45], 128)  # 0.2 away, same side of the line
    across = _lookup(maps, index, 0, [0.5, 0.55], 128)  # 0.1 away, across the line
    assert across > same_side + 0.1


def test_duplicate_cells_share_a_map():
    cost = np.ones((64, 64))
    maps, index = mcp_distance_maps(cost, [[0.1, 0.1], [0.1001, 0.1001], [0.9, 0.9]])
    assert len(maps) == 2 and index[0] == index[1] != index[2]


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
    with_mcp = fit_unary(_training(), k=1, weights={"mcp": 1.0}).explain(test)
    assert without["neighbours"][0, 0] == 1  # the background token across the line is nearest by position
    assert with_mcp["neighbours"][0, 0] == 0  # the field in the same cell is nearest with the mcp term
    assert with_mcp["labels"][int(np.argmax(with_mcp["U"][0]))] == "field"


def test_without_mcp_is_manhattan():
    model = fit_unary(_training(), k=2, weights={"mcp": 0})
    assert not model.use_mcp
    test = {"image": _page_with_line(), "boxes": [_box(None, 0.3, 0.3), _box(None, 0.7, 0.8)]}
    details = model.explain(test)
    ref = NearestNeighbors(n_neighbors=2, metric="manhattan").fit(model.train_feats)
    dist, nb = ref.kneighbors(details["features"])
    np.testing.assert_array_equal(details["neighbours"], nb)
    np.testing.assert_allclose(details["distances"], dist)


def test_mcp_adds_to_manhattan():
    w = 0.5
    model = fit_unary(_training(), k=3, weights={"mcp": w})
    test = {"image": _page_with_line(), "boxes": [_box(None, 0.3, 0.3)]}
    details = model.explain(test)
    manhattan = np.abs(details["features"][0] - model.train_feats).sum(axis=1)
    mcp = model._mcp_distances(test["boxes"])[0]
    np.testing.assert_allclose(details["distances"][0], (manhattan + w * mcp)[details["neighbours"][0]])
