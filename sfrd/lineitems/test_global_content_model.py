# Tests of the content logistic regression shared by several template components (ContentRegression,
# content_training_data(), PreparedTraining(content_regressions=...)) and of the VRDU benchmark's --content_model
# switch. Synthetic pages only.
#
#   python -m pytest sfrd/lineitems/test_global_content_model.py

import numpy as np
import pytest

from .inference import PreparedTraining, prepared_content_training_data
from .potentials import (ContentModel, ContentRegression, content_training_data, fit_unary, landmark_scale,
                         training_blank_form)
from .test_presence_and_content import form_page


def component(rows):
    """Training pages of one template component: the field written at a different height on every page"""
    return [form_page([(0.3, y, 0.1, 0.04)]) for y in rows]


def test_training_data_matches_the_per_component_fit():
    pages = component([0.1, 0.12, 0.14])
    X, y = content_training_data(pages)
    model = fit_unary(pages, k=3)
    np.testing.assert_allclose(X, model.content.train_inputs)
    assert model.content.landmark_scale == landmark_scale(pages)
    # a regression fitted on the component's own rows is the per component one
    np.testing.assert_allclose(ContentRegression(X, y).summary()["coef"], model.content.summary()["coef"])
    assert model.content.summary()["shared"] is False
    assert content_training_data(pages, weights={"written_content": 0}) is None


def test_shared_regression_replaces_the_local_fit_but_keeps_the_local_inputs():
    a, b = component([0.1, 0.12, 0.14]), component([0.3, 0.32])
    shared = ContentRegression.from_training_data([content_training_data(a), None, content_training_data(b)])
    assert shared.n_train == sum(len(p["boxes"]) for p in a + b) and shared.n_fields == 5
    local = fit_unary(b, k=3)
    model = fit_unary(b, k=3, content_regression=shared)
    assert model.content.regression is shared and model.content.summary()["shared"] is True
    assert model.content.summary()["coef"] == shared.summary()["coef"]
    # inputs still in the frame of b (its own landmark scale and blank form), probabilities from the shared fit
    np.testing.assert_allclose(model.content.train_inputs, local.content.train_inputs)
    np.testing.assert_allclose(model.train_feats[:, -1] / model.weights["written_content"],
                               shared.probability(local.content.train_inputs))
    assert ContentRegression.from_training_data([None]) is None


def test_constant_regression():
    pages = component([0.1])
    X, y = content_training_data(pages)
    constant = ContentRegression(X, np.zeros_like(y))
    assert constant.summary()["constant"] == 0.0 and constant.probability(X).tolist() == [0.0] * len(X)
    assert ContentModel(pages, 1.0, None, regression=constant).probability(X).max() == 0.0


@pytest.mark.parametrize("glue", [True, False])
def test_prepared_training_with_shared_regressions(glue):
    pages = component([0.1, 0.12, 0.14])
    for page in pages:
        page["line_items"] = []
        for box in page["boxes"]:
            box["segments"] = []
    data = prepared_content_training_data(pages, glue=glue)
    assert set(data) == ({"token", "unit"} if glue else {"unit"})
    shared = {level: ContentRegression(*rows) for level, rows in data.items()}
    prepared = PreparedTraining(pages, glue=glue, content_regressions=shared)
    assert prepared.unit_unary.content.regression is shared["unit"]
    if glue:
        assert prepared.token_unary.content.regression is shared["token"]
    # the same rows as the unary models compute, and a single component's shared fit equals its local fit
    local = PreparedTraining(pages, glue=glue)
    np.testing.assert_allclose(data["unit"][0], local.unit_unary.content.train_inputs)
    np.testing.assert_allclose(prepared.unit_unary.train_feats, local.unit_unary.train_feats)
    # the blank form given explicitly is the one PreparedTraining computes
    blank = training_blank_form(pages, None)
    np.testing.assert_allclose(prepared_content_training_data(pages, glue=glue, blank=blank)["unit"][0],
                               data["unit"][0])
    assert prepared_content_training_data([], glue=glue)["unit"] is None


def test_benchmark_fits_one_regression_per_mode_and_level(monkeypatch):
    from .. import vrdu_benchmark as vb

    rows = {"r1": content_training_data(component([0.1, 0.12])), "r2": content_training_data(component([0.3]))}

    class FakeAnnotator:
        def content_training_data(self, root, modes, options):
            return {mode: {"token": rows[root], "unit": rows[root] if root == "r1" else None} for mode in modes}

    monkeypatch.setattr(vb, "_W", {"annotator": FakeAnnotator(), "modes": ["standard", "standarditem"],
                                   "options": {}})
    regressions = vb.fit_global_content_regressions({"r2", "r1"}, processes=1)
    assert set(regressions) == {"standard", "standarditem"}
    for by_level in regressions.values():
        assert by_level["token"].n_train == len(rows["r1"][1]) + len(rows["r2"][1])
        assert by_level["unit"].n_train == len(rows["r1"][1])
    assert vb.CONTENT_MODEL_SCOPES == ("global", "template")
