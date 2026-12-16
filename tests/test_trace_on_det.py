"""Tests for vectorized detector footprint evaluation."""

import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest


class FakeCoordinates:
    def convert_fpa_to_sca(self, x, y, sca):
        valid = (np.abs(x) < 100) & (np.abs(y) < 100)
        return np.where(valid, x, np.nan), np.where(valid, y, np.nan)

    def convert_sca_to_fpa(self, x, y, sca):
        return x, y

    def convert_mpa_to_sca(self, x, y, sca):
        return x, y


class FakeOpticalModel:
    def __init__(self, config_file):
        self.coords = FakeCoordinates()
        self.evaluation_sizes = []

    def get_map_coords(self, x, y):
        return x, y

    def get_trace_coeffs(self, x, y):
        return np.zeros((1, len(x))), np.ones((1, len(x)))

    def _eval_beam_coeff(self, crv, ids, wl):
        self.evaluation_sizes.append(ids.shape[1])
        return np.zeros((len(wl), ids.shape[1])), wl[:, None] * ids


@pytest.fixture
def footprint(monkeypatch):
    module = types.ModuleType("roman_gdps_optical_model")
    module.RomanOpticalModel = FakeOpticalModel
    monkeypatch.setitem(sys.modules, "roman_gdps_optical_model", module)
    monkeypatch.setenv("ROMAN_GDPS_OPTICAL_MODEL_CONFIG", "test")
    path = Path(__file__).resolve().parents[1] / "src/rstgrs_footprint/trace_on_det.py"
    spec = importlib.util.spec_from_file_location("_test_trace_on_det", path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def test_broadcasts_and_rejects_before_second_endpoint(footprint):
    x = np.array([[0], [9.5], [10], [101], [np.nan]])
    y = np.array([[-1, 0, 8, 9]])
    actual = footprint.test_foot(x, y, min_pix=0, max_pix=10, min_lam_4foot=1, max_lam_4foot=2)
    expected = np.array(
        [
            [True, True, False, False],
            [True, True, False, False],
            [False, False, False, False],
            [False, False, False, False],
            [False, False, False, False],
        ]
    )
    np.testing.assert_array_equal(actual, expected)
    assert footprint.optmod.evaluation_sizes == [12, 6]


def test_scalar_bounds_and_empty_inputs(footprint):
    kwargs = dict(min_pix=0, max_pix=10, min_lam_4foot=1, max_lam_4foot=2)
    assert footprint.test_foot(0, -1, **kwargs) is True
    assert footprint.test_foot(10, 0, **kwargs) is False
    assert footprint.test_foot(0, 8, **kwargs) is False
    assert footprint.test_foot(np.nan, 0, **kwargs) is False
    result = footprint.test_foot(np.empty((0, 1)), np.ones((1, 3)), **kwargs)
    assert result.shape == (0, 3)
    assert result.dtype == bool


def test_slow_scalar_footprint_preserves_original_behavior(footprint):
    calls = []

    def get_beam_trace(x, y, det, width):
        calls.append((x, y, det, width, footprint.optmod.wl_grid.copy()))
        return {"trace_sca_x": [np.array([0, 9])], "trace_sca_y": [np.array([1, 8])]}

    footprint.optmod._get_beam_trace = get_beam_trace
    assert footprint.test_foot_slow(2.5, 3.5, min_pix=0, max_pix=10, det=4, min_lam_4foot=1.2, max_lam_4foot=1.8) == 1
    assert calls[0][:4] == (2.5, 3.5, 4, 1)
    np.testing.assert_array_equal(calls[0][4], [1.2, 1.8])

    footprint.optmod._get_beam_trace = lambda *args, **kwargs: {
        "trace_sca_x": [np.array([0, 10])],
        "trace_sca_y": [np.array([1, 8])],
    }
    assert footprint.test_foot_slow(2.5, 3.5, min_pix=0, max_pix=10) == 0


def test_incompatible_shapes_raise(footprint):
    with pytest.raises(ValueError):
        footprint.test_foot(np.zeros(2), np.zeros(3))


def test_legacy_model_vectorization(footprint, monkeypatch):
    utils = types.ModuleType("roman_gdps_optical_model.optical_model_utils")
    utils.transform_wl = lambda wl, reference, kind: wl
    monkeypatch.setitem(sys.modules, "roman_gdps_optical_model.optical_model_utils", utils)
    footprint.optmod = types.SimpleNamespace(
        coords=FakeCoordinates(),
        old_format=False,
        wl_reference=0,
        wl_transform="linear",
        dimen_ids={"i": 2},
        dimen_crv={"i": 1},
        beam_coeffs={
            "1": {
                "X_ij": np.array([[0], [1]]),
                "Y_ij": np.array([[0, 1]]),
                "C_ijk": np.array([[[0]]]),
                "D_ijk": np.array([[[0]], [[1]]]),
            }
        },
    )
    actual = footprint.test_foot([0, 0, 10], [-1, 8, 0], min_pix=0, max_pix=10, min_lam_4foot=1, max_lam_4foot=2)
    np.testing.assert_array_equal(actual, [True, False, False])


def test_against_installed_optical_model():
    if not os.getenv("ROMAN_GDPS_OPTICAL_MODEL_CONFIG"):
        pytest.skip("Optical model configuration not provided")
    from rstgrs_footprint import trace_on_det

    model = trace_on_det.optmod
    px, py = np.meshgrid([0.0, 500.0, 2000.0, 4000.0, 5087.0], [0.0, 500.0, 2000.0, 4000.0, 5087.0])
    for det in range(1, 19):
        x, y = model.coords.convert_sca_to_fpa(px.ravel(), py.ravel(), sca=det)
        for lo, hi, min_pix, max_pix in [(1.0, 1.93, 0, 4088), (1.2, 1.7, 100, 3900)]:
            model.wl_grid = np.array([lo, hi])
            expected = []
            for xi, yi in zip(x, y):
                trace = model._get_beam_trace(xi, yi, det, width=1)
                tx, ty = trace["trace_sca_x"][0], trace["trace_sca_y"][0]
                expected.append(np.min(tx) >= min_pix and np.max(tx) < max_pix and np.min(ty) >= min_pix and np.max(ty) < max_pix)
            actual = trace_on_det.test_foot(x, y, min_pix=min_pix, max_pix=max_pix, det=det, min_lam_4foot=lo, max_lam_4foot=hi)
            np.testing.assert_array_equal(actual, expected)
