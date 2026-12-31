"""`hsi_sr_data._limits` looks for fill values without converting the scene: the same answer as before 2.22.0."""

from __future__ import annotations

import numpy as np
import pytest

from dlnet import hsi_sr_data as D


def _codes_before(values: np.ndarray) -> list[float]:
    """The search for the fill values as it was: every key is a Python float."""
    v, codes = np.sort(values, axis=None), []
    for code in D.FILL_CODES:
        i, j = np.searchsorted(v, code, "left"), np.searchsorted(v, code, "right")
        near = [abs(float(x) - code) for x in (*v[max(i - 1, 0) : i], *v[j : j + 1])]
        if j > i and near and min(near) >= 0.1 * abs(code) and 2 * (j - i) < len(v):
            codes.append(code)
            v = np.concatenate([v[:i], v[j:]])
    return codes


def _scenes(dtype):
    """Values of a scene without a code, with each code alone, with all, and with neighbours of the codes."""
    base = np.random.default_rng(0).uniform(0, 8000, 5000).astype(dtype)
    yield base
    for code in D.FILL_CODES:
        fill = np.full(40, code, dtype=dtype)
        yield np.concatenate([base, fill])
        for near in (np.nextafter(dtype(code), dtype(0)), np.nextafter(dtype(code), dtype(-1e9))):
            yield np.concatenate([base, np.full(3, near, dtype=dtype)])  # next to it, not it
            yield np.concatenate([base, fill, np.full(3, near, dtype=dtype)])
        yield np.concatenate([base, fill, np.full(3, code * 0.85, dtype=dtype)])
    yield np.concatenate([base, np.repeat(np.asarray(D.FILL_CODES, dtype=dtype), 5)])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_fill_values_found_are_those_of_before(dtype):
    seen = set()
    for v in _scenes(dtype):
        found = D._limits(v).get("codes", [])
        assert found == _codes_before(v)
        seen.update(found)
    assert seen == set(D.FILL_CODES)  # each was found at least once


@pytest.mark.parametrize("dtype", [np.uint16, np.int16])
def test_whole_numbers_are_searched_too(dtype):
    """65535 is no int16 and -9999 no uint16: the code itself is the key there."""
    v = np.concatenate([np.arange(5000), [9000] * 5]).astype(dtype)
    assert "codes" not in D._limits(v)
    top = np.iinfo(dtype).max
    assert D._limits(np.concatenate([v, np.full(9, top, dtype=dtype)]))["codes"] == [float(top)]


def test_the_scene_is_not_converted_to_search_it(monkeypatch):
    """Was: 36 conversions of the sorted scene to float64, 1.8 s of the reading of Botswana."""
    real, keys = np.searchsorted, []

    def spy(v, key, *a, **k):
        keys.append(np.result_type(np.asarray(key).dtype, v.dtype) == v.dtype)
        return real(v, key, *a, **k)

    monkeypatch.setattr(np, "searchsorted", spy)
    D._limits(np.linspace(0, 1, 2000, dtype=np.float32))
    assert len(keys) == 2 * len(D.FILL_CODES) and all(keys)
