import argparse

import numpy as np
import pytest

from modeflow import _common as c


@pytest.mark.parametrize("order", ["C", "F"])
def test_unflatten_roundtrip(order):
    nx, ny, k = 7, 5, 3
    fields = np.random.default_rng(1).normal(size=(k, nx, ny))
    rows = np.stack([f.reshape(-1, order=order) for f in fields])
    out = c.unflatten(rows, (nx, ny), order)
    assert out.shape == (k, nx, ny)  # each 2D mode is (nx, ny)
    np.testing.assert_array_equal(out, fields)


def test_unflatten_rejects_bad_order():
    with pytest.raises(ValueError):
        c.unflatten(np.zeros((1, 6)), (2, 3), "X")


def test_find_key_is_case_insensitive_and_prefers_exact():
    assert c.find_key(["u", "v", "dim"], "U") == "u"
    assert c.find_key(["U", "u"], "u") == "u"
    assert c.find_key(["u"], "W") is None


def test_missing_component_message_mentions_available_and_w():
    err = c.missing_component("W", ["u", "v", "dim"], "a.npz")
    assert "a.npz" in str(err) and "['u', 'v']" in str(err) and "3-component" in str(err)


@pytest.mark.parametrize("bad", [[3], [3, 0], [3, 4, 5], [-1, 2]])
def test_check_dim_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        c.check_dim(bad)


def test_check_dim_accepts_floats_and_arrays():
    assert c.check_dim(np.array([[30.0, 20.0]])) == (30, 20)


def test_read_component_npz_and_mat(npz_f, mat_c, truth):
    arr, dim = c.read_component(npz_f, "U")          # file has lower-case 'u'
    assert arr.shape == truth["U"].shape and tuple(dim) == (10, 8)
    arr2, dim2 = c.read_component(mat_c, "u")        # file has upper-case 'U'
    assert arr2.shape == truth["U"].shape and tuple(np.ravel(dim2)) == (10, 8)


def test_read_component_missing(npz_c):
    with pytest.raises(ValueError, match="not in piv_c.npz"):
        c.read_component(npz_c, "W")


def test_argparse_types():
    assert c.component_type("vmag") == "Vmag"
    assert c.order_type("f") == "F"
    with pytest.raises(argparse.ArgumentTypeError):
        c.component_type("q")
    with pytest.raises(argparse.ArgumentTypeError):
        c.order_type("Z")


def test_chunks_cover_range():
    assert c.chunks(10, 4) == [(0, 4), (4, 8), (8, 10)]
