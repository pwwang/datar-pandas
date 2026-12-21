"""Property tests for core pandas-backend invariants restored by fixes."""

import math

import numpy as np
from hypothesis import given, settings, strategies as st

from datar import f
from datar.base import quantile, sum as dsum
from datar.dplyr import (
    arrange,
    filter,
    group_by,
    mutate,
    row_number,
    summarise,
)
from datar.tibble import tibble

SETTINGS = settings(max_examples=40, deadline=None, database=None)


def _close(a, b, tol=1e-7):
    a = float(a)
    b = float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol


# 028d2725 / 4651dc52 - grouped verbs work with the current pandas grouper API
@SETTINGS
@given(
    rows=st.lists(
        st.tuples(st.sampled_from(["u", "v", "w"]), st.integers(-5, 5)),
        min_size=1,
        max_size=10,
    )
)
def test_grouped_verbs_use_grouper_api(rows):
    from datar_pandas.pandas import get_obj

    groups = [r[0] for r in rows]
    xs = [r[1] for r in rows]
    df = tibble(g=groups, x=xs)
    gdf = group_by(df, f.g)

    group_vals = {}
    for g, x in zip(groups, xs):
        group_vals.setdefault(g, []).append(x)
    means = {g: float(np.mean(vs)) for g, vs in group_vals.items()}
    sums = {g: float(sum(vs)) for g, vs in group_vals.items()}

    out = gdf >> mutate(m=f.x.mean())
    assert [_close(a, b) for a, b in zip(get_obj(out.m), [means[g] for g in groups])] == [
        True
    ] * len(groups)

    res = gdf >> summarise(total=dsum(f.x))
    assert len(res) == len(group_vals)
    for g, total in zip(res.g, res.total):
        assert _close(total, sums[g])

    filt = gdf >> filter(row_number() == 1)
    assert len(filt) == len(group_vals)
    seen = set(str(g) for g in get_obj(filt.g))
    assert seen == set(str(g) for g in group_vals)


# df06457 - aggregation compatibility is order-insensitive for MultiIndex --
@SETTINGS
@given(stub=st.integers(2, 5), extra=st.integers(1, 3))
def test_agg_result_compatible_order_insensitive_multiindex(stub, extra):
    from pandas import MultiIndex
    from datar_pandas.broadcast import _agg_result_compatible
    from datar_pandas.utils import get_grouper

    s0 = stub
    s1 = stub + extra  # sizes differ, both > 1
    a = [0] * s0 + [1] * s1
    b = list(range(s0)) + list(range(s1))
    x = list(range(s0 + s1))
    df = tibble(a=a, b=b, x=x)
    gdf = group_by(df, f.a, f.b)
    grouper = get_grouper(gdf._datar["grouped"])

    assert isinstance(grouper.result_index, MultiIndex)
    assert _agg_result_compatible(grouper.result_index, grouper)
    # reversed order must still be compatible
    reversed_index = grouper.result_index[::-1]
    assert _agg_result_compatible(reversed_index, grouper)


# f2ba537 - grouped numpy nan reductions and ufunc transforms --------------
@SETTINGS
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(["u", "v", "w"]),
            st.floats(-5, 5, allow_nan=False, allow_infinity=False, width=32),
        ),
        min_size=1,
        max_size=8,
    )
)
def test_grouped_numpy_nan_reductions(rows):
    from datar_pandas.pandas import get_obj

    groups = [r[0] for r in rows]
    xs = [r[1] for r in rows]
    df = tibble(g=groups, x=xs)
    out = df >> group_by(f.g) >> mutate(
        m=np.nanmean(f.x),
        s=np.nansum(f.x),
        r=np.sqrt(f.x),
    )
    group_vals = {}
    for g, x in zip(groups, xs):
        group_vals.setdefault(g, []).append(x)
    expected_m = {}
    expected_s = {}
    for g, vs in group_vals.items():
        arr = np.array(vs, dtype=float)
        expected_m[g] = float(np.mean(arr))
        expected_s[g] = float(np.sum(arr))
    exp_m = [expected_m[g] for g in groups]
    exp_s = [expected_s[g] for g in groups]
    exp_r = [float(np.sqrt(x)) for x in xs]

    assert all(
        _close(a, b, 1e-5) for a, b in zip(get_obj(out.m), exp_m)
    )
    assert all(
        _close(a, b, 1e-5) for a, b in zip(get_obj(out.s), exp_s)
    )
    assert all(
        _close(a, b, 1e-5) for a, b in zip(get_obj(out.r), exp_r)
    )


# c575af4 - quantile matches numpy linear interpolation --------------------
@SETTINGS
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(["a", "b", "c"]),
            st.floats(-10, 10, allow_nan=False, allow_infinity=False, width=32),
        ),
        min_size=1,
        max_size=8,
    ),
    probs=st.lists(
        st.floats(0, 1, allow_nan=False, allow_infinity=False, width=32),
        min_size=1,
        max_size=3,
    ),
)
def test_quantile_linear_interpolation(rows, probs):
    groups = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    df = tibble(g=groups, x=vals)

    out_one = quantile(df.x, probs[0])
    expected_one = float(np.quantile(vals, probs[0]))
    assert _close(out_one, expected_one, 1e-5)

    out_many = np.asarray(quantile(df.x, probs), dtype=float)
    expected_many = np.quantile(vals, probs)
    assert out_many.shape == expected_many.shape
    assert all(_close(a, b, 1e-5) for a, b in zip(out_many.ravel(), expected_many.ravel()))

    gf = group_by(df, f.g, _sort=True)
    out_g = quantile(gf.x, probs[0])
    by_group = {}
    for g, v in zip(groups, vals):
        by_group.setdefault(g, []).append(v)
    expected_g = [float(np.quantile(by_group[g], probs[0])) for g in sorted(by_group)]
    assert len(list(out_g)) == len(expected_g)
    assert all(_close(a, b, 1e-5) for a, b in zip(list(out_g), expected_g))


# 3160aaf - grouped pandas accessor methods preserve element order ---------
@SETTINGS
@given(
    rows=st.lists(
        st.tuples(
            st.integers(0, 2),
            st.text(alphabet="abcXYZ_-é", max_size=5),
        ),
        min_size=1,
        max_size=8,
    )
)
def test_grouped_string_accessor_preserves_order(rows):
    from datar.misc import pd_str
    from datar_pandas.pandas import Series, get_obj

    keys = [r[0] for r in rows]
    strs = [r[1] for r in rows]
    s = Series(strs).groupby(keys, group_keys=True, sort=False)
    out = pd_str(s).upper()
    out2 = pd_str(s).lower()

    order = []
    grouped = {}
    for k, v in zip(keys, strs):
        if k not in grouped:
            order.append(k)
            grouped[k] = []
        grouped[k].append(v)
    expected_upper = [v.upper() for k in order for v in grouped[k]]
    expected_lower = [v.lower() for k in order for v in grouped[k]]
    assert [str(v) for v in get_obj(out)] == expected_upper
    assert [str(v) for v in get_obj(out2)] == expected_lower


# 49836fb - arrange sorts rows (pandas backend dispatch) --------------------
@SETTINGS
@given(
    rows=st.lists(
        st.tuples(st.integers(-5, 5), st.integers(-5, 5)),
        max_size=8,
    )
)
def test_arrange_sorts_and_preserves_rows(rows):
    df = tibble(x=[r[0] for r in rows], y=[r[1] for r in rows])
    out = df >> arrange(f.x)
    xs = [int(v) for v in out.x]
    assert xs == sorted(xs)
    assert sorted((int(a), int(b)) for a, b in zip(out.x, out.y)) == sorted(rows)
    assert len(out) == len(rows)
