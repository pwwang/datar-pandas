"""Property tests derived from historical datar-pandas bug fixes (dplyr)."""

import builtins
import logging
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from datar import f
from datar.base import mean, factor, sum as dsum
from datar.dplyr import (
    all_of,
    any_of,
    bind_cols,
    bind_rows,
    coalesce,
    consecutive_id,
    cross_join,
    group_by,
    group_vars,
    mutate,
    ntile,
    pick,
    recode,
    reframe,
    rows_insert,
    rows_update,
    select,
    slice_head,
    slice_max,
    slice_min,
    slice_tail,
    summarise,
    symdiff,
    transmute,
    rowwise,
)
from datar.tibble import tibble

SETTINGS = settings(max_examples=50, deadline=None, database=None)


def _close(a, b, tol=1e-9):
    if a is None or b is None:
        return a is b
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        return math.isnan(b)
    return abs(float(a) - float(b)) <= tol


# da104a2 - any_of must keep the requested column order -------------------
@SETTINGS
@given(
    cols=st.lists(
        st.text(alphabet="abc-é中", min_size=1, max_size=4),
        unique=True,
        min_size=1,
        max_size=5,
    ),
    data=st.data(),
)
def test_any_of_preserves_requested_column_order(cols, data):
    requested = data.draw(
        st.lists(
            st.sampled_from(list(cols) + ["missing", "é-x"]),
            max_size=6,
        )
    )
    df = tibble(**{c: [1, 2] for c in cols})
    out = df >> select(any_of(requested))

    seen = set()
    expected = []
    for name in requested:
        if name in cols and name not in seen:
            seen.add(name)
            expected.append(name)
    assert out.columns.tolist() == expected


# 3416495 - pandas.Grouper support in group_by ----------------------------
@SETTINGS
@given(
    values=st.lists(st.integers(-5, 5), min_size=1, max_size=8),
    freq=st.sampled_from(["2D", "3D"]),
)
def test_group_by_pandas_grouper(values, freq):
    import pandas as pd
    from datar_pandas.pandas import Grouper

    dates = pd.date_range("2020-01-01", periods=len(values), freq="D")
    df = tibble(date=dates, value=values)
    gf = group_by(df, Grouper(key="date", freq=freq))

    assert group_vars(gf) == ["date"]
    res = gf >> summarise(total=dsum(f.value))
    assert res.columns.tolist() == ["date", "total"]
    assert float(res.total.sum()) == float(builtins.sum(values))

    with pytest.raises(ValueError):
        group_by(df, Grouper(key="date", freq=freq), f.value)
    with pytest.raises(ValueError):
        group_by(gf, f.date, Grouper(key="date", freq=freq))


# b26c3fa - recode factor levels that are not strings ----------------------
@SETTINGS
@given(
    levels=st.lists(st.integers(-5, 5), unique=True, min_size=2, max_size=4),
    values=st.lists(st.sampled_from([-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]), min_size=1, max_size=6),
    labels=st.lists(
        st.text(alphabet="xyzw_-é", min_size=1, max_size=3),
        unique=True,
        min_size=4,
        max_size=4,
    ),
    ordered=st.booleans(),
)
def test_recode_factor_non_string_levels(levels, values, labels, ordered):
    vals = [v for v in values if v in levels]
    if not vals:
        vals = [levels[0]]
    mapping = {lvl: labels[i] for i, lvl in enumerate(levels)}
    fac = factor(vals, levels=levels, ordered=ordered)
    out = recode(fac, mapping)
    expected = [mapping[v] for v in vals]
    assert [str(v) for v in out] == [str(v) for v in expected]


# 6d94e00 - reframe expands summaries and always returns ungrouped ---------
@SETTINGS
@given(
    rows=st.lists(
        st.tuples(st.sampled_from(["a", "b", "c"]), st.integers(-5, 5)),
        min_size=1,
        max_size=8,
    )
)
def test_reframe_semantics(rows):
    from datar_pandas.tibble import TibbleGrouped

    groups = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    df = tibble(g=groups, x=vals)
    gdf = group_by(df, f.g)

    out = reframe(gdf, m=mean(f.x))
    assert not isinstance(out, TibbleGrouped)
    means = {}
    for g, v in zip(groups, vals):
        means.setdefault(g, []).append(v)
    expected_means = {g: float(np.mean(vs)) for g, vs in means.items()}
    assert set(out.g) == set(expected_means)
    assert len(out) == len(expected_means)
    for g, m in zip(out.g, out.m):
        assert _close(m, expected_means[g])

    out_vec = reframe(gdf, pair=[0, 1])
    assert not isinstance(out_vec, TibbleGrouped)
    assert len(out_vec) == 2 * len(expected_means)
    per_group = {}
    for g, p in zip(out_vec.g, out_vec.pair):
        per_group.setdefault(g, []).append(int(p))
    for g, seq in per_group.items():
        assert seq == [0, 1]


# 177c6 / 05c95 / e99d47 - rows_* allow duplicate keys in x ----------------
@SETTINGS
@given(
    base=st.lists(
        st.tuples(st.sampled_from([0, 1, 2]), st.integers(-5, 5)),
        min_size=1,
        max_size=5,
    ),
    data=st.data(),
)
def test_rows_key_matching_duplicate_x_keys(base, data):
    x_rows = list(base) + [base[0]]  # guarantee duplicate key in x
    keys = [r[0] for r in x_rows]
    bvals = [r[1] for r in x_rows]
    x = tibble(a=keys, b=bvals)
    x_copy = x.copy()

    unique_keys = sorted(set(keys))
    y_keys = data.draw(
        st.lists(
            st.sampled_from(unique_keys),
            unique=True,
            min_size=1,
            max_size=len(unique_keys),
        )
    )
    y_vals = data.draw(
        st.lists(st.integers(20, 30), min_size=len(y_keys), max_size=len(y_keys))
    )
    y = tibble(a=y_keys, b=y_vals)
    ymap = dict(zip(y_keys, y_vals))

    out = rows_update(x, y, by="a")
    expected_b = [ymap.get(k, bvals[i]) for i, k in enumerate(keys)]
    assert list(out.a) == keys
    assert list(out.b) == expected_b
    assert x.equals(x_copy)  # input is not mutated

    # inserting a new key appends it, preserving duplicate x rows
    new_key = max(keys) + 1
    y_new = tibble(a=[new_key], b=[999])
    out_ins = rows_insert(x, y_new, by="a")
    assert len(out_ins) == len(x) + 1
    assert int(out_ins.a.iloc[-1]) == new_key
    assert list(out_ins.b.iloc[:-1]) == bvals

    # conflict semantics on an existing key
    y_existing = tibble(a=[unique_keys[0]], b=[7])
    with pytest.raises(ValueError):
        rows_insert(x, y_existing, by="a")
    out_ign = rows_insert(x, y_existing, by="a", conflict="ignore")
    assert len(out_ign) == len(x)
    assert list(out_ign.a) == keys


# 56a69ce - slice family accepts negative n and prop ------------------------
@SETTINGS
@given(
    total=st.integers(1, 8),
    nneg=st.integers(-10, -1),
    prop=st.floats(-2.0, -1e-6, allow_nan=False, allow_infinity=False),
)
def test_slice_negative_n_and_prop(total, nneg, prop):
    df = tibble(x=list(range(total)))
    expected_n = max(math.ceil(total + nneg), 0)
    assert len(df >> slice_head(n=nneg)) == expected_n
    assert len(df >> slice_tail(n=nneg)) == expected_n
    assert len(df >> slice_min(f.x, n=nneg)) == expected_n
    assert len(df >> slice_max(f.x, n=nneg)) == expected_n

    expected_prop = max(math.ceil((1.0 + prop) * total), 0)
    assert len(df >> slice_head(prop=prop)) == expected_prop
    assert len(df >> slice_tail(prop=prop)) == expected_prop
    assert len(df >> slice_min(f.x, prop=prop)) == expected_prop
    assert len(df >> slice_max(f.x, prop=prop)) == expected_prop


# b108cb - mutate(_keep="none") vs transmute ordering ----------------------
@SETTINGS
@given(
    cols=st.lists(
        st.sampled_from(["a", "b", "c", "d"]), unique=True, min_size=2, max_size=4
    ),
    data=st.data(),
)
def test_mutate_keep_none_vs_transmute_order(cols, data):
    perm = data.draw(
        st.lists(
            st.sampled_from(cols), unique=True, min_size=1, max_size=len(cols)
        )
    )
    df = tibble(**{c: [1, 2, 3] for c in cols})
    assignments = {c: 0 for c in perm}

    out_none = mutate(df, **dict(assignments, _keep="none"))
    out_trans = transmute(df, **assignments)

    assert list(out_none.columns) == [c for c in cols if c in perm]
    assert list(out_trans.columns) == list(perm)
    for c in perm:
        assert list(out_none[c]) == [0, 0, 0]
        assert list(out_trans[c]) == [0, 0, 0]
    assert list(df.columns) == cols
    assert all(list(df[c]) == [1, 2, 3] for c in cols)


# 6059d20 - summarise on rowwise data does not log "ungrouped output" ------
@settings(
    max_examples=50,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    vals=st.lists(
        st.floats(-5, 5, allow_nan=False, allow_infinity=False, width=32),
        min_size=1,
        max_size=8,
    )
)
def test_summarise_rowwise_is_silent(vals, caplog):
    df = tibble(x=vals)
    rdf = df >> rowwise()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        out = rdf >> summarise(m=mean(f.x))
    assert "ungrouped output" not in caplog.text
    assert len(out) == len(vals)
    assert all(_close(a, b) for a, b in zip(out.m, vals))


# 7bd9a14 / b722caa - ntile produces balanced, monotone bins ---------------
@SETTINGS
@given(
    vals=st.lists(st.integers(-50, 50), unique=True, min_size=1, max_size=12),
    nbins=st.integers(1, 8),
)
def test_ntile_balanced_bins(vals, nbins):
    from collections import Counter

    vals = sorted(vals)
    labels = [int(x) for x in ntile(vals, n=nbins)]
    m = len(vals)
    assert len(labels) == m
    assert labels[0] == 1
    assert all(a <= b for a, b in zip(labels, labels[1:]))
    max_bin = min(nbins, m)
    assert max(labels) == max_bin
    counts = Counter(labels)
    assert set(counts) == set(range(1, max_bin + 1))
    assert max(counts.values()) - min(counts.values()) <= 1

    # NAs are ignored and preserved in place
    na_vals = [1.0, float("nan"), 2.0, float("nan"), 3.0]
    na_out = list(ntile(na_vals, n=3))
    assert np.isnan(float(na_out[1])) and np.isnan(float(na_out[3]))
    assert [float(na_out[i]) for i in (0, 2, 4)] == [1.0, 2.0, 3.0]


# 1423b - pick selects columns and refuses grouping columns ----------------
@SETTINGS
@given(
    cols=st.lists(
        st.text(alphabet="abc-é中", min_size=1, max_size=4),
        unique=True,
        min_size=1,
        max_size=4,
    ),
    data=st.data(),
)
def test_pick_selects_columns(cols, data):
    from datar_pandas.pandas import get_obj

    # keep "g" distinct for the grouping check below
    cols = ["c" + c for c in cols]
    selected = data.draw(
        st.lists(
            st.sampled_from(cols), unique=True, min_size=1, max_size=len(cols)
        )
    )
    df = tibble(g=[0, 1], **{c: [1, 2] for c in cols})
    out = df >> mutate(res=pick(all_of(selected)))
    assert list(out.columns) == ["g"] + cols + [f"res${c}" for c in selected]
    for c in selected:
        assert list(out[f"res${c}"]) == [1, 2]

    gdf = df >> group_by(f.g)
    gout = gdf >> mutate(res=pick(all_of(selected)))
    for c in selected:
        assert list(get_obj(gout[f"res${c}"])) == [1, 2]
    with pytest.raises(ValueError):
        gdf >> mutate(res=pick(all_of(["g"])))


# 5e53517 - consecutive_id labels runs of equal values ---------------------
@SETTINGS
@given(
    vals=st.lists(
        st.sampled_from([0, 1, 2, "a", "b", "c"]),
        max_size=12,
    )
)
def test_consecutive_id_runs(vals):
    expected = []
    current = 0
    prev = object()
    for v in vals:
        if not expected or v != prev:
            current += 1
        expected.append(current)
        prev = v
    assert list(consecutive_id(vals)) == expected
    assert list(consecutive_id(vals)) == list(consecutive_id(vals))  # deterministic
    assert list(consecutive_id([], 1)) == []
    assert list(consecutive_id([1, 2], 1)) == [1, 2]


# 87698b3 - symdiff is the symmetric difference of sets --------------------
@SETTINGS
@given(
    xs=st.lists(st.integers(-4, 4), max_size=8),
    ys=st.lists(st.integers(-4, 4), max_size=8),
)
def test_symdiff_set_algebra(xs, ys):
    out = list(symdiff(xs, ys))
    sx, sy = set(xs), set(ys)
    assert set(out) == sx ^ sy
    assert len(out) == len(set(out))
    assert set(symdiff(ys, xs)) == sx ^ sy

    df1 = tibble(a=xs)
    df2 = tibble(a=ys)
    df_out = symdiff(df1, df2)
    assert list(df_out.columns) == ["a"]
    assert set(int(v) for v in df_out.a) == sx ^ sy
    assert len(df_out) == len(set(int(v) for v in df_out.a))


# 07e73a5 - cross_join is the full cartesian product -----------------------
@SETTINGS
@given(
    xs=st.lists(st.integers(-3, 3), min_size=1, max_size=4),
    ys=st.lists(st.integers(-3, 3), min_size=1, max_size=3),
)
def test_cross_join_cartesian(xs, ys):
    df1 = tibble(x=xs, y=list(range(len(xs))))
    df2 = tibble(x=ys, z=[j * 10 for j in range(len(ys))])

    out = cross_join(df1, df2)
    assert list(out.columns) == ["x_x", "y", "x_y", "z"]
    assert len(out) == len(xs) * len(ys)

    expected = sorted(
        (int(x1), i, int(x2), j * 10)
        for i, x1 in enumerate(xs)
        for j, x2 in enumerate(ys)
    )
    actual = sorted(
        tuple(int(v) for v in row) for row in out.itertuples(index=False, name=None)
    )
    assert actual == expected

    # custom suffixes apply only to overlapping columns
    out2 = cross_join(df1, df2, suffix=("", "_r"))
    assert list(out2.columns) == ["x", "y", "x_r", "z"]


# 37fb594 / aeb040b / a7fb1ec - binding and Tibble construction ------------
@SETTINGS
@given(
    rows1=st.lists(
        st.tuples(st.integers(-5, 5), st.text(alphabet="ab_-é", max_size=3)),
        min_size=1,
        max_size=4,
    ),
    rows2=st.lists(
        st.tuples(st.integers(-5, 5), st.text(alphabet="ab_-é", max_size=3)),
        min_size=1,
        max_size=4,
    ),
)
def test_bind_rows_cols_and_tibble_metadata(rows1, rows2):
    from datar_pandas.tibble import Tibble

    df1 = tibble(a=[r[0] for r in rows1], b=[r[1] for r in rows1])
    df2 = tibble(b=[r[1] for r in rows2], a=[r[0] for r in rows2])

    out = bind_rows(df1, df2)
    assert list(out.columns) == ["a", "b"]
    assert len(out) == len(rows1) + len(rows2)
    assert [int(v) for v in out.a] == [r[0] for r in rows1] + [r[0] for r in rows2]
    assert [str(v) for v in out.b] == [r[1] for r in rows1] + [r[1] for r in rows2]
    assert bind_rows(df1, None).equals(df1)

    d = {"c": list(range(len(rows1)))}
    out_cols = bind_cols(df1, d, None)
    assert list(out_cols.columns) == ["a", "b", "c"]
    assert [int(v) for v in out_cols.a] == [r[0] for r in rows1]
    assert [int(v) for v in out_cols.c] == list(range(len(rows1)))

    t = Tibble.from_args(a=[r[0] for r in rows1], b=[r[1] for r in rows1])
    t2 = t.copy()
    assert isinstance(t2, Tibble)
    assert t2.equals(t)
    assert isinstance(t.iloc[:], Tibble)


# 71f49ef - coalesce returns the first non-missing argument ---------------
def _nan_equal_lists(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        a = float(a)
        b = float(b)
        if math.isnan(a) or math.isnan(b):
            assert math.isnan(a) and math.isnan(b)
        else:
            assert _close(a, b)


@SETTINGS
@given(
    rows=st.lists(
        st.tuples(
            st.floats(-5, 5, allow_nan=False, allow_infinity=False, width=32),
            st.floats(-5, 5, allow_nan=False, allow_infinity=False, width=32),
            st.booleans(),
        ),
        min_size=1,
        max_size=8,
    )
)
def test_coalesce_first_non_missing(rows):
    from datar_pandas.pandas import Series

    xs = [float("nan") if mask else x for x, _, mask in rows]
    ys = [y if mask else float("nan") for _, y, mask in rows]
    expected = [ys[i] if math.isnan(xs[i]) else xs[i] for i in range(len(rows))]

    sx = Series(xs)
    sy = Series(ys)
    out = coalesce(sx, sy)
    _nan_equal_lists(list(out), expected)
    _nan_equal_lists(list(sx), xs)
    _nan_equal_lists(list(sy), ys)

    out_lists = coalesce(xs, ys)
    _nan_equal_lists(list(out_lists), expected)

    out3 = coalesce(xs, ys, 0.0)
    expected3 = [0.0 if math.isnan(v) else v for v in expected]
    _nan_equal_lists(list(out3), expected3)

