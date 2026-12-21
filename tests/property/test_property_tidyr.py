"""Property tests for tidyr pivot_wider list-column contract."""

import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from datar import f
from datar.tidyr import pivot_wider
from datar.tibble import tibble

SETTINGS = settings(max_examples=25, deadline=None, database=None)


def _close(a, b, tol=1e-9):
    a = float(a)
    b = float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol


# 9de5dc6 (also tidyr fixes in 9a1e6bd) - duplicated keys keep list columns
# and restore NA sentinels inside them without leaking or raising.
@SETTINGS
@given(
    extra=st.lists(
        st.tuples(
            st.sampled_from([0, 1]),
            st.sampled_from(["x", "y", "z"]),
            st.floats(-5, 5, allow_nan=False, allow_infinity=False, width=32),
        ),
        max_size=4,
    )
)
def test_pivot_wider_duplicate_keys_list_columns(extra):
    # guaranteed duplicate cell (0, "x") containing a real missing value
    rows = [(0, "x", 1.0), (0, "x", float("nan")), (1, "x", 3.0)] + list(extra)
    ids = [r[0] for r in rows]
    keys = [r[1] for r in rows]
    vals = [r[2] for r in rows]
    df = tibble(a=ids, key=keys, val=vals)

    with pytest.warns(UserWarning, match="list-column"):
        pv = pivot_wider(df, names_from=f.key, values_from=f.val)

    assert "a" in pv.columns
    assert set(pv.columns) - {"a"} == set(keys)
    assert len(pv) == len(set(ids))

    expected = {}
    for a, key, val in rows:
        expected.setdefault((a, key), []).append(val)

    for a in sorted(set(ids)):
        row = pv.loc[pv.a == a].iloc[0]
        for key in sorted(set(keys)):
            if (a, key) not in expected:
                continue
            cell = row[key]
            exp = expected[(a, key)]
            if not isinstance(cell, (list, tuple, np.ndarray)):
                cell = [cell]
            assert len(cell) == len(exp)
            assert all(_close(act, want) for act, want in zip(cell, exp))
