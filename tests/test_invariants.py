import pytest
from hypothesis import given, settings, strategies as st

from datar_pandas.utils import dict_get, _parse_pandas_version, name_of
from datar_numpy.utils import Version


@given(st.dictionaries(st.text(max_size=5), st.integers(), max_size=5), st.text(max_size=3), st.integers())
@settings(max_examples=100, deadline=None)
def test_dict_get_matches_mapping(d, key, default):
    if key in d:
        assert dict_get(d, key, default) == d[key]
    else:
        assert dict_get(d, key, default) == default


def test_dict_get_nan_key():
    nan = float("nan")
    d = {nan: "hit", "x": 1}
    assert dict_get(d, float("nan"), "miss") == "hit"
    assert dict_get(d, "y", "miss") == "miss"
    with pytest.raises(KeyError):
        dict_get(d, "y")


@given(st.lists(st.tuples(st.integers(0, 99), st.integers(0, 99), st.integers(0, 99)), min_size=1, max_size=3))
@settings(max_examples=100, deadline=None)
def test_parse_pandas_version(parts):
    release = ".".join(f"{a}.{b}" for a, b in [(p[0], p[1]) for p in parts]) + f".{parts[-1][2]}"
    # simpler: three numeric components
    s = f"{parts[0][0]}.{parts[0][1]}.{parts[0][2]}"
    assert _parse_pandas_version(s) == (parts[0][0], parts[0][1], parts[0][2])
    assert _parse_pandas_version(s + "rc1") == (parts[0][0], parts[0][1], parts[0][2])
    assert _parse_pandas_version(s + "+4.g1dfc98e16a") == (parts[0][0], parts[0][1], parts[0][2])


def test_name_of_truncates_long_generic_values():
    assert len(name_of("x" * 100)) <= 16
