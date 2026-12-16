# Implicit invariants — `datar-pandas`

Scope: `datar-pandas` shared utilities. This slice covers the pure helpers in `utils.py`/`common.py`; the large verb surface was not audited exhaustively (listed as unverified where relevant).

Status legend: **proven** = step-by-step argument from cited lines (plus tests where noted); **argued-only** = argued from cited lines and/or a bounded hypothesis search, not a proof; **counterexample found** = minimized failing case saved as an `xfail` test in `tests/test_invariants.py`; **unverified** = not established.

| ID | Invariant | Location | Status | Opt-relevant | Evidence |
|----|-----------|----------|--------|--------------|----------|
| INV-1 | `dict_get` finds a value stored under a NaN key when queried with a different NaN object | `datar_pandas/utils.py:105-117` | proven | No | Argument: on KeyError, if `is_null(key)` is truthy it scans `d.items()` for an item whose key `is_null` and returns its value (109-113); if none or key not NA, returns default or re-raises `KeyError` (115-116). Deterministic test `test_dict_get_nan_key`. |
| INV-2 | `dict_get(d, key, default)` equals normal mapping lookup for non-NaN keys, and returns `default` for missing keys (raised if default omitted) | `datar_pandas/utils.py:105-117` | proven | No | Argument: fast path is `d[key]` (108); on KeyError non-NA key skips the NaN scan because `bool(is_null(key))` is False (110), then returns default or re-raises. Passing hypothesis test `test_dict_get_matches_mapping` (100 examples). |
| INV-3 | `_parse_pandas_version` orders by the first three numeric dot components and pads missing components with 0 | `datar_pandas/utils.py:33-47` | proven | No | Argument: strips '+'/'-' suffixes (40), matches leading `\d+` per component (43-44), pads to 3 (45-46). Passing hypothesis test `test_parse_pandas_version` (100 examples of numeric strings). |
| INV-4 | `name_of` returns a `str` of bounded length for non-Series/DataFrame values (textwrap.shorten width 16), but Series/DataFrame preserve their `.name` (which may be `None`) | `datar_pandas/utils.py:70-79` | argued-only | No | Argument: generic implementation uses `str(value)` + `textwrap.shorten(..., 16)` (72-74); registered Series/SeriesGroupBy return `.name`/underlying name (77-78) and DataFrame returns None (79) without string conversion — so the output type is `Any`, not always `str`. Flagged as an implicit type-contract inconsistency (argued-only; no failing test asserted). |
| INV-5 | The verb/API surface (dplyr/tidyr/tibble/forcats) was not exhaustively searched for invariants | `datar_pandas/api/** (95 modules)` | unverified | No | Not covered by this pass; only `utils.py`/`common.py` were audited. Listed honestly as unverified for the next pass. |

## Details
### INV-1
- Invariant: `dict_get` finds a value stored under a NaN key when queried with a different NaN object
- Location: `datar_pandas/utils.py:105-117`
- Status: **proven**
- Optimization relevance: No
- Evidence: Argument: on KeyError, if `is_null(key)` is truthy it scans `d.items()` for an item whose key `is_null` and returns its value (109-113); if none or key not NA, returns default or re-raises `KeyError` (115-116). Deterministic test `test_dict_get_nan_key`.

### INV-2
- Invariant: `dict_get(d, key, default)` equals normal mapping lookup for non-NaN keys, and returns `default` for missing keys (raised if default omitted)
- Location: `datar_pandas/utils.py:105-117`
- Status: **proven**
- Optimization relevance: No
- Evidence: Argument: fast path is `d[key]` (108); on KeyError non-NA key skips the NaN scan because `bool(is_null(key))` is False (110), then returns default or re-raises. Passing hypothesis test `test_dict_get_matches_mapping` (100 examples).

### INV-3
- Invariant: `_parse_pandas_version` orders by the first three numeric dot components and pads missing components with 0
- Location: `datar_pandas/utils.py:33-47`
- Status: **proven**
- Optimization relevance: No
- Evidence: Argument: strips '+'/'-' suffixes (40), matches leading `\d+` per component (43-44), pads to 3 (45-46). Passing hypothesis test `test_parse_pandas_version` (100 examples of numeric strings).

### INV-4
- Invariant: `name_of` returns a `str` of bounded length for non-Series/DataFrame values (textwrap.shorten width 16), but Series/DataFrame preserve their `.name` (which may be `None`)
- Location: `datar_pandas/utils.py:70-79`
- Status: **argued-only**
- Optimization relevance: No
- Evidence: Argument: generic implementation uses `str(value)` + `textwrap.shorten(..., 16)` (72-74); registered Series/SeriesGroupBy return `.name`/underlying name (77-78) and DataFrame returns None (79) without string conversion — so the output type is `Any`, not always `str`. Flagged as an implicit type-contract inconsistency (argued-only; no failing test asserted).

### INV-5
- Invariant: The verb/API surface (dplyr/tidyr/tibble/forcats) was not exhaustively searched for invariants
- Location: `datar_pandas/api/** (95 modules)`
- Status: **unverified**
- Optimization relevance: No
- Evidence: Not covered by this pass; only `utils.py`/`common.py` were audited. Listed honestly as unverified for the next pass.
