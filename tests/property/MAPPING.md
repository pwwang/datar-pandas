# Mapping of historical fixes to property tests

- Repository: `datar-pandas`
- Branch: `property-tests`
- Base: `origin/master`
- Test command: `/home/pwwang/github/datar-pandas/.venv/bin/python -m pytest tests/property -p no:cacheprovider -o addopts="" -q`
- Property tests: 22
- Historical commits: 49 (32 mapped, 17 unmapped)

> Pre-fix buggy behaviour descriptions state what each test targets based on the historical fix; pre-fix verification is `pending` and no verification results are claimed here.

## Tests

### `tests/property/test_property_dplyr.py::test_any_of_preserves_requested_column_order`

- **Invariant:** select(any_of(requested)) keeps the first occurrence of each existing requested column in request order and silently ignores missing names.
- **Primary fix:** `da104a2ddd9fb43a852215f44a74d3dc99d9c65c` (2022-12-28, 🐛 Fix order of colnames for any_of (pwwang/datar#166))
- **Pre-fix commit:** `9eff55a39bd91fce46cc1eae1a5f3a1edb328e9f`
- **Pre-fix buggy behaviour the test should expose:** any_of returned columns in data order instead of the order requested by the user.
- **Related fix commits:**
  - `da104a2ddd9fb43a852215f44a74d3dc99d9c65c` (2022-12-28, 🐛 Fix order of colnames for any_of (pwwang/datar#166)) (primary)
  - `a8b82b9593830495ea629c8c7326e1a8c2b4c8fb` (2022-11-29, Fix all tests)

### `tests/property/test_property_dplyr.py::test_group_by_pandas_grouper`

- **Invariant:** group_by accepts a pandas.Grouper as a time-based grouping specification that exposes its key as a group variable, aggregates all rows, and rejects combined or conflicting grouping forms with ValueError.
- **Primary fix:** `3416495ca13297ad7ffdb976b626247b857656e7` (2025-10-26, feat: suport pandas.Grouper() for group_by (pwwang/datar#215))
- **Pre-fix commit:** `df06457d7d3ca526ac0c3244a850cdc5653ee0eb`
- **Pre-fix buggy behaviour the test should expose:** pandas.Grouper grouping specifications were rejected or not recognized by group_by.
- **Related fix commits:**
  - `3416495ca13297ad7ffdb976b626247b857656e7` (2025-10-26, feat: suport pandas.Grouper() for group_by (pwwang/datar#215)) (primary)

### `tests/property/test_property_dplyr.py::test_recode_factor_non_string_levels`

- **Invariant:** recode maps factor levels keyed by non-string values to replacement labels while preserving value order and ordered-factor metadata.
- **Primary fix:** `b26c3fa40d0fc80fce369976149ae4c964d01c86` (2025-10-26, fix: fix fct_recode and fct_collapse with ordered factor (pwwang/datar#216))
- **Pre-fix commit:** `52899c1318c294d400721bac01b6aacd820ed528`
- **Pre-fix buggy behaviour the test should expose:** recode/fct_recode rejected or mis-handled ordered factors with non-string level keys.
- **Related fix commits:**
  - `b26c3fa40d0fc80fce369976149ae4c964d01c86` (2025-10-26, fix: fix fct_recode and fct_collapse with ordered factor (pwwang/datar#216)) (primary)

### `tests/property/test_property_dplyr.py::test_reframe_semantics`

- **Invariant:** reframe returns an ungrouped tibble that applies each expression once per group and expands vector-valued results into multiple rows.
- **Primary fix:** `6d94e005fce8ac7aee672817a7d8b1aaa5bc37a6` (2025-07-30, feat: implement reframe (pwwang/datar#210))
- **Pre-fix commit:** `a89d877483254d9f38695e97f2a1901dbd9820aa`
- **Pre-fix buggy behaviour the test should expose:** reframe was missing or did not expand per-group vector results and return an ungrouped tibble.
- **Related fix commits:**
  - `6d94e005fce8ac7aee672817a7d8b1aaa5bc37a6` (2025-07-30, feat: implement reframe (pwwang/datar#210)) (primary)

### `tests/property/test_property_dplyr.py::test_rows_key_matching_duplicate_x_keys`

- **Invariant:** rows_update, rows_insert, and rows_insert(conflict="ignore") match y on the key against every matching x row when x keys repeat, leave x unmutated, and preserve row order and duplicates.
- **Primary fix:** `177c6b3cb6e262c5a8f5db9c1896e07bcb528e24` (2023-09-13, 👽️ [dplyr] Allow key in x to be not unique for `rows_update()` (pwwang/datar#188))
- **Pre-fix commit:** `05c95c2a573a39cb3630eb6d2404d224fde0855a`
- **Pre-fix buggy behaviour the test should expose:** rows_update and rows_insert assumed unique keys in x and failed or behaved inconsistently with duplicate x keys.
- **Related fix commits:**
  - `177c6b3cb6e262c5a8f5db9c1896e07bcb528e24` (2023-09-13, 👽️ [dplyr] Allow key in x to be not unique for `rows_update()` (pwwang/datar#188)) (primary)
  - `05c95c2a573a39cb3630eb6d2404d224fde0855a` (2023-09-13, 👽️ [dplyr] Allow key to be not unique for `rows_insert()` (pwwang/datar#188))
  - `e99d474376503a54f92559d132d6affd9f4b62b7` (2023-09-13, 👽️ Align rows_*() verbs to align with dplyr 1.1.3 (pwwang/datar#188))

### `tests/property/test_property_dplyr.py::test_slice_negative_n_and_prop`

- **Invariant:** negative n and negative prop in slice_head, slice_tail, slice_min, and slice_max keep max(ceil(total + n), 0) and max(ceil((1 + prop) * total), 0) rows respectively.
- **Primary fix:** `56a69ce2bd3420463f52f559f4891416811af3ba` (2023-04-12, ✨ [dplyr] Accept negative values for `n` and `prop` for `slice` family (tidyverse/dplyr#5961))
- **Pre-fix commit:** `b108cbcf52fcfa2e81c4f9d20e730b8f10c1e727`
- **Pre-fix buggy behaviour the test should expose:** negative n and prop values were rejected or computed the wrong number of rows in the slice family.
- **Related fix commits:**
  - `56a69ce2bd3420463f52f559f4891416811af3ba` (2023-04-12, ✨ [dplyr] Accept negative values for `n` and `prop` for `slice` family (tidyverse/dplyr#5961)) (primary)

### `tests/property/test_property_dplyr.py::test_mutate_keep_none_vs_transmute_order`

- **Invariant:** mutate(_keep="none") retains surviving original columns in data order while transmute orders kept grouping columns and mutated outputs by request order, without mutating the input.
- **Primary fix:** `b108cbcf52fcfa2e81c4f9d20e730b8f10c1e727` (2023-04-12, 👽️ [dplyr] Separate transmute() and mutate(_keep="none") (tidyverse/dplyr#6086))
- **Pre-fix commit:** `6059d20845bda755c6157024796a5faa32f9b055`
- **Pre-fix buggy behaviour the test should expose:** mutate(_keep="none") and transmute shared ordering/retention behavior instead of their distinct documented semantics.
- **Related fix commits:**
  - `b108cbcf52fcfa2e81c4f9d20e730b8f10c1e727` (2023-04-12, 👽️ [dplyr] Separate transmute() and mutate(_keep="none") (tidyverse/dplyr#6086)) (primary)
  - `76d80682303422e6c0f35eca33ba9a2dd0f0c00d` (2022-11-15, Fix most dplyr tests)

### `tests/property/test_property_dplyr.py::test_summarise_rowwise_is_silent`

- **Invariant:** summarising a rowwise tibble aggregates per row without logging an "ungrouped output" message and returns one summary row per input row.
- **Primary fix:** `6059d20845bda755c6157024796a5faa32f9b055` (2023-04-12, 🐛 [dplyr] Silence information summarise on rowwise df (tidyverse/dplyr#5837))
- **Pre-fix commit:** `1434a89ee718a966a975b76cc5dabcf71f113c05`
- **Pre-fix buggy behaviour the test should expose:** summarise on a rowwise data frame logged a spurious informational message about ungrouped output.
- **Related fix commits:**
  - `6059d20845bda755c6157024796a5faa32f9b055` (2023-04-12, 🐛 [dplyr] Silence information summarise on rowwise df (tidyverse/dplyr#5837)) (primary)

### `tests/property/test_property_dplyr.py::test_ntile_balanced_bins`

- **Invariant:** ntile produces contiguous, balanced, monotonically increasing bins covering 1 through min(n, length) and preserves NA positions.
- **Primary fix:** `7bd9a14a18555c5ba2a7262e485dddfe6ae19f8c` (2022-12-12, 🐛 Fix `ntile` non-balanced bins by using `pd.qcut`, instead of `pd.cut` (pwwang/datar#161))
- **Pre-fix commit:** `9907c30a9c4ea71d34cb82588fb3dbc6947623d0`
- **Pre-fix buggy behaviour the test should expose:** ntile used cut instead of quantile-based binning and could produce unbalanced bin sizes.
- **Related fix commits:**
  - `7bd9a14a18555c5ba2a7262e485dddfe6ae19f8c` (2022-12-12, 🐛 Fix `ntile` non-balanced bins by using `pd.qcut`, instead of `pd.cut` (pwwang/datar#161)) (primary)
  - `b722caa7dc7c16b451cb114cf1590194657117f0` (2022-12-12, ✅ Fix test for `ntile`)

### `tests/property/test_property_dplyr.py::test_pick_selects_columns`

- **Invariant:** pick selects requested columns, prefixes its output columns when used inside mutate, and raises ValueError when a grouping column is selected.
- **Primary fix:** `1423bd2a118de8ed0c067e32cc08c4bc273d09e7` (2023-10-06, ✨ Add pick and case_match (pwwang/datar#189))
- **Pre-fix commit:** `5e53517281c59dd502821886745eaf159ee1a5eb`
- **Pre-fix buggy behaviour the test should expose:** pick was unavailable or did not enforce column selection and grouping-column restrictions.
- **Related fix commits:**
  - `1423bd2a118de8ed0c067e32cc08c4bc273d09e7` (2023-10-06, ✨ Add pick and case_match (pwwang/datar#189)) (primary)

### `tests/property/test_property_dplyr.py::test_consecutive_id_runs`

- **Invariant:** consecutive_id assigns incrementing ids that change only when the current value differs from the immediately preceding value.
- **Primary fix:** `5e53517281c59dd502821886745eaf159ee1a5eb` (2023-10-06, ✨ Add consecutive_id (pwwang/datar#189))
- **Pre-fix commit:** `87698b30c60bebddcef98264f6aeca18b0feabbf`
- **Pre-fix buggy behaviour the test should expose:** consecutive_id was unavailable or did not increment ids at run boundaries.
- **Related fix commits:**
  - `5e53517281c59dd502821886745eaf159ee1a5eb` (2023-10-06, ✨ Add consecutive_id (pwwang/datar#189)) (primary)

### `tests/property/test_property_dplyr.py::test_symdiff_set_algebra`

- **Invariant:** symdiff returns the deduplicated symmetric difference of its inputs for both vectors and data frames.
- **Primary fix:** `87698b30c60bebddcef98264f6aeca18b0feabbf` (2023-10-05, ✨ Add symdiff (pwwang/datar#189))
- **Pre-fix commit:** `e99d474376503a54f92559d132d6affd9f4b62b7`
- **Pre-fix buggy behaviour the test should expose:** symdiff was unavailable or did not implement deduplicated symmetric difference set algebra.
- **Related fix commits:**
  - `87698b30c60bebddcef98264f6aeca18b0feabbf` (2023-10-05, ✨ Add symdiff (pwwang/datar#189)) (primary)

### `tests/property/test_property_dplyr.py::test_cross_join_cartesian`

- **Invariant:** cross_join returns the full cartesian product with suffix-disambiguated overlapping columns and concatenates non-overlapping columns in input order.
- **Primary fix:** `07e73a5ce784f339abeafb7a16d8961b61254cfe` (2023-10-06, ✨ Add cross_join (pwwang/datar#189))
- **Pre-fix commit:** `1423bd2a118de8ed0c067e32cc08c4bc273d09e7`
- **Pre-fix buggy behaviour the test should expose:** cross_join was unavailable or did not produce the full cartesian product with expected suffixes.
- **Related fix commits:**
  - `07e73a5ce784f339abeafb7a16d8961b61254cfe` (2023-10-06, ✨ Add cross_join (pwwang/datar#189)) (primary)

### `tests/property/test_property_dplyr.py::test_bind_rows_cols_and_tibble_metadata`

- **Invariant:** bind_rows concatenates frames in input order preserving the first frame column order, bind_cols appends mapping columns, and Tibble construction, copy, and iloc preserve Tibble metadata without mutating inputs.
- **Primary fix:** `37fb594730a3605c2ebee9bef59b7e65ea80725c` (2022-11-14, Fix all tibble tests)
- **Pre-fix commit:** `3e0aeabdf97e53b7b481bddfb19abca75e6dec74`
- **Pre-fix buggy behaviour the test should expose:** bind_rows, bind_cols, and Tibble construction or slicing lost metadata, mishandled mappings, or failed on ordinary inputs.
- **Related fix commits:**
  - `37fb594730a3605c2ebee9bef59b7e65ea80725c` (2022-11-14, Fix all tibble tests) (primary)
  - `aeb040b932af1cf4dfee5733ce936f6d7281ef44` (2022-11-14, Fix dplyr.bind_rows/bind_cols)
  - `a7fb1eca93bf033b24f16f1ee06daece91bf0504` (2024-01-22, chore: fix deprecation of construct Tibble from manager (pandas 2.2+))

### `tests/property/test_property_dplyr.py::test_coalesce_first_non_missing`

- **Invariant:** coalesce returns elementwise the first non-missing value across arguments, leaving inputs unchanged and propagating missingness when all arguments are missing.
- **Primary fix:** `71f49eff6944ef74e13b8d42ffb2ff35fb9c5936` (2022-11-14, Fix dplyr.coalesce)
- **Pre-fix commit:** `aeb040b932af1cf4dfee5733ce936f6d7281ef44`
- **Pre-fix buggy behaviour the test should expose:** coalesce did not select the first non-missing value elementwise across all arguments.
- **Related fix commits:**
  - `71f49eff6944ef74e13b8d42ffb2ff35fb9c5936` (2022-11-14, Fix dplyr.coalesce) (primary)

### `tests/property/test_property_core.py::test_grouped_verbs_use_grouper_api`

- **Invariant:** grouped mutate, summarise, and filter operate per group using the current pandas grouper API and preserve per-row and per-group ordering and values.
- **Primary fix:** `028d27255944df58aa0fcc0ebfa16e6d2b756ab5` (2024-03-04, fix: use `_grouper` instead of `grouper` to dismiss depr warnings starting pandas 2.2.1)
- **Pre-fix commit:** `daaf8fda9eff38e7c32100db37f902dd1dd211a5`
- **Pre-fix buggy behaviour the test should expose:** grouped verbs accessed the deprecated or missing pandas grouper attribute instead of the supported grouper API.
- **Related fix commits:**
  - `028d27255944df58aa0fcc0ebfa16e6d2b756ab5` (2024-03-04, fix: use `_grouper` instead of `grouper` to dismiss depr warnings starting pandas 2.2.1) (primary)
  - `4651dc52773af5708509dd3056a2adaed0311847` (2024-03-04, fix: use _grouper for pandas < 2.2)
  - `85f8e5ce3562b9d607e24be4e97bdc8a812751e2` (2022-11-15, Fix a set of dplyr tests)

### `tests/property/test_property_core.py::test_agg_result_compatible_order_insensitive_multiindex`

- **Invariant:** aggregation-result compatibility accepts a MultiIndex group result whose level order is reversed relative to the grouper result index whenever sizes differ across levels.
- **Primary fix:** `df06457d7d3ca526ac0c3244a850cdc5653ee0eb` (2025-10-26, fix: handle MultiIndex in _agg_result_compatible (pwwang/datar#214))
- **Pre-fix commit:** `b26c3fa40d0fc80fce369976149ae4c964d01c86`
- **Pre-fix buggy behaviour the test should expose:** _agg_result_compatible mishandled MultiIndex group results whose level order differed from the grouper result index.
- **Related fix commits:**
  - `df06457d7d3ca526ac0c3244a850cdc5653ee0eb` (2025-10-26, fix: handle MultiIndex in _agg_result_compatible (pwwang/datar#214)) (primary)

### `tests/property/test_property_core.py::test_grouped_numpy_nan_reductions`

- **Invariant:** numpy nan reductions and ufunc transforms applied to a grouped series evaluate per group and preserve each row group-aligned result.
- **Primary fix:** `f2ba537bd4e8953370bf99f89af9d02f36521234` (2023-10-10, Bump datar to 0.15.3 to make np.nanmean and alike work on groupby (#65))
- **Pre-fix commit:** `1d9f2163eb3d2c16deafd2e5772d938dd84f5ea0`
- **Pre-fix buggy behaviour the test should expose:** numpy nan reductions such as np.nanmean and np.nansum failed when applied to a grouped series.
- **Related fix commits:**
  - `f2ba537bd4e8953370bf99f89af9d02f36521234` (2023-10-10, Bump datar to 0.15.3 to make np.nanmean and alike work on groupby (#65)) (primary)

### `tests/property/test_property_core.py::test_quantile_linear_interpolation`

- **Invariant:** quantile matches numpy linear-interpolation quantiles for scalar and vector probabilities, both ungrouped and per group.
- **Primary fix:** `c575af49249666de140ecc2c5bd69879fa4f8b50` (2022-12-02, Fix quantile)
- **Pre-fix commit:** `60f9aff37f1a1bf00c159d6f4c5f99a568eee325`
- **Pre-fix buggy behaviour the test should expose:** quantile used incorrect interpolation or failed for scalar/vector probabilities and grouped data.
- **Related fix commits:**
  - `c575af49249666de140ecc2c5bd69879fa4f8b50` (2022-12-02, Fix quantile) (primary)

### `tests/property/test_property_core.py::test_grouped_string_accessor_preserves_order`

- **Invariant:** grouped pandas accessor method calls transform every group and return values in group first-appearance order with each group elements in original relative order.
- **Primary fix:** `3160aafee4c2a0b5336f5008643b94464da64d99` (2022-12-01, Fix tests)
- **Pre-fix commit:** `96a758c6c4279c1bfd662b98dc5935472acd85b4`
- **Pre-fix buggy behaviour the test should expose:** grouped string accessor method calls lost or misordered elements when dropping group index levels.
- **Related fix commits:**
  - `3160aafee4c2a0b5336f5008643b94464da64d99` (2022-12-01, Fix tests) (primary)

### `tests/property/test_property_core.py::test_arrange_sorts_and_preserves_rows`

- **Invariant:** arrange sorts rows by the requested expression in nondecreasing order while preserving the multiset of rows and total row count.
- **Primary fix:** `49836fb5b30126c6bd15df7e2cec7bdfd85c4f7d` (2022-11-14, Fix for across and arrange)
- **Pre-fix commit:** `37fb594730a3605c2ebee9bef59b7e65ea80725c`
- **Pre-fix buggy behaviour the test should expose:** arrange did not dispatch to the pandas backend correctly or did not sort rows as requested.
- **Related fix commits:**
  - `49836fb5b30126c6bd15df7e2cec7bdfd85c4f7d` (2022-11-14, Fix for across and arrange) (primary)

### `tests/property/test_property_tidyr.py::test_pivot_wider_duplicate_keys_list_columns`

- **Invariant:** pivot_wider with duplicate (id, name) keys emits a warning and list-column cells that preserve all values per key including missing sentinels.
- **Primary fix:** `9de5dc6d49aa076aa3f11c2d69a3fba9f85af297` (2026-12-01, audit: pandas 3.1 support, wider CI matrix, dependency refresh (#1))
- **Pre-fix commit:** `c672c54859fe2e9cd4ac18b871bc73d1ad1fc983`
- **Pre-fix buggy behaviour the test should expose:** pivot_wider failed to warn and keep list-columns for duplicate keys or lost/leaked missing sentinels inside those cells.
- **Related fix commits:**
  - `9de5dc6d49aa076aa3f11c2d69a3fba9f85af297` (2026-12-01, audit: pandas 3.1 support, wider CI matrix, dependency refresh (#1)) (primary)
  - `9a1e6ebd74b84c1a3b385316e3ec6eac1e6d31d7` (2022-11-15, Fix all tidyr tests)

## Commits

| SHA | Date | Module | Subject | Test / Reason |
| --- | --- | --- | --- | --- |
| `9de5dc6d49aa076aa3f11c2d69a3fba9f85af297` | 2026-12-01 | `datar_pandas/api/tidyr/pivot_wide.py` | audit: pandas 3.1 support, wider CI matrix, dependency refresh (#1) | `tests/property/test_property_tidyr.py::test_pivot_wider_duplicate_keys_list_columns` |
| `d05b5d212e6e264cf5971394d8d69f3a573cf59a` | 2026-04-15 | `datar_pandas/__init__.py` | style: fix type annotation issues | typing/lint/style only - no runtime change |
| `3416495ca13297ad7ffdb976b626247b857656e7` | 2025-10-26 | `datar_pandas/api/dplyr/group_by.py` | feat: suport pandas.Grouper() for group_by (pwwang/datar#215) | `tests/property/test_property_dplyr.py::test_group_by_pandas_grouper` |
| `df06457d7d3ca526ac0c3244a850cdc5653ee0eb` | 2025-10-26 | `datar_pandas/broadcast.py` | fix: handle MultiIndex in _agg_result_compatible (pwwang/datar#214) | `tests/property/test_property_core.py::test_agg_result_compatible_order_insensitive_multiindex` |
| `b26c3fa40d0fc80fce369976149ae4c964d01c86` | 2025-10-26 | `datar_pandas/api/dplyr/recode.py` | fix: fix fct_recode and fct_collapse with ordered factor (pwwang/datar#216) | `tests/property/test_property_dplyr.py::test_recode_factor_non_string_levels` |
| `af88dfaf7820dbd9848f1b13ff461ab71a4c5111` | 2025-07-30 | - | fix: update gamma test for Python version compatibility | tests only - gamma test Python-version compatibility update |
| `6d94e005fce8ac7aee672817a7d8b1aaa5bc37a6` | 2025-07-30 | `datar_pandas/api/dplyr/reframe.py` | feat: implement reframe (pwwang/datar#210) | `tests/property/test_property_dplyr.py::test_reframe_semantics` |
| `4651dc52773af5708509dd3056a2adaed0311847` | 2024-03-04 | `datar_pandas/utils.py` | fix: use _grouper for pandas < 2.2 | `tests/property/test_property_core.py::test_grouped_verbs_use_grouper_api` |
| `028d27255944df58aa0fcc0ebfa16e6d2b756ab5` | 2024-03-04 | `datar_pandas/api/dplyr/group_data.py` | fix: use `_grouper` instead of `grouper` to dismiss depr warnings starting pandas 2.2.1 | `tests/property/test_property_core.py::test_grouped_verbs_use_grouper_api` |
| `daaf8fda9eff38e7c32100db37f902dd1dd211a5` | 2024-03-04 | - | deps: bump pdtypes to 0.2.3 (fixing #208) | dependency bump only - no runtime code change |
| `385c86cf66394fed2fcb40528ba7e64724c54f53` | 2024-01-23 | `datar_pandas/pandas.py` | fix: fix future.no_silent_downcasting not existing in options of pandas < 2.2 | pandas-version-specific compatibility guard for pandas < 2.2 - no runtime change on installed pandas 3.1 |
| `147f207b408f41f653d166d4ca7878a8b905cf8b` | 2024-01-22 | - | test: fix union not keeping original key order | tests only - union test key-order fix |
| `a7fb1eca93bf033b24f16f1ee06daece91bf0504` | 2024-01-22 | `datar_pandas/tibble.py` | chore: fix deprecation of construct Tibble from manager (pandas 2.2+) | `tests/property/test_property_dplyr.py::test_bind_rows_cols_and_tibble_metadata` |
| `f2ba537bd4e8953370bf99f89af9d02f36521234` | 2023-10-10 | `datar_pandas/api/misc.py` | Bump datar to 0.15.3 to make np.nanmean and alike work on groupby (#65) | `tests/property/test_property_core.py::test_grouped_numpy_nan_reductions` |
| `a48dacad497e76c8210585f965b3ba1c5281ac07` | 2023-10-07 | - | 💚 Fix CI build | CI configuration only - no runtime change |
| `d29b46128b72f9fdfda5ab4dc71a62455150bb47` | 2023-10-07 | - | 💚 Fix CI build | CI configuration only - no runtime change |
| `07e73a5ce784f339abeafb7a16d8961b61254cfe` | 2023-10-06 | `datar_pandas/api/dplyr/join.py` | ✨ Add cross_join (pwwang/datar#189) | `tests/property/test_property_dplyr.py::test_cross_join_cartesian` |
| `1423bd2a118de8ed0c067e32cc08c4bc273d09e7` | 2023-10-06 | `datar_pandas/api/dplyr/pick.py` | ✨ Add pick and case_match (pwwang/datar#189) | `tests/property/test_property_dplyr.py::test_pick_selects_columns` |
| `5e53517281c59dd502821886745eaf159ee1a5eb` | 2023-10-06 | `datar_pandas/api/dplyr/funs.py` | ✨ Add consecutive_id (pwwang/datar#189) | `tests/property/test_property_dplyr.py::test_consecutive_id_runs` |
| `87698b30c60bebddcef98264f6aeca18b0feabbf` | 2023-10-05 | `datar_pandas/api/dplyr/sets.py` | ✨ Add symdiff (pwwang/datar#189) | `tests/property/test_property_dplyr.py::test_symdiff_set_algebra` |
| `e99d474376503a54f92559d132d6affd9f4b62b7` | 2023-09-13 | `datar_pandas/api/dplyr/rows.py` | 👽️ Align rows_*() verbs to align with dplyr 1.1.3 (pwwang/datar#188) | `tests/property/test_property_dplyr.py::test_rows_key_matching_duplicate_x_keys` |
| `177c6b3cb6e262c5a8f5db9c1896e07bcb528e24` | 2023-09-13 | `datar_pandas/api/dplyr/rows.py` | 👽️ [dplyr] Allow key in x to be not unique for `rows_update()` (pwwang/datar#188) | `tests/property/test_property_dplyr.py::test_rows_key_matching_duplicate_x_keys` |
| `05c95c2a573a39cb3630eb6d2404d224fde0855a` | 2023-09-13 | `datar_pandas/api/dplyr/rows.py` | 👽️ [dplyr] Allow key to be not unique for `rows_insert()` (pwwang/datar#188) | `tests/property/test_property_dplyr.py::test_rows_key_matching_duplicate_x_keys` |
| `209f6c632326acc91d5a690b6fd9d757dd8ed1bf` | 2023-08-11 | - | Update conftest.py to fix tests | tests only - conftest update |
| `56a69ce2bd3420463f52f559f4891416811af3ba` | 2023-04-12 | `datar_pandas/api/dplyr/slice_.py` | ✨ [dplyr] Accept negative values for `n` and `prop` for `slice` family (tidyverse/dplyr#5961) | `tests/property/test_property_dplyr.py::test_slice_negative_n_and_prop` |
| `b108cbcf52fcfa2e81c4f9d20e730b8f10c1e727` | 2023-04-12 | `datar_pandas/api/dplyr/mutate.py` | 👽️ [dplyr] Separate transmute() and mutate(_keep="none") (tidyverse/dplyr#6086) | `tests/property/test_property_dplyr.py::test_mutate_keep_none_vs_transmute_order` |
| `6059d20845bda755c6157024796a5faa32f9b055` | 2023-04-12 | `datar_pandas/api/dplyr/summarise.py` | 🐛 [dplyr] Silence information summarise on rowwise df (tidyverse/dplyr#5837) | `tests/property/test_property_dplyr.py::test_summarise_rowwise_is_silent` |
| `274ef4693ba546e5386e7a50053706d243052ebd` | 2023-03-06 | `datar_pandas/api/dplyr/funs.py` | 🚨 Fix linting issue | typing/lint/style only - no runtime change |
| `da104a2ddd9fb43a852215f44a74d3dc99d9c65c` | 2022-12-28 | `datar_pandas/api/dplyr/tidyselect.py` | 🐛 Fix order of colnames for any_of (pwwang/datar#166) | `tests/property/test_property_dplyr.py::test_any_of_preserves_requested_column_order` |
| `b722caa7dc7c16b451cb114cf1590194657117f0` | 2022-12-12 | `datar_pandas/api/dplyr/_rank.py` | ✅ Fix test for `ntile` | `tests/property/test_property_dplyr.py::test_ntile_balanced_bins` |
| `7bd9a14a18555c5ba2a7262e485dddfe6ae19f8c` | 2022-12-12 | `datar_pandas/api/dplyr/_rank.py` | 🐛 Fix `ntile` non-balanced bins by using `pd.qcut`, instead of `pd.cut` (pwwang/datar#161) | `tests/property/test_property_dplyr.py::test_ntile_balanced_bins` |
| `c575af49249666de140ecc2c5bd69879fa4f8b50` | 2022-12-02 | `datar_pandas/api/base/arithm.py` | Fix quantile | `tests/property/test_property_core.py::test_quantile_linear_interpolation` |
| `b2bc7bcb836b89b4ef6b26f4b0733bab39b1d058` | 2022-12-02 | `datar_pandas/api/base/asis.py` | Fix gf.obj for modin (which uses gf._df) | modin runtime unavailable - change only affects modin backend object access |
| `3160aafee4c2a0b5336f5008643b94464da64d99` | 2022-12-01 | `datar_pandas/api/other.py` | Fix tests | `tests/property/test_property_core.py::test_grouped_string_accessor_preserves_order` |
| `d9d94e643e42e2fcaff0b8771bd27b81947ae8f7` | 2022-12-01 | - | Fix CI | CI configuration only - no runtime change |
| `66ae80bd073161dfcb5225d70bd453496b7669d2` | 2022-12-01 | - | Fix CI | CI configuration only - no runtime change |
| `c7159ff9fc46bd7d9f119810f003eb59396a36fd` | 2022-12-01 | `datar_pandas/typing.py` | Fix 'type' object is not subscriptable | typing-only fix for older Python/numpy np.ndarray subscription - no runtime behavior change |
| `505fa12de07a3192508410a3696386c968c0ebae` | 2022-12-01 | - | Fix CI | CI configuration only - no runtime change |
| `5e60b1466daef1518dbc9a6b97dbda804977c8fd` | 2022-12-01 | - | Fix CI | build/packaging configuration only - no runtime change |
| `44793303db1b872319355a97d87ea3bad281e0ec` | 2022-12-01 | - | Fix CI | CI configuration only - no runtime change |
| `5906726eca3ec5744bc204a71b3d88e31c6292db` | 2022-12-01 | - | Fix CI | CI configuration only - no runtime change |
| `a8b82b9593830495ea629c8c7326e1a8c2b4c8fb` | 2022-11-29 | `datar_pandas/api/dplyr/tidyselect.py` | Fix all tests | `tests/property/test_property_dplyr.py::test_any_of_preserves_requested_column_order` |
| `9a1e6ebd74b84c1a3b385316e3ec6eac1e6d31d7` | 2022-11-15 | `datar_pandas/api/tidyr/pivot_wide.py` | Fix all tidyr tests | `tests/property/test_property_tidyr.py::test_pivot_wider_duplicate_keys_list_columns` |
| `76d80682303422e6c0f35eca33ba9a2dd0f0c00d` | 2022-11-15 | `datar_pandas/api/dplyr/mutate.py` | Fix most dplyr tests | `tests/property/test_property_dplyr.py::test_mutate_keep_none_vs_transmute_order` |
| `85f8e5ce3562b9d607e24be4e97bdc8a812751e2` | 2022-11-15 | `datar_pandas/api/dplyr/group_by.py` | Fix a set of dplyr tests | `tests/property/test_property_core.py::test_grouped_verbs_use_grouper_api` |
| `71f49eff6944ef74e13b8d42ffb2ff35fb9c5936` | 2022-11-14 | `datar_pandas/api/dplyr/funs.py` | Fix dplyr.coalesce | `tests/property/test_property_dplyr.py::test_coalesce_first_non_missing` |
| `aeb040b932af1cf4dfee5733ce936f6d7281ef44` | 2022-11-14 | `datar_pandas/api/dplyr/bind.py` | Fix dplyr.bind_rows/bind_cols | `tests/property/test_property_dplyr.py::test_bind_rows_cols_and_tibble_metadata` |
| `49836fb5b30126c6bd15df7e2cec7bdfd85c4f7d` | 2022-11-14 | `datar_pandas/api/dplyr/arrange.py` | Fix for across and arrange | `tests/property/test_property_core.py::test_arrange_sorts_and_preserves_rows` |
| `37fb594730a3605c2ebee9bef59b7e65ea80725c` | 2022-11-14 | `datar_pandas/api/dplyr/bind.py` | Fix all tibble tests | `tests/property/test_property_dplyr.py::test_bind_rows_cols_and_tibble_metadata` |

## New bugs discovered

While writing these tests a bug in the current code was found and is documented with a minimal reproducer in `tests/property/NEW_BUGS.md`; library code was not patched here:

- 1. `bind_rows` raises on empty input frames

## Pre-fix verification (parent run)

Each test's `pre_fix_commit` was checked out in a temporary git worktree, `tests/property/` was copied there, and the test was run with the repository venv (`PYTHONPATH=<worktree>`). "failed" = an assertion failed on pre-fix code; "errored" = collection/import error because a symbol or API used by the test did not exist yet at the pre-fix commit. Raw results: `tests/property/verification.json`.

| test nodeid | pre-fix commit | result at pre-fix | observed |
|---|---|---|---|
| `tests/property/test_property_dplyr.py::test_any_of_preserves_requested_column_order` | `9eff55a39bd91fce46cc1eae1a5f3a1edb328e9f` | errored at pre-fix |  |
| `tests/property/test_property_dplyr.py::test_group_by_pandas_grouper` | `df06457d7d3ca526ac0c3244a850cdc5653ee0eb` | failed (assertion) at pre-fix | E     Use -v to get more diff |
| `tests/property/test_property_dplyr.py::test_recode_factor_non_string_levels` | `52899c1318c294d400721bac01b6aacd820ed528` | failed (assertion) at pre-fix | E       # The test always failed when commented parts were varied together. |
| `tests/property/test_property_dplyr.py::test_reframe_semantics` | `a89d877483254d9f38695e97f2a1901dbd9820aa` | failed (assertion) at pre-fix | raise ContextError( |
| `tests/property/test_property_dplyr.py::test_rows_key_matching_duplicate_x_keys` | `05c95c2a573a39cb3630eb6d2404d224fde0855a` | failed (assertion) at pre-fix | E       # The test always failed when commented parts were varied together. |
| `tests/property/test_property_dplyr.py::test_slice_negative_n_and_prop` | `b108cbcf52fcfa2e81c4f9d20e730b8f10c1e727` | errored at pre-fix |  |
| `tests/property/test_property_dplyr.py::test_mutate_keep_none_vs_transmute_order` | `6059d20845bda755c6157024796a5faa32f9b055` | errored at pre-fix |  |
| `tests/property/test_property_dplyr.py::test_summarise_rowwise_is_silent` | `1434a89ee718a966a975b76cc5dabcf71f113c05` | errored at pre-fix |  |
| `tests/property/test_property_dplyr.py::test_ntile_balanced_bins` | `9907c30a9c4ea71d34cb82588fb3dbc6947623d0` | errored at pre-fix | INTERNALERROR> KeyError: 'use_modin' |
| `tests/property/test_property_dplyr.py::test_pick_selects_columns` | `5e53517281c59dd502821886745eaf159ee1a5eb` | failed (assertion) at pre-fix | E   Failing test case: test_pick_selects_columns( |
| `tests/property/test_property_dplyr.py::test_consecutive_id_runs` | `87698b30c60bebddcef98264f6aeca18b0feabbf` | failed (assertion) at pre-fix | raise _NotImplementedByCurrentBackendError("consecutive_id", x) |
| `tests/property/test_property_dplyr.py::test_symdiff_set_algebra` | `e99d474376503a54f92559d132d6affd9f4b62b7` | failed (assertion) at pre-fix | E   datar.core.utils.NotImplementedByCurrentBackendError: 'symdiff' (data type: list, backends: numpy, pandas) |
| `tests/property/test_property_dplyr.py::test_cross_join_cartesian` | `1423bd2a118de8ed0c067e32cc08c4bc273d09e7` | failed (assertion) at pre-fix | datar.core.utils.NotImplementedByCurrentBackendError: 'cross_join' (data type: Tibble, backends: numpy, pandas) |
| `tests/property/test_property_dplyr.py::test_bind_rows_cols_and_tibble_metadata` | `3e0aeabdf97e53b7b481bddfb19abca75e6dec74` | errored at pre-fix | INTERNALERROR> KeyError: 'import_names_conflict' |
| `tests/property/test_property_dplyr.py::test_coalesce_first_non_missing` | `aeb040b932af1cf4dfee5733ce936f6d7281ef44` | errored at pre-fix | INTERNALERROR> KeyError: 'import_names_conflict' |
| `tests/property/test_property_core.py::test_grouped_verbs_use_grouper_api` | `daaf8fda9eff38e7c32100db37f902dd1dd211a5` | failed (assertion) at pre-fix | raise AttributeError( |
| `tests/property/test_property_core.py::test_agg_result_compatible_order_insensitive_multiindex` | `b26c3fa40d0fc80fce369976149ae4c964d01c86` | PASSED at pre-fix (not demonstrated) | passed at the parent of df06457d in 4 attempts: the compatibility branch only triggers for MultiIndex group results with differing level sizes; the generated ca |
| `tests/property/test_property_core.py::test_grouped_numpy_nan_reductions` | `1d9f2163eb3d2c16deafd2e5772d938dd84f5ea0` | failed (assertion) at pre-fix | raise AttributeError( |
| `tests/property/test_property_core.py::test_quantile_linear_interpolation` | `60f9aff37f1a1bf00c159d6f4c5f99a568eee325` | errored at pre-fix | INTERNALERROR> KeyError: 'use_modin' |
| `tests/property/test_property_core.py::test_grouped_string_accessor_preserves_order` | `96a758c6c4279c1bfd662b98dc5935472acd85b4` | errored at pre-fix | INTERNALERROR> KeyError: 'use_modin' |
| `tests/property/test_property_core.py::test_arrange_sorts_and_preserves_rows` | `37fb594730a3605c2ebee9bef59b7e65ea80725c` | errored at pre-fix | INTERNALERROR> KeyError: 'import_names_conflict' |
| `tests/property/test_property_tidyr.py::test_pivot_wider_duplicate_keys_list_columns` | `c672c54859fe2e9cd4ac18b871bc73d1ad1fc983` | failed (assertion) at pre-fix | E   Failing test case: test_pivot_wider_duplicate_keys_list_columns( |

Summary: 22 mapped tests; PASSED: 1, errored: 10, failed (assertion): 11.
