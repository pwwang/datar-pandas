# New bugs found while writing property tests

These issues were observed in the current checked-out code during property testing. Library code was not patched.

## 1. `bind_rows` raises on empty input frames

Minimal reproducer:

```python
from datar.dplyr import bind_rows
from datar.tibble import tibble

bind_rows(tibble(a=[], b=[]))
```

Expected: an empty tibble with columns `["a", "b"]` and zero rows.
Actual: `ValueError: No Categoricals to union`.

The same error occurs with multiple empty frames, for example
`bind_rows(tibble(a=[], b=[]), tibble(a=[], b=[]))`.
Separately, when the first frame is empty and the second is non-empty with reversed
column order, `bind_rows(tibble(a=[], b=[]), tibble(b=[1], a=[2]))` returns columns
`["b", "a"]` instead of preserving the first frame's `["a", "b"]` order.

## 2. Empty list inputs to `coalesce` raise `NameNonUniqueError`

Minimal reproducer:

```python
from datar.dplyr import coalesce

coalesce([], [])
```

Expected: an empty result (empty sequence) with no error.
Actual: `NameNonUniqueError: Names must be unique: []`.

The empty `Series` path (`coalesce(Series([], dtype=float), Series([], dtype=float))`)
returns an empty Series, so the failure is specific to empty list arguments.

## 3. Grouped `np.nanmean` and `np.nansum` propagate NaN

Minimal reproducer:

```python
import numpy as np
from datar import f
from datar.dplyr import group_by, mutate
from datar.tibble import tibble

df = tibble(g=["u", "u"], x=[0.0, float("nan")])
out = df >> group_by(f.g) >> mutate(
    m=np.nanmean(f.x),
    s=np.nansum(f.x),
)
```

Expected: `m == [0.0, 0.0]` and `s == [0.0, 0.0]`, matching numpy nan-reduction semantics.
Actual: `m == [nan, nan]` and `s == [nan, nan]`.
