"""Pivot data from long to wide"""

import warnings
from typing import Any, Callable, List, Mapping, Optional, Union, cast

import numpy as np
from datar.apis.base import identity
from datar.apis.tidyr import pivot_wider

from ... import pandas as pd
from ...pandas import DataFrame, Index
from ...common import is_scalar
from ...contexts import Context
from ...utils import NA_integer_, vars_select, meta_kwargs
from ...tibble import reconstruct_tibble
from ..dplyr.group_by import ungroup


meta_pd = cast(Any, meta_kwargs)

ROWID_COLUMN = "_PIVOT_ROWID_"


def _restore_na(value: Any) -> Any:
    """Turn the NA sentinel back into a real missing value.

    Recurses into list columns, because duplicated keys are collected
    into sequences and the sentinel can sit inside one.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_restore_na(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # An integer column keeps the sentinel as an int, while fillna()
        # widens a float column so the sentinel arrives as a float there.
        return np.nan if value == NA_integer_ else value
    return value


@pivot_wider.register(DataFrame, context=Context.SELECT, backend="pandas")
def _pivot_wider(
    _data: DataFrame,
    id_cols=None,
    names_from="name",
    names_prefix: str = "",
    names_sep: str = "_",
    names_glue: Optional[str] = None,
    names_sort: bool = False,
    # names_repair: str = "check_unique", # todo
    values_from="value",
    values_fill: Any = None,
    values_fn: Union[Callable, Mapping[str, Callable]] = identity,
) -> DataFrame:
    """ "widens" data, increasing the number of columns and decreasing
    the number of rows.

    Args:
        _data: A data frame to pivot.
        id_cols: A set of columns that uniquely identifies each observation.
            Defaults to all columns in data except for the columns specified
            in names_from and values_from.
        names_from: and
        values_from: A pair of arguments describing which column
            (or columns) to get the name of the output column (names_from),
            and which column (or columns) to get the cell values from
            (values_from).
        names_prefix: String added to the start of every variable name.
        names_sep: If names_from or values_from contains multiple variables,
            this will be used to join their values together into a single
            string to use as a column name.
        names_glue: Instead of names_sep and names_prefix, you can supply
            a glue specification that uses the names_from columns
            (and special _value) to create custom column names.
        names_sort: Should the column names be sorted? If FALSE, the default,
            column names are ordered by first appearance.
        names_repair: todo
        values_fill: Optionally, a (scalar) value that specifies what
            each value should be filled in with when missing.
        values_fn: Optionally, a function applied to the value in each cell
            in the output. You will typically use this when the combination
            of `id_cols` and value column does not uniquely identify
            an observation.
            This can be a dict you want to apply different aggregations to
            different value columns.
            If not specified, will be `numpy.mean`

    Returns:
        The pivoted dataframe.
    """
    if is_scalar(names_from):
        names_from = [names_from]  # type: ignore
    if is_scalar(values_from):
        values_from = [values_from]  # type: ignore
    if id_cols is not None and is_scalar(id_cols):
        id_cols = [id_cols]  # type: ignore

    undata = ungroup(_data, **meta_pd)
    if id_cols is None:
        all_cols = _data.columns
        names_from = all_cols[vars_select(all_cols, cast(Any, names_from))]
        # values_from could be a df-column
        new_values_from = []
        for value_from in values_from:
            if isinstance(value_from, str) and value_from not in all_cols:
                df_cols = [col for col in all_cols if col.startswith(f"{value_from}$")]
                if not df_cols:
                    raise KeyError(value_from)
                new_values_from.extend(df_cols)
            else:
                new_values_from.append(value_from)
        values_from = all_cols[vars_select(all_cols, *new_values_from)]
        id_cols = all_cols.difference(names_from).difference(values_from)

    # build multiindex pivot table
    id_cols = list(id_cols)
    names_from = list(names_from)
    values_from = list(values_from)

    # DF:
    #    id  x  y  a  b
    # 0  10  X  1  1  1
    # 1  20  Y  2  2  2
    #
    # to:
    #    id    a         b
    # x        X    Y    X    Y
    # y        1    2    1    2
    # 0  10  1.0  NaN  1.0  NaN
    # 1  20  NaN  2.0  NaN  2.0
    #
    # with:
    # id_cols = ['id']
    # names_from = ['x', 'y']
    # values_from = ['a', 'b']
    #
    # expected:
    #     id a_X_1 a_Y_2 b_X_1 b_Y_2
    # 0   10 1     NaN   1     NaN
    # 1   20 NaN   2     NaN   2
    if len(id_cols) == 0 and len(values_from) > 1:
        # need to add it to turn names_to to columns
        ret = undata.assign(**{ROWID_COLUMN: 0})
        id_cols = [ROWID_COLUMN]
    else:
        ret = undata

    # hold NAs in values_from columns, so that they won't be filled
    # by values_fill
    if values_from and ret is _data:
        ret = _data.copy()
    for col in values_from:
        ret[col] = ret[col].fillna(NA_integer_)

    aggfunc = values_fn
    if values_fn is identity and ret.duplicated(
        subset=[*id_cols, *names_from], keep=False
    ).any():
        # tidyr >= 1.0 keeps duplicated keys instead of raising: the
        # output gets a list column plus a warning. pandas < 3.1 raises
        # "Must produce aggregated value" for a non-reducing aggfunc, so
        # ask for lists explicitly to get the same shape on every version.
        warnings.warn(
            "Values are not uniquely identified; output will contain "
            "list-columns.",
            stacklevel=2,
        )
        aggfunc = list

    ret = pd.pivot_table(
        ret,
        index=id_cols,
        columns=names_from,
        fill_value=values_fill,
        values=values_from[0] if len(values_from) == 1 else values_from,
        aggfunc=aggfunc,
    )

    ret.columns = _flatten_column_names(
        ret.columns, names_prefix, names_sep, names_glue
    )

    if len(id_cols) > 0:
        ret.reset_index(inplace=True)

    if ROWID_COLUMN in ret:
        ret.drop(columns=[ROWID_COLUMN], inplace=True)

    ret.reset_index(drop=True, inplace=True)
    # Get the original NAs back
    for col in ret.columns.difference(id_cols):
        series = ret[col]
        if series.dtype == object:
            # A list column holds sequences; Series.replace() compares
            # whole elements and raises the ambiguous truth-value error.
            ret[col] = series.map(_restore_na)
        else:
            ret[col] = series.replace({NA_integer_: np.nan})

    if names_sort:
        ret = ret.loc[:, sorted(ret.columns)]

    return reconstruct_tibble(ret, _data)


def _flatten_column_names(
    names: Index,
    names_prefix: str,
    names_sep: str,
    names_glue: Optional[str],
) -> List[str]:
    """Flatten the hierachical column names:

    For example,
        >>> MultiIndex([('id',  '', ''),
        >>>    ( 'a', 'X',  1),
        >>>    ( 'a', 'Y',  2),
        >>>    ( 'b', 'X',  1),
        >>>    ( 'b', 'Y',  2)],
        >>>     names=[None, 'x', 'y'])
    To
        >>> ['X1_a', 'Y2_a', 'X1_b', 'Y2_b']
    with `names_glue={x}{y}_{_value}`
    """
    lvlnames = ["_value" if level is None else level for level in names.names]
    out = []
    for cols in names:
        if is_scalar(cols):
            cols = [cols]
            # out.append(f'{names_prefix}{cols}')
            # continue
        # if len(cols) == 1:
        #     out.append(f'{names_prefix}{cols[0]}')
        #     continue

        cols = dict(zip(lvlnames, (str(col) for col in cols)))
        # in case of ('id', '', '')
        # if all(name == '' for key, name in cols.items() if key != '_value'):
        #     out.append(f'{names_prefix}{cols["_value"]}')
        # in case of values_from is a dataframe column
        # ('d$a', 'X', '1')
        if "$" in cols.get("_value", ""):
            prefix = names_prefix + names_sep.join(
                col for name, col in cols.items() if name != "_value"
            )
            out.append(f"{prefix}${cols['_value'].split('$', 1)[1]}")
        elif not names_glue:
            out.append(f"{names_prefix}{names_sep.join(cols.values())}")
        else:
            if "_value" in cols:
                cols[".value"] = cols["_value"]
            out.append(names_glue.format(**cast(Mapping[str, Any], cols)))

    return out
