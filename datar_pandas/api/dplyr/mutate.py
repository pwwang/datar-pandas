"""Create, modify, and delete columns

See source https://github.com/tidyverse/dplyr/blob/master/R/mutate.R
"""

from contextlib import suppress
from typing import Any, cast

from pipda import evaluate_expr, ReferenceAttr, ReferenceItem

from datar.core.utils import arg_match
from datar.apis.dplyr import mutate, transmute, group_vars, relocate

from ...contexts import Context
from ...collections import Collection
from ...utils import name_of
from ...pandas import DataFrame
from ...broadcast import add_to_tibble
from ...tibble import reconstruct_tibble
from ...common import setdiff, union, intersect
from ..tibble.tibble import as_tibble


@mutate.register(DataFrame, context=Context.PENDING, backend="pandas")
def _mutate(
    _data,
    *args,
    _keep="all",
    _before=None,
    _after=None,
    **kwargs,
):
    keep = arg_match(_keep, "_keep", ["all", "unused", "used", "none", "trans"])
    gvars = group_vars(
        _data,
        __ast_fallback="normal",  # type: ignore
        __backend="pandas",  # type: ignore
    )
    data = as_tibble(
        _data.copy(),
        __ast_fallback="normal",  # type: ignore
        __backend="pandas",  # type: ignore
    )
    data._datar["used_refs"] = set()
    all_columns = data.columns

    mutated_cols = []
    for val in args:
        if (
            isinstance(val, (ReferenceItem, ReferenceAttr))
            and val._pipda_level == 1
            and val._pipda_ref in data
        ):
            mutated_cols.append(val._pipda_ref)
            continue

        bkup_name = name_of(val)
        val = evaluate_expr(val, data, cast(Any, Context.EVAL))
        if val is None:
            continue

        if isinstance(val, DataFrame):
            mutated_cols.extend(val.columns)
            data = add_to_tibble(data, cast(Any, None), val, broadcast_tbl=False)
        else:
            key = name_of(val) or bkup_name
            mutated_cols.append(key)
            data = add_to_tibble(data, key, val, broadcast_tbl=False)

    for key, val in kwargs.items():
        val = evaluate_expr(val, data, cast(Any, Context.EVAL))
        if val is None:
            with suppress(KeyError):
                data.drop(columns=[key], inplace=True)
        else:
            data = add_to_tibble(data, key, val, broadcast_tbl=False)
            if isinstance(val, DataFrame):
                mutated_cols.extend({f"{key}${col}" for col in val.columns})
            else:
                mutated_cols.append(key)

    # names start with "_" are temporary names if they are used
    used_refs = data._datar["used_refs"]
    tmp_cols = [
        mcol
        for mcol in mutated_cols
        if mcol.startswith("_") and mcol in used_refs and mcol not in _data.columns
    ]
    # columns can be removed later
    # df >> mutate(Series(1, name="z"), z=None)
    mutated_cols = intersect(
        mutated_cols,
        data.columns,
    )
    mutated_cols = setdiff(mutated_cols, tmp_cols)
    # new cols always at last
    # data.columns.difference() does not keep order

    data = data.loc[:, setdiff(data.columns, tmp_cols)]

    if _before is not None or _after is not None:
        new_cols = setdiff(mutated_cols, _data.columns)
        data = relocate(
            data,
            *new_cols,
            _before=cast(Any, _before),
            _after=cast(Any, _after),
            __ast_fallback="normal",  # type: ignore
            __backend="pandas",  # type: ignore
        )

    if keep == "all":
        keep = data.columns
    elif keep == "unused":
        unused = setdiff(all_columns, list(used_refs))
        keep = intersect(
            data.columns,
            Collection(gvars, unused, mutated_cols),
        )
    elif keep == "used":
        keep = intersect(
            data.columns,
            Collection(gvars, used_refs, mutated_cols),
        )
    elif keep == "trans":
        keep = union(
            setdiff(gvars, mutated_cols),
            intersect(mutated_cols, data.columns),
        )
    else:  # keep == 'none':
        keep = intersect(
            data.columns,
            Collection(gvars, mutated_cols),
        )

    data = data[keep]
    # redo grouping if original columns changed
    # so we don't have discripency on
    # df.get_obj(x) when df is grouped
    if intersect(_data.columns, mutated_cols).size > 0:
        data = reconstruct_tibble(data, _data)

    # used for group_by
    data._datar["mutated_cols"] = mutated_cols
    return data


@transmute.register(DataFrame, context=Context.PENDING, backend="pandas")
def _transmute(
    _data,
    *args,
    _before=None,
    _after=None,
    **kwargs,
):
    return mutate(
        _data,
        *args,
        _keep="trans",
        _before=_before,
        _after=_after,
        __ast_fallback="normal",  # type: ignore
        __backend="pandas",  # type: ignore
        **kwargs,
    )
