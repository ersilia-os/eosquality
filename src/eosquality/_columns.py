"""The output columns a run combines (pure Python).

``run`` combines every fitted column unless it is given ``columns``; this is
the one check of that argument, used by the orchestrator and by each score.
"""

from __future__ import annotations

from collections.abc import Iterable


def resolve_columns(columns: Iterable[str] | None, fitted: list[str]) -> list[str]:
    """The fitted columns a run combines, in fitted order.

    Parameters
    ----------
    columns : iterable of str or None
        Columns asked for; ``None`` means every fitted column.
    fitted : list of str
        Columns the score (or the model) was fitted on.

    Returns
    -------
    list of str
        ``fitted`` restricted to ``columns``.

    Raises
    ------
    ValueError
        If ``columns`` is a string, is empty, repeats a name or names a
        column that was not fitted.
    """
    if columns is None:
        return list(fitted)
    if isinstance(columns, str):
        raise ValueError(
            f"columns must be a list of names, not the string {columns!r}."
        )
    asked = list(columns)
    if not asked:
        raise ValueError("columns is empty; give at least one output column.")
    repeated = sorted({c for c in asked if asked.count(c) > 1})
    if repeated:
        raise ValueError(f"columns repeats {', '.join(map(repr, repeated))}.")
    unknown = [c for c in asked if c not in fitted]
    if unknown:
        raise ValueError(
            f"unknown column(s) {', '.join(map(repr, unknown))}; the fitted "
            f"columns are: {', '.join(fitted)}."
        )
    chosen = set(asked)
    return [c for c in fitted if c in chosen]


def is_subset(columns: list[str], fitted: list[str]) -> bool:
    """Whether resolved ``columns`` leave out some fitted column.

    Parameters
    ----------
    columns : list of str
        Columns returned by :func:`resolve_columns`.
    fitted : list of str
        Columns the score was fitted on.

    Returns
    -------
    bool
    """
    return len(columns) < len(fitted)
