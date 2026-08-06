"""Translate KingLLM ID files into mvp-dataset Lance predicates."""

from __future__ import annotations

import re
from pathlib import Path

from mvp_dataset import Dataset

ID_FILTER_BATCH_SIZE = 512


def build_lance_id_filter_predicates(
    ids_file: str | Path,
    *,
    id_field: str,
    mode: str,
    batch_size: int = ID_FILTER_BATCH_SIZE,
) -> tuple[str, ...]:
    """Build bounded Lance SQL predicates for newline-delimited string IDs."""
    if mode not in {"include", "exclude"}:
        raise ValueError("ID filter mode must be 'include' or 'exclude'.")
    if batch_size <= 0:
        raise ValueError("ID filter batch_size must be positive.")
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", id_field) is None:
        raise ValueError(f"Invalid Lance ID field: {id_field!r}.")

    with Path(ids_file).open(encoding="utf-8") as handle:
        ids = tuple(dict.fromkeys(line.strip() for line in handle if line.strip()))
    if not ids:
        return ("FALSE",) if mode == "include" else ()

    operator = "IN" if mode == "include" else "NOT IN"
    predicates = []
    for start in range(0, len(ids), batch_size):
        values = ", ".join("'" + value.replace("'", "''") + "'" for value in ids[start : start + batch_size])
        predicates.append(f"{id_field} {operator} ({values})")
    return tuple(predicates)


def apply_lance_id_filters(
    dataset: Dataset,
    *,
    dataset_source: str,
    include_ids_file: str | None,
    exclude_ids_file: str | None,
    id_field: str,
) -> Dataset:
    """Apply configured ID files through the public mvp-dataset filter API."""
    if include_ids_file is None and exclude_ids_file is None:
        return dataset
    if dataset_source != "lance":
        raise ValueError("KingLLM ID files require a Lance source.")

    if include_ids_file is not None:
        dataset = dataset.filter(
            build_lance_id_filter_predicates(
                include_ids_file,
                id_field=id_field,
                mode="include",
            )
        )
    if exclude_ids_file is not None:
        for predicate in build_lance_id_filter_predicates(
            exclude_ids_file,
            id_field=id_field,
            mode="exclude",
        ):
            dataset = dataset.filter(predicate)
    return dataset
