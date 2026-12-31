"""Reporting helpers for the attribute-head (explainability) metrics.

:func:`~riqa.engine.evaluate_attr` emits flat ``attr/{attribute}/{metric}`` keys,
which ``run_federation`` prefixes with each client's dataset. These turn that flat
dict into a tidy per-(dataset, attribute) table for the paper.
"""
from typing import Dict, List, Sequence

from .config import LABEL_IDX

METRIC_COLUMNS = ("auroc", "balanced_acc", "f1", "acc")


def attribute_rows(metrics: Dict[str, float]) -> List[dict]:
    """Group ``{dataset}/attr/{attribute}/{metric}`` entries into per-attribute rows.

    The macro entries (``{dataset}/attr/macro_*``, three path parts) and every
    non-attribute metric are left out; a metric missing for an attribute (an
    undefined AUROC) simply does not appear in that row.
    """
    rows: Dict = {}
    for key, value in metrics.items():
        parts = key.split("/")
        if len(parts) != 4 or parts[1] != "attr":
            continue
        dataset, _, attribute, metric = parts
        row = rows.setdefault((dataset, attribute), {"dataset": dataset, "attribute": attribute})
        row[metric] = value
    return [rows[k] for k in sorted(rows)]


def format_attribute_table(metrics: Dict[str, float], columns: Sequence[str] = METRIC_COLUMNS) -> str:
    """Render the per-attribute metrics as an aligned text table (empty if none)."""
    rows = attribute_rows(metrics)
    if not rows:
        return ""
    table = [["dataset", "attribute", *columns]]
    for row in rows:
        cells = [row["dataset"], row["attribute"]]
        cells += [f"{row[c]:.3f}" if isinstance(row.get(c), float) else "-" for c in columns]
        table.append(cells)
    return _align(table)


def format_fire_rate_table(metrics: Dict[str, float]) -> str:
    """Render how often each attribute head flags the images of each predicted class.

    Reads the ``{dataset}/fidelity/fire_rate/{attribute}/{class}`` entries; a class
    the model never predicts shows as ``-``. Empty if there are none.
    """
    rows: Dict = {}
    for key, value in metrics.items():
        parts = key.split("/")
        if len(parts) == 5 and parts[1:3] == ["fidelity", "fire_rate"]:
            rows.setdefault((parts[0], parts[3]), {})[parts[4]] = value
    if not rows:
        return ""
    classes = [label.lower() for label in LABEL_IDX]
    table = [["dataset", "attribute", *(f"fires|{c}" for c in classes)]]
    for (dataset, attribute), rates in rows.items():
        table.append([dataset, attribute,
                      *(f"{rates[c]:.3f}" if c in rates else "-" for c in classes)])
    return _align(table)


def _align(table: List[List[str]]) -> str:
    widths = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
    return "\n".join("  ".join(c.ljust(widths[i]) for i, c in enumerate(r)) for r in table)
