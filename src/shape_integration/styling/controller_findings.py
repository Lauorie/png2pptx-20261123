"""Which review findings of a part the numerical fitter owns."""

from typing import Any, Dict, List

NUMERIC_FIELDS = frozenset({"stroke_width", "line_pattern", "occlusion"})


def numeric_findings_only(feedback: Dict[str, List[Dict[str, Any]]], key: str) -> bool:
    """Whether every finding for a part concerns width, pattern or order only.

    Such findings belong to the numerical fitter; a semantic colour request cannot fix them.

    Args:
        feedback: Findings per part key.
        key: The part asked about.

    Returns:
        True when the part has findings and each names only numeric fields.
    """
    return bool(feedback.get(key)) and all(
        row.get("affected_fields") and set(row["affected_fields"]) <= NUMERIC_FIELDS for row in feedback[key]
    )
