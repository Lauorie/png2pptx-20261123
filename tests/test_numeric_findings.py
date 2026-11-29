"""Review findings that only the numerical fitter can act on."""

from shape_integration.styling.controller_findings import numeric_findings_only


def test_width_pattern_and_order_findings_are_numeric() -> None:
    feedback = {"k": [{"affected_fields": ["stroke_width"]}, {"affected_fields": ["line_pattern", "occlusion"]}]}
    assert numeric_findings_only(feedback, "k")


def test_a_colour_finding_is_not_numeric() -> None:
    feedback = {"k": [{"affected_fields": ["stroke_width"]}, {"affected_fields": ["fill"]}]}
    assert not numeric_findings_only(feedback, "k")


def test_a_part_without_findings_or_without_named_fields_is_not_numeric() -> None:
    assert not numeric_findings_only({}, "k")
    assert not numeric_findings_only({"k": []}, "k")
    assert not numeric_findings_only({"k": [{"affected_fields": []}]}, "k")
    assert not numeric_findings_only({"k": [{}]}, "k")
