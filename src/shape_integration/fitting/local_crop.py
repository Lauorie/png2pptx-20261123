"""Validate a candidate box and work out the crop it is fitted in."""

from typing import Any, Tuple
import math
import re


def candidate_crop(
    *, box: Any, candidate: Any, crop_bounds_original: Any, h: Any, input_context: Any, padding: Any, w: Any
) -> Tuple[Any, Any, Any]:
    """Validate the candidate box and give its crop, padding and scope."""
    if (
        len(box) != 4
        or any(type(v) not in (float, int) or not math.isfinite(v) for v in box)
        or not 0 <= box[0] < box[2] <= w - 1
        or not 0 <= box[1] < box[3] <= h - 1
    ):
        raise ValueError('Candidate bbox must be in original image pixel centers')
    # Context-only hint: a zoom/speech pointer can extend outside a body-only
    # detector box. Its topology still has to be observed from source pixels.
    if re.search(r'\b(callout|zoom|inset|speech)\b', candidate.get('label', ''), re.I):
        padding = max(padding, 0.35)
    scope = (input_context or {}).get('coverage_source_extent_original')
    if scope is not None and (
        len(scope) != 4
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in scope)
        or not 0 <= scope[0] < scope[2] <= w - 1
        or not 0 <= scope[1] < scope[3] <= h - 1
    ):
        raise ValueError('Coverage source extent must use original source pixels')
    crop_box = (
        [min(box[0], scope[0]), min(box[1], scope[1]), max(box[2], scope[2]), max(box[3], scope[3])]
        if scope is not None
        else box
    )
    pad = padding * max(crop_box[2] - crop_box[0], crop_box[3] - crop_box[1])
    crop = [
        max(0, math.floor(crop_box[0] - pad)),
        max(0, math.floor(crop_box[1] - pad)),
        min(w, math.ceil(crop_box[2] + pad) + 1),
        min(h, math.ceil(crop_box[3] + pad) + 1),
    ]
    if crop_bounds_original is not None:
        crop = list(crop_bounds_original)
        if (
            len(crop) != 4
            or any(type(v) is not int for v in crop)
            or not 0 <= crop[0] < crop[2] <= w
            or not 0 <= crop[1] < crop[3] <= h
        ):
            raise ValueError('Invalid source half-open crop')
    return crop, padding, scope
