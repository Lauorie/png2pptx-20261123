"""Line-level text recognition, deterministic sizing, and native PPT export."""

from typing import Any, Dict

import math

PROTOCOL = 'shape_integration.texts.1'
FONTS = ('Times New Roman', 'Arial', 'Calibri')


def options(config: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(
        workers=128,
        render_workers=2,
        max_tokens=131072,
        protocol_retries=1,
        local_enabled=True,
        max_regions=8,
        global_long_edge=2048,
        crop_max_long_edge=2048,
        crop_scale=3.0,
        crop_padding=0.04,
        crop_min_padding_px=8.0,
        default_font=FONTS[0],
        native_font_metrics=True,
        font_fit_fraction=0.98,
        render_timeout_seconds=180,
        duplicate_iou=0.65,
    )
    out.update(config.get('texts', {}))
    for key in ('workers', 'render_workers', 'max_tokens', 'global_long_edge', 'crop_max_long_edge', 'max_regions'):
        if type(out[key]) is not int or out[key] < 1:
            raise ValueError('Invalid texts.' + key)
    if type(out['protocol_retries']) is not int or out['protocol_retries'] < 0:
        raise ValueError('Invalid texts.protocol_retries')
    for key in (
        'crop_scale',
        'crop_padding',
        'crop_min_padding_px',
        'font_fit_fraction',
        'duplicate_iou',
        'render_timeout_seconds',
    ):
        if type(out[key]) not in (int, float) or not math.isfinite(out[key]) or out[key] < 0:
            raise ValueError('Invalid texts.' + key)
    for key in ('local_enabled', 'native_font_metrics'):
        if type(out[key]) is not bool:
            raise ValueError('Invalid texts.' + key)
    if out['default_font'] not in FONTS or not 0 < out['font_fit_fraction'] <= 1:
        raise ValueError('Invalid text font/fit policy')
    if not 0 < out['duplicate_iou'] <= 1 or out['crop_scale'] <= 0 or out['render_timeout_seconds'] <= 0:
        raise ValueError('Invalid text sizing/dedup policy')
    return out
