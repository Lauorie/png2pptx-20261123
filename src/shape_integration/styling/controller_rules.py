"""Give every part its first style from pixel rules, back to front."""

import copy
from contextlib import nullcontext
from . import rules, occlusion, views, model, grouping, lines
from .geometry import parts, closed, raster, bounds
from .native_stroke import NativeFitter, PROTOCOL as NATIVE_PROTOCOL


def rule_styles(
    *, evidence, excluded, image, options, pixel_slots, progress, records, relations, scene, selected, styles, table
):
    """Give every part its first style from pixel rules, back to front, filling styles, evidence and records."""
    for index, key in enumerate(reversed(relations['flat_order'])):
        state = scene['objects'][table[key]['object_id']]['state']
        try:
            with pixel_slots or nullcontext():
                ex = excluded(key, styles)
                e = rules.estimate(image, table[key], ex, options)
                line = {'measured': False, 'numeric_owner': NATIVE_PROTOCOL}
            e['line'] = line
            e['remaining_reasons'] = list(e['reasons'])
            e['needs_model'] = bool(e['remaining_reasons'])
            style = dict(e['style'])
            # Let the visual role choose colour before fitting any width. Gray
            # shadow pixels must never be converted into a wide coloured border.
            e['needs_model'] = bool(e['needs_model'] or style.get('stroke'))
            styles[key] = style
            evidence[key] = e
            records[key] = {
                'origin': 'rules_then_native_fit',
                'history': [{'stage': 'rules', 'style': copy.deepcopy(styles[key])}],
                'selected_for_model': key in selected,
                'geometry_state': state,
            }
        except Exception as exc:
            styles[key] = {'fill': None, 'stroke': '#D000C0', 'width_px': 1.2, 'dash': 'solid'}
            evidence[key] = {
                'style': styles[key],
                'closed': closed(table[key]),
                'needs_model': True,
                'reasons': ['rule_error: ' + str(exc)],
                'remaining_reasons': ['rule_error: ' + str(exc)],
                'rule_error': str(exc),
                'line': {'measured': False, 'error': str(exc)},
                'candidates': {'fills': [None], 'strokes': [None]},
            }
            records[key] = {
                'origin': 'diagnostic_fallback',
                'history': [{'stage': 'rules', 'error': str(exc)}],
                'selected_for_model': key in selected,
                'geometry_state': state,
            }
        if index % 10 == 0:
            progress('rules', index + 1, len(table))
