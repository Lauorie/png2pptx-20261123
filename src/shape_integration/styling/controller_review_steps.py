"""Steps of one styling review round."""

from pathlib import Path
from typing import Any, Dict, Tuple
import copy
import time
from concurrent.futures import as_completed
from ..common import save
import functools
from .controller_findings import numeric_findings_only


def collect_pattern_observations(
    *,
    checks: Any,
    confirmed_patterns: Any,
    evidence: Any,
    feedback: Any,
    pattern_jobs: Any,
    records: Dict[str, Dict[str, Any]],
    styles: Dict[str, Any],
    visual_pattern_feedback: Any,
) -> None:
    """Take each finished pattern observation and file it as confirmed evidence or as feedback for the next round."""
    for future in as_completed(pattern_jobs):
        key = pattern_jobs[future]
        try:
            observation = future.result()
        except Exception as exc:
            observation = {'source_pattern': 'unknown', 'error': str(exc)}
        records[key]['pattern_observation'] = observation
        category = observation['source_pattern']
        direction = observation.get('expected_stroke_width')
        weight = observation.get('stroke_weight', 'unknown')
        primary = {r['expected_stroke_width'] for r in feedback.get(key, []) if r.get('expected_stroke_width')}
        # This helper exists to resolve missing pattern evidence, not to
        # silently reverse an explicit finding from the actual-PPT critic.
        if primary:
            if weight != 'unknown' and (weight == 'match' or direction not in primary):
                records[key]['width_observation_conflict'] = {
                    'critic': sorted(primary),
                    'auxiliary': weight,
                    'resolution': 'retain_primary_critic',
                }
            direction = None
        if not primary and weight in ('match', 'increase', 'decrease'):
            previous = feedback.get(key, [])
            for row in previous:
                row.pop('expected_stroke_width', None)
                if weight == 'match' and 'stroke_width' in row.get('affected_fields', []):
                    row['affected_fields'] = [field for field in row['affected_fields'] if field != 'stroke_width']
            remaining = [row for row in previous if row.get('affected_fields') or row.get('selection_error')]
            if remaining:
                feedback[key] = remaining
            else:
                feedback.pop(key, None)
                if weight == 'match' and previous:
                    records[key]['width_critic_resolution'] = {
                        'previous': checks[key]['value'],
                        'source_observation': observation,
                    }
                    checks[key] = {
                        **checks[key],
                        'value': {'verdict': 'accept'},
                        'resolution': 'source_observation',
                    }
        if direction:
            feedback.setdefault(key, []).append(
                {
                    'verdict': 'revise',
                    'affected_fields': ['stroke_width'],
                    'expected_stroke_width': direction,
                    'source_evidence': observation['source_evidence'],
                    'rendered_difference': 'Rendered stroke weight differs from CLEAN.',
                    'suggestion': 'Select the source-supported numerical width mode in the observed direction.',
                }
            )
        if category == 'unknown':
            continue
        if observation.get('sam_visual_evidence'):
            visual_pattern_feedback[key] = {
                'verdict': 'revise',
                'affected_fields': ['line_pattern'],
                'expected_line_pattern': category,
                'sam_visual_evidence': observation['sam_visual_evidence'],
                'source_evidence': observation['source_evidence'],
            }
        if category == styles[key]['dash']:
            confirmed_patterns[key] = {
                k: copy.deepcopy(styles[key][k]) for k in ('dash', 'dash_pattern_px') if k in styles[key]
            }
            evidence[key]['line']['pattern_confirmation'] = 'source_observation'
            continue
        feedback.setdefault(key, []).append(
            {
                'verdict': 'revise',
                'affected_fields': ['line_pattern'],
                'expected_line_pattern': category,
                'source_evidence': observation['source_evidence'],
                **(
                    {'sam_visual_evidence': observation['sam_visual_evidence']}
                    if observation.get('sam_visual_evidence')
                    else {}
                ),
                'rendered_difference': 'Current line pattern differs from source observation.',
                'suggestion': 'Use the source-confirmed categorical line pattern.',
            }
        )


def settle_order_feedback(
    *, feedback: Any, folder: Path, geoms: Any, relations: Dict[str, Any], styles: Dict[str, Any]
) -> Tuple[Any, float]:
    """Drop order feedback that contradicts itself and send an unfilled face moved in front to paint review; return the numeric-only test and the stage start time."""
    proposed = {(key, p) for key, rows in feedback.items() for row in rows for p in row.get('_behind_parts', ())}
    proposed.update((p, key) for key, rows in feedback.items() for row in rows for p in row.get('_front_parts', ()))
    opposed = {pair for pair in proposed if pair[::-1] in proposed}
    relations['order_feedback_conflicts'] = [list(pair) for pair in sorted(opposed)]
    for key, rows in feedback.items():
        for row in rows:
            if '_behind_parts' in row:
                row['_behind_parts'] = [p for p in row['_behind_parts'] if (key, p) not in opposed]
            if '_front_parts' in row:
                row['_front_parts'] = [p for p in row['_front_parts'] if (p, key) not in opposed]
    stage_start = time.monotonic()
    # Moving an unfilled face in front cannot hide any rear paint. Let the
    # existing semantic correction inspect its fill; never invent white.
    paint_dependencies = []
    for key, rows in feedback.items():
        if styles[key].get('fill') is not None or geoms[key].area <= 0:
            continue
        for row in rows:
            peers = [p for p in row.get('_front_parts', ()) if p in geoms and geoms[key].intersects(geoms[p])]
            if row.get('verdict') == 'revise' and 'occlusion' in row.get('affected_fields', []) and peers:
                row['affected_fields'] = list(dict.fromkeys([*row['affected_fields'], 'fill']))
                paint_dependencies.append(
                    {'part': key, 'rear_parts': peers, 'reason': 'unfilled_foreground_requires_source_paint_review'}
                )
    if paint_dependencies:
        save(folder / 'paint_dependencies.json', paint_dependencies)
    # Width/pattern-only findings belong to the existing numerical fitter.
    # Do not send an additional semantic-colour request that cannot fix them.
    numeric_only = functools.partial(numeric_findings_only, feedback)
    return numeric_only, stage_start
