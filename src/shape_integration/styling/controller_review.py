"""Review the first rendering against the source and refine the parts found wrong, once."""

from pathlib import Path
from typing import Any, Dict, Tuple

import copy
import time
from concurrent.futures import as_completed
from ..common import save, digest
from . import occlusion, views, model
import functools
from .controller_steps import apply_style, fit_style_key, observed_order, render_style  # noqa: F401  older modules import them from here
from .controller_findings import numeric_findings_only
from .controller_refinement import (
    affected_review_units,
    commit_refinement,
    order_feedback,
    resolve_pattern_consensus,
    visibility_changes,
)  # noqa: F401  older modules import them from here
from .controller_review_steps import collect_pattern_observations, settle_order_feedback  # noqa: F401  older modules import them from here


def review_and_refine(
    *,
    apply,
    assets,
    batch,
    calls,
    checks,
    confirmed_patterns,
    elapsed,
    evidence,
    first,
    fit_key,
    fitter,
    floor,
    folder,
    geoms,
    image,
    model_enabled,
    options,
    pool,
    records,
    relations,
    render,
    runtime,
    scene,
    selected,
    selection_errors,
    source,
    styles,
    supports,
    table,
    visual_pattern_feedback,
    work_units,
):
    if model_enabled and options.get('critic_enabled', True):
        stage_start = time.monotonic()
        results = batch(work_units, 'critic', 'revision_00', first)
        for unit in work_units:
            checks.update(results[unit['id']])
        elapsed('critic', stage_start)
        # 6. One refine for units with an actionable critic verdict or a failed select.
        feedback = {}
        for key, result in checks.items():
            value = order_feedback(key, result['value'], first['order'])
            if value and value['verdict'] == 'revise':
                feedback.setdefault(key, []).append(copy.deepcopy(value))
        for key, rows in selection_errors.items():
            feedback.setdefault(key, []).extend(rows)

        # Reuse the first actual render. Only unresolved numerical patterns
        # without an existing categorical correction get this small observation.
        def inspect_pattern(key: str) -> Dict[str, Any]:
            root = folder / 'pattern_observations' / digest(key)[:16]
            images, _, _ = views.prepare(
                source,
                table,
                {'P0': key},
                root / 'input',
                options,
                native_pdf=first['root'] / 'native.pdf',
                assets=assets,
                with_stroke_reference=False,
            )
            audit = []
            if options.get('sam_visual_pattern'):
                extra, audit = views.sam_pattern_views(fitter.evidence, key, root / 'sam_views')
                images.extend(extra)
            result = model.check_uncertain_pattern(
                runtime, root / 'calls', images, styles[key]['dash'], evidence[key]['line'], options
            )
            return {**result, **({'sam_visual_evidence': digest(audit)} if audit else {})}

        ambiguous = [
            k
            for k in selected
            if not any(r.get('sam_visual_evidence') for r in feedback.get(k, []))
            and (checks.get(k, {}).get('value') or {}).get('verdict') != 'accept'
            and (
                any(set(r.get('affected_fields', [])) & {'stroke_width', 'line_pattern'} for r in feedback.get(k, []))
                or (checks.get(k, {}).get('value') or {}).get('verdict') == 'uncertain'
            )
            and styles[k].get('stroke')
            and (evidence[k]['line'].get('measured') or options.get('sam_visual_pattern') and k in supports)
            and (
                (
                    not evidence[k]['line'].get('dash_reliable')
                    and not any(row.get('expected_line_pattern') for row in feedback.get(k, []))
                )
                or options.get('sam_visual_pattern')
                and (
                    (evidence[k]['line'].get('pattern_sam_rgb_conflicts') or 0) > 0
                    or any(row.get('expected_line_pattern') for row in feedback.get(k, []))
                )
            )
        ]
        pattern_jobs = (
            {pool.submit(inspect_pattern, k): k for k in ambiguous}
            if options['refine_rounds'] and options.get('conditional_pattern_critic')
            else {}
        )
        calls['pattern_observation'] = len(pattern_jobs)
        collect_pattern_observations(
            checks=checks,
            confirmed_patterns=confirmed_patterns,
            evidence=evidence,
            feedback=feedback,
            pattern_jobs=pattern_jobs,
            records=records,
            styles=styles,
            visual_pattern_feedback=visual_pattern_feedback,
        )
        targets = [u for u in work_units if options['refine_rounds'] and any(k in feedback for k in u['keys'])]
        numeric_only, stage_start = settle_order_feedback(
            feedback=feedback, folder=folder, geoms=geoms, relations=relations, styles=styles
        )
        semantic = [u for u in targets if any(k in feedback and not numeric_only(k) for k in u['keys'])]
        results = batch(semantic, 'refine', 'revision_01', first, feedback)
        order_changed = set()
        for unit in targets:
            for key in unit['keys']:
                for row in feedback.get(key, []):
                    if row.get('verdict') == 'revise' and 'occlusion' in row.get('affected_fields', []):
                        if observed_order(
                            table,
                            geoms,
                            relations,
                            key,
                            row.get('_behind_parts', ()),
                            row.get('_front_parts', ()),
                            'critic_source_order',
                            scene=scene,
                        ):
                            order_changed.add(unit['id'])
        relations.update(
            occlusion.order_internal_by_paint(
                scene, table, relations, styles, geoms, options['geometry_tolerance_px'], source=image
            )
        )
        changed = []
        for unit in targets:
            if unit in semantic:
                modified = apply(unit, results[unit['id']], 'model_refine', feedback)
            else:
                before = {k: copy.deepcopy(styles[k]) for k in unit['keys']}
                for key in unit['keys']:
                    if any(
                        set(r.get('affected_fields', [])) & {'stroke_width', 'line_pattern'}
                        for r in feedback.get(key, [])
                    ):
                        styles[key] = fit_key(key, styles[key], feedback[key])
                floor(unit['keys'], 'numeric_refine')
                modified = any(before[k] != styles[k] for k in unit['keys'])
            if unit in semantic:
                # The same unit may also contain width/pattern-only findings.
                for key in unit['keys']:
                    if numeric_only(key) and any(
                        set(r.get('affected_fields', [])) & {'stroke_width', 'line_pattern'}
                        for r in feedback.get(key, [])
                    ):
                        before_numeric = copy.deepcopy(styles[key])
                        styles[key] = fit_key(key, styles[key], feedback[key])
                        modified = modified or before_numeric != styles[key]
            if modified or unit['id'] in order_changed:
                changed.append(unit)
        elapsed('refine', stage_start)
        if changed:
            second = render('refined')
            stage_start = time.monotonic()
            affected, changed_parts, reordered = affected_review_units(
                work_units, table, first['styles'], styles, first['order'], second['order']
            )
            save(
                folder / 'context_recheck.json',
                {
                    'changed_parts': sorted(changed_parts),
                    'reordered_parts': sorted(reordered),
                    'reviewed_units': [u['id'] for u in affected],
                    'reviewed_targets': {u['id']: u['review_keys'] for u in affected},
                    'dependency_scope': 'changed_target_or_actual_paint_overlap; whole_object_context_retained',
                    'render_snapshot': str(second['root'].relative_to(folder)),
                },
            )
            results = batch(affected, 'critic', 'revision_01', second)
            for unit in affected:
                checks.update(results[unit['id']])
                for key in unit.get('review_keys', unit['keys']):
                    if unit['id'] in {u['id'] for u in changed}:
                        records[key]['selected_style_revision'] = str(
                            (unit['root'] / 'revision_01').relative_to(folder)
                        )
            elapsed('critic_refined', stage_start)
            visibility = visibility_changes(
                source, first['root'] / 'native.png', second['root'] / 'native.png', first['styles'], styles, geoms
            )
            pattern_consensus = resolve_pattern_consensus(styles, checks, evidence)
            for key, change in pattern_consensus.items():
                records[key]['history'].append(
                    {
                        'stage': 'final_pattern_consensus',
                        **change,
                        'extra_model_calls': 0,
                        'final_render_reviewed': False,
                    }
                )
            committed, rejected = commit_refinement(first['styles'], styles, checks, visibility)
            save(folder / 'visibility_commit.json', visibility)
            # A remaining colour/one-pair defect does not invalidate every
            # previously observed order involving that part. Apply only the
            # explicit pair corrections from this same render review.
            reviewed_edges = copy.deepcopy((relations.get('internal_model_edges', []), relations.get('edges', [])))
            for key, check in checks.items():
                value = check.get('value') or {}
                if value.get('verdict') not in ('accept', 'revise'):
                    continue
                observed_order(
                    table,
                    geoms,
                    relations,
                    key,
                    value.get('_behind_parts', ()),
                    value.get('_front_parts', ()),
                    origin='render_review',
                    scene=scene,
                )
            order_changed = reviewed_edges != (relations.get('internal_model_edges', []), relations.get('edges', []))
            if rejected or order_changed or pattern_consensus:
                styles.clear()
                styles.update(committed)
                save(
                    folder / 'refinement_commit.json',
                    {
                        'rolled_back_parts': rejected,
                        'order_rollback': False,
                        'order_corrected': order_changed,
                        'reason': 'commit_explicit_render_findings',
                        'pattern_consensus': pattern_consensus,
                        'visibility_evidence': visibility,
                        'extra_model_calls': 0,
                    },
                )
                for key in rejected:
                    records[key]['history'].append(
                        {
                            'stage': 'rollback_unaccepted_refinement',
                            'rejected_critic': checks.get(key),
                            'style': copy.deepcopy(styles[key]),
                            'reason': 'restore_disputed_fields_preserve_other_reviewed_changes',
                        }
                    )
                    # This final mixture was not reviewed; never report acceptance.
                    checks[key] = {'value': {'verdict': 'uncertain'}, 'error': 'unaccepted_refinement_rolled_back'}
                render('committed')
