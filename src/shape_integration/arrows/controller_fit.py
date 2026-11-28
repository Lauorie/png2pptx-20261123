"""Fit one arrow: its route first, then its line and head style."""

import copy
import shutil
from pathlib import Path
from ..common import save, read, sha, digest, now, usage, intersect
from . import geometry as geo, contracts, prompts, model, export


def fit_object(source, candidate, folder, runtime, opt, slots, *, initial_full_context=False):
    folder.mkdir(parents=True, exist_ok=True)
    save(folder / 'candidate.json', candidate)
    record = {'id': candidate['id'], 'candidate': candidate, 'state': 'running', 'history': [], 'started_utc': now()}

    def status(stage, **extra):
        record.update(stage=stage, updated_utc=now(), **extra)
        save(folder / 'record.json', record)

    current = None
    previous = None
    feedback = None
    f = None
    context_round = 0
    full_view = initial_full_context
    fit_box = candidate['bbox_2d']
    revision = 0
    refine_round = 0
    try:
        while True:
            root = folder / 'geometry' / f'revision_{revision:02d}'
            oldf = f
            f = geo.frame(source, fit_box, root / 'input', opt, full=full_view)
            if current and oldf != f:
                previous = geo.mapped(geo.mapped(current, oldf, True), f)
                previous.pop('uncertain', None)  # prose may contain old-view pixel positions
            else:
                previous = current
            geo.draw_boxes(root / 'input/clean.png', [{**candidate, 'bbox_2d': fit_box}], f, root / 'input/target.png')
            save(
                root / 'input/target.json',
                {'id': candidate['id'], 'bbox_source': fit_box, 'original_candidate_bbox': candidate['bbox_2d']},
            )
            images = [
                ('CLEAN target crop', root / 'input/clean.png'),
                ('Target candidate box for identity only', root / 'input/target.png'),
            ]
            if previous:
                geo.draw_geometry(root / 'input/clean.png', previous, root / 'input/previous.png')
                images.append(('Previous geometry, aligned with previous_geometry text', root / 'input/previous.png'))
            status('geometry', geometry_attempt=revision)
            value = model.ask(
                runtime,
                root / 'observe',
                prompts.geometry(f['size'], candidate['description'], previous, feedback),
                images,
                lambda v: contracts.geometry(v, f['size']),
                opt,
            )
            save(root / 'geometry_local.json', value)
            if value['status'] == 'not_arrow':
                status('finished', state='excluded', reason=value['reason'])
                return record
            if value['status'] == 'needs_context':
                record['history'].append({'stage': 'context', 'reason': value['reason']})
                if not initial_full_context and not full_view and context_round < opt['context_expansions']:
                    context_round += 1
                    full_view = True
                    revision += 1
                    # Keep the verbatim reason in history, not in a different
                    # view where its old pixel coordinates would be misleading.
                    feedback = 'The previous crop did not contain the complete target route. The new CLEAN shows the full figure; recover this complete target using only the current image and its visual identity box.'
                    continue
                break
            current = value
            original = geo.mapped(value, f, True)
            record.update(
                geometry=original,
                geometry_state='unreviewed',
                geometry_revision=revision,
                geometry_source_view='full_context' if full_view else 'local',
            )
            save(root / 'geometry_source.json', original)
            geo.draw_geometry(root / 'input/clean.png', current, root / 'input/fitted.png')
            panels = ([('PREVIOUS', previous)] if previous else []) + [('CURRENT', current)]
            geo.compare_geometry(root / 'input/clean.png', panels, root / 'comparison.png')
            if full_view:
                # The full view reacquires the route; final tip placement and its
                # critic need an enlarged view, just like ordinary local fitting.
                fit_box = geo.bounds(original)
                full_view = False
                revision += 1
                record['history'].append(
                    {
                        'stage': 'reframe',
                        'reason': 'Recovered full route; continue geometry fitting in its enlarged local view.',
                    }
                )
                feedback = 'The full-figure view recovered a tentative complete route. Refine its centerline and visible extreme tips in this enlarged CLEAN crop; previous_geometry has been transformed into this crop.'
                continue
            status('geometry_critic')
            verdict = model.ask(
                runtime,
                root / 'critic',
                prompts.critic(current),
                [
                    ('CLEAN source', root / 'input/clean.png'),
                    ('Current points and fitted centerlines; rings at headed tips', root / 'input/fitted.png'),
                ],
                lambda v: contracts.geometry_review(v, current),
                opt,
            )
            record['history'].append({'stage': 'geometry_critic', 'revision': revision, **verdict})
            record['geometry_state'] = verdict['verdict']
            save(folder / 'record.json', record)
            if verdict['verdict'] == 'accept' or refine_round >= opt['geometry_refines']:
                break
            feedback = verdict
            refine_round += 1
            revision += 1
    except Exception as exc:
        record['history'].append({'stage': 'geometry_error', 'error': str(exc)})
        record['geometry_state'] = 'unresolved'
    if not record.get('geometry'):
        status('finished', state='unresolved')
        return record
    return fit_style(source, folder, runtime, opt, slots, record)


def fit_style(source, folder, runtime, opt, slots, record):
    """Style one complete network on frozen geometry; also used by stage replay."""
    record = copy.deepcopy(record)

    def status(stage, **extra):
        record.update(stage=stage, updated_utc=now(), **extra)
        save(folder / 'record.json', record)

    # Every later stage uses the selected original geometry and its own crop.
    g = record['geometry']
    f = geo.frame(source, geo.bounds(g), folder / 'style/input', opt)
    local = geo.mapped(g, f)
    geo.draw_geometry(
        folder / 'style/input/clean.png', local, folder / 'style/input/target.png', labels=False, terminals=True
    )
    clean = folder / 'style/input/clean.png'
    target = folder / 'style/input/target.png'
    guide = None
    if any(p['start_head'] or p['end_head'] for p in g['paths']):
        guide = folder / 'style/input/head_types.png'
        shutil.copy2(Path(__file__).parent / 'assets/head_types.png', guide)
    current_style = {
        p['id']: {
            'stroke': '#000000',
            'width_px': max(0.8, opt['minimum_stroke_width_px']),
            'dash': 'solid',
            'start': {'type': 'triangle', 'width': 'med', 'length': 'med'} if p['start_head'] else None,
            'end': {'type': 'triangle', 'width': 'med', 'length': 'med'} if p['end_head'] else None,
        }
        for p in g['paths']
    }
    record.update(styles=copy.deepcopy(current_style), style_state='fallback_unresolved')
    feedback = None
    last_render = None
    for revision in range(opt['style_refines'] + 1):
        root = folder / 'style' / f'revision_{revision:02d}'
        root.mkdir(parents=True, exist_ok=True)
        before = copy.deepcopy(current_style)
        before_local = geo.local_styles(before, f)
        try:
            status('shaft', style_revision=revision)
            images = [('CLEAN target crop', clean), ('Entire network path IDs', target)]
            if last_render:
                images.append(('Previous ACTUAL PPT render, matching previous_style', last_render))
            shaft = model.ask(
                runtime,
                root / 'shaft',
                prompts.style(
                    'shaft',
                    local,
                    before_local if revision else None,
                    feedback,
                    opt['minimum_stroke_width_px'] * f['scale'],
                    size=f['size'],
                ),
                images,
                lambda v: contracts.styles(v, local['paths'], 'shaft'),
                opt,
            )
            body = geo.source_styles(shaft['styles'], f, opt['minimum_stroke_width_px'])
            for pid, s in body.items():
                s.update(start=before[pid]['start'] if revision else None, end=before[pid]['end'] if revision else None)
            save(root / 'shaft_source.json', body)
            # Preserve the successfully estimated shaft even if the head request fails.
            current_style = {
                pid: {**copy.deepcopy(s), 'start': before[pid]['start'], 'end': before[pid]['end']}
                for pid, s in body.items()
            }
            record['styles'] = copy.deepcopy(current_style)
            if any(p['start_head'] or p['end_head'] for p in g['paths']):
                # First pass shows the shaft only, avoiding a synthetic head-type
                # anchor. Refinement shows previous heads with the updated shaft.
                body_obj = {'id': record['id'], 'geometry': g, 'styles': body}
                body_render = export.render_object(body_obj, source, f, root / 'shaft_render', slots)
                status('heads')
                heads = model.ask(
                    runtime,
                    root / 'heads',
                    prompts.style('heads', local, geo.local_styles(body, f), feedback, size=f['size']),
                    [
                        ('CLEAN source', clean),
                        ('Path IDs and observed headed terminals', target),
                        (
                            'ACTUAL PPT matching shaft_style; first pass has no heads, refinement keeps previous heads',
                            body_render,
                        ),
                        (prompts.HEAD_GUIDE_LABEL, guide),
                    ],
                    lambda v: contracts.styles(v, local['paths'], 'heads'),
                    opt,
                )
                for row in heads['heads']:
                    body[row['id']].update(start=row['start'], end=row['end'])
            current_style = body
            record['styles'] = copy.deepcopy(body)
            record['style_state'] = 'unreviewed'
            save(root / 'styles_source.json', body)
            obj = {'id': record['id'], 'geometry': g, 'styles': body}
            last_render = export.render_object(obj, source, f, root / 'render', slots)
            status('style_critic')
            critic_images = [
                ('CLEAN source', clean),
                ('ACTUAL PPT render, matching current_style', last_render),
                ('Path IDs', target),
            ]
            if guide:
                critic_images.append((prompts.HEAD_GUIDE_LABEL, guide))
            verdict = model.ask(
                runtime,
                root / 'critic',
                prompts.critic(local, geo.local_styles(body, f), size=f['size']),
                critic_images,
                contracts.review,
                opt,
            )
            record['history'].append({'stage': 'style_critic', 'revision': revision, **verdict})
            record['style_state'] = verdict['verdict']
            save(folder / 'record.json', record)
            if verdict['verdict'] == 'accept':
                break
            feedback = verdict
        except Exception as exc:
            record['history'].append({'stage': 'style_error', 'revision': revision, 'error': str(exc)})
            record['style_state'] = 'unresolved'
            break
    state = (
        'completed'
        if record['geometry_state'] == 'accept' and record['style_state'] == 'accept'
        else 'completed_with_unresolved'
    )
    status('finished', state=state)
    return record
