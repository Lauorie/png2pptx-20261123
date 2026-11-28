"""Unified experimental localization -> fitting -> checks -> scene/export runner."""

from typing import Any, Dict, Tuple

import copy
import fcntl
import json
import shutil
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

from . import batch, image_bridge
from .common import read, save, sha, digest, now, usage, valid_box
from .fitting.control import process_object, safe_id, ObjectOwnershipError
from .fitting.context import identity_context
from .fitting.coverage import review as coverage_review
from .fitting.scene import assemble, export
from .fitting.coordinates import coordinate_mode, NORM1000_CONVENTION
from .pipeline_report import append_styling, audit, case_report, report  # noqa: F401  older modules import them from here
from .pipeline_inputs import IMPORT_FILES, import_localization, source_manifest, validate_candidates  # noqa: F401  older modules import them from here


def run_case(
    workspace,
    root,
    item,
    runtime,
    config,
    fit_pool,
    source,
    provenance,
    prepare_only,
    style_render_slots=None,
    style_pixel_slots=None,
):
    folder = root / 'cases' / safe_id(item['id'])
    fitted = folder / 'fitting'
    fitted.mkdir(parents=True, exist_ok=True)
    for name, key in [('original', 'source_sha256'), ('input', 'input_sha256')]:
        if sha(workspace / item[name]) != item[key]:
            raise ValueError('Input image changed')
    upstream = (
        import_localization(folder, source, item, provenance)
        if source is not None
        else batch.case(root, item, workspace, runtime)
    )
    data = read(folder / 'geometry.json')
    validate_candidates(data, item)
    candidates = copy.deepcopy(data['objects'])
    localized = copy.deepcopy(candidates)
    resume = fitted / 'resume_candidates.json'
    retained = {}
    if resume.exists():
        retained = read(resume)
        if retained['source_sha256'] != item['source_sha256'] or retained['localization_sha256'] != sha(
            folder / 'geometry.json'
        ):
            raise ValueError('Retained candidates belong to different source/localization')
        validate_candidates({**data, 'objects': retained['objects']}, item)
        prior = {c['id']: c for c in retained['objects']}
        if any(prior.get(c['id']) != c for c in localized):
            raise ValueError('Retained candidate changes the original localization')
        candidates = copy.deepcopy(retained['objects'])
    localization_history = read(folder / 'shapes/history.json') if (folder / 'shapes/history.json').exists() else []
    assets = (
        read(folder / 'dedup/image_boxes_original.json')['assets']
        if (folder / 'dedup/image_boxes_original.json').exists()
        else []
    )
    selection = config.get('fit_selection')
    if selection is not None:
        ids = {o['object_id'] for o in selection if o['case_id'] == item['id']}
        if not ids <= {o['id'] for o in candidates}:
            raise ValueError('Selected candidate missing after localization')
        candidates = [o for o in candidates if o['id'] in ids]
    options = config['fitting']
    records = {}
    coverage = []
    stage_runtime = (
        runtime.for_stage(shape_schema_retries=options.get('context_retries', 1)) if runtime is not None else None
    )

    def checkpoint(state: str) -> Tuple[Any, ...]:
        save(
            fitted / 'candidates.json',
            {'objects': candidates, 'upstream_geometry_sha256': sha(folder / 'geometry.json')},
        )
        scene = assemble(fitted, item, candidates, records, upstream, coverage)
        if state != 'running':
            export(scene, fitted, workspace / item['original'])
        return scene, case_report(fitted, scene, records, state)

    pending = candidates.copy()
    last_checkpoint = 0.0
    repair_requests = {r['object_id']: r for r in retained.get('repair_existing', [])}
    previous_scene = read(retained['previous_scene']) if retained.get('previous_scene') else None
    if previous_scene is not None:
        if previous_scene['source_sha256'] != item['source_sha256']:
            raise ValueError('Retained scene belongs to a different original image')
        if (
            retained.get('previous_scene_sha256')
            and sha(retained['previous_scene']) != retained['previous_scene_sha256']
        ):
            raise ValueError('Retained source scene changed')

    def fit_candidate(candidate: Dict[str, Any], index: int, context: Dict[str, Any]) -> Dict[str, Any]:
        target = fitted / 'objects' / candidate['id']
        kwargs = dict(
            namespace=root.name + '/' + item['id'],
            prepare_only=prepare_only,
            image_assets=assets,
            input_context=context,
        )
        repair = repair_requests.get(candidate['id'])
        if repair is None:
            return process_object(target, candidate, item, workspace, stage_runtime, options, **kwargs)
        receipt = target / 'done.json'
        if receipt.exists():
            completed = read(receipt)['record']
            if completed.get('source_repair_request_sha256') == digest(repair) and completed.get('stop_reason') not in (
                'observation_transport_failed',
                'check_transport_failed',
            ):
                return process_object(target, candidate, item, workspace, stage_runtime, options, **kwargs)
        from .fitting.coverage_evidence import repair_context

        kwargs['input_context'] = repair_context(context, repair)
        from .fitting.seed import revision_seed
        from .fitting.control import process_object as revise_object

        seed = revision_seed(target)
        child = target / f'coverage_repair_{index:02d}_{digest({"repair":repair,"seed":seed})[:12]}'
        review = {
            'decision': 'revise',
            'reason': 'Coverage identified source-supported part corrections',
            'issues': [{**i, 'parts': []} for i in repair['issues']],
        }
        # A confirmed repair without reusable geometry needs a fresh observation.
        # Numerical availability alone does not authorize retaining an old fit.
        result = revise_object(
            child,
            candidate,
            item,
            workspace,
            stage_runtime,
            options,
            seed=seed if seed['fallback_fit_available'] else None,
            review_seed=review,
            **kwargs,
        )
        result = copy.deepcopy(result)
        result['source_repair_request_sha256'] = digest(repair)
        if result.get('selected_revision'):
            result['selected_revision'] = child.name + '/' + result['selected_revision']
        for entry in result.get('history', []):
            if entry.get('directory'):
                entry['directory'] = child.name + '/' + entry['directory']
        save(target / 'record.json', result)
        hashes = {
            str(p.relative_to(target)): sha(p) for p in target.rglob('*') if p.is_file() and p != target / 'done.json'
        }
        save(target / 'done.json', {'record': result, 'sha256': hashes})
        return result

    for index in range(options['coverage_rounds'] + 1):
        evidence = getattr(stage_runtime, 'spatial_evidence', None)
        if evidence is not None:
            evidence.set_inventory(candidates)
        jobs = {
            fit_pool.submit(
                fit_candidate,
                c,
                index,
                identity_context(
                    c,
                    localized + [o for o in candidates if o['id'] not in {q['id'] for q in localized}],
                    assets,
                    localization_history,
                    options['crop_padding'],
                    exclude_shape_relations=options.get('exclude_shape_neighbor_relations', ()),
                    represented_scene=scene if index else previous_scene,
                ),
            ): c
            for c in pending
        }
        for future in as_completed(jobs):
            candidate = jobs[future]
            oid = candidate['id']
            try:
                record = future.result()
            except ObjectOwnershipError:
                raise  # Never overwrite another worker's object with runner_error.json.
            except Exception as exc:
                record = {
                    'object_id': oid,
                    'state': 'unresolved',
                    'error': str(exc),
                    'selected_revision': None,
                    'history': [],
                }
                save(fitted / 'objects' / oid / 'runner_error.json', record)
            records[oid] = record
            if time.monotonic() - last_checkpoint >= 10:
                checkpoint('running')
                last_checkpoint = time.monotonic()
            print(
                json.dumps(
                    {
                        'case': item['id'],
                        'object': oid,
                        'state': record['state'],
                        'processed': len(records),
                        'candidates': len(candidates),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        scene, summary = checkpoint('prepared' if prepare_only else 'fitted')
        if prepare_only or index == options['coverage_rounds']:
            break
        coverage_folder = (
            fitted / f'coverage_{index:02d}_{digest({"scene":scene,"candidates":candidates,"assets":assets})[:12]}'
        )
        try:
            assets = read(folder / 'dedup/image_boxes_original.json')['assets']
            review = coverage_review(
                scene,
                item,
                workspace,
                coverage_folder,
                stage_runtime,
                options,
                candidates,
                assets,
                config['iou_threshold'],
                index,
            )
            coverage.append(review)
            pending = list(review['new_objects'])
            candidates.extend(pending)
            repair_requests = {r['object_id']: r for r in review.get('repair_existing', [])}
            pending.extend(c for c in candidates if c['id'] in repair_requests)
            if not pending:
                break
        except Exception as exc:
            error = {'round': index, 'error': str(exc), 'status': 'unresolved'}
            save(coverage_folder / 'runner_error.json', error)
            coverage.append(error)
            break
    state = 'prepared' if prepare_only else 'completed'
    # Execution completion does not erase fitting, upstream or coverage uncertainty.
    if not prepare_only and (
        scene['counts']['unresolved_objects']
        or upstream.get('errors')
        or upstream.get('local_failures')
        or upstream.get('image_conflict_deferred_ids')
        or data.get('dedup_provenance', {}).get('deferred_ids')
        or upstream.get('image_unresolved_ids')
        or upstream.get('image_coverage_status') != 'complete'
        or any(
            r.get('error')
            or r.get('image_conflict_deferred_ids')
            or r.get('review', {}).get('uncertain')
            or r.get('review', {}).get('possible_duplicates')
            or r.get('review', {}).get('status') == 'uncertain'
            or r.get('new_objects')
            for r in coverage
        )
    ):
        state = 'completed_with_unresolved'
    scene, summary = checkpoint(state)
    if config.get('styling_enabled') and not prepare_only:
        summary = append_styling(
            workspace,
            folder,
            item,
            scene,
            summary,
            runtime,
            config,
            fit_pool,
            style_render_slots or threading.BoundedSemaphore(1),
            style_pixel_slots,
        )
    if config.get('arrows_enabled') and not prepare_only:
        from .arrows.runner import append

        summary = append(
            workspace,
            folder,
            item,
            summary,
            runtime,
            config,
            fit_pool,
            style_render_slots or threading.BoundedSemaphore(1),
        )
    if config.get('image_export_enabled') and not prepare_only:
        from .composition import append as append_images

        summary = append_images(
            workspace, folder, item, summary, config, style_render_slots or threading.BoundedSemaphore(1)
        )
    if config.get('texts_enabled') and not prepare_only:
        from .texts.runner import append as append_texts

        summary = append_texts(
            workspace,
            folder,
            item,
            summary,
            runtime,
            config,
            fit_pool,
            style_render_slots or threading.BoundedSemaphore(1),
        )
    return summary


def run(workspace, root, config, items, runtime, *, localization_source=None, prepare_only=False):
    if prepare_only and localization_source is None:
        raise ValueError('Prepare-only requires existing localization; it never calls models')
    provenance = source_manifest(localization_source, items)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        batch.freeze(workspace, root, config, items, provenance)
        if runtime is not None:
            image_bridge.configure(runtime)
        summaries = {}
        report(root, items, summaries, prepare_only)
        style_render_slots = threading.BoundedSemaphore(config.get('styling', {}).get('render_workers', 2))
        style_pixel_slots = threading.BoundedSemaphore(config.get('styling', {}).get('pixel_workers', 4))
        with (
            ThreadPoolExecutor(max_workers=config['fitting']['workers']) as fitting_pool,
            ThreadPoolExecutor(max_workers=config['case_workers']) as cases,
        ):
            futures = {
                cases.submit(
                    run_case,
                    workspace,
                    root,
                    item,
                    runtime,
                    config,
                    fitting_pool,
                    localization_source,
                    provenance,
                    prepare_only,
                    style_render_slots,
                    style_pixel_slots,
                ): item
                for item in items
            }
            for future in as_completed(futures):
                item = futures[future]
                try:
                    summaries[item['id']] = future.result()
                except Exception as exc:
                    summaries[item['id']] = {'id': item['id'], 'state': 'failed', 'error': str(exc)}
                    save(root / 'cases' / item['id'] / 'pipeline_error.json', summaries[item['id']])
                report(root, items, summaries, prepare_only)
        save(root / 'audit.json', audit(root, config))
        summary = report(root, items, summaries, prepare_only)
        return summary
