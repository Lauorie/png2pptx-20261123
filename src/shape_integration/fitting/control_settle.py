"""After the revision loop: settle which fit of an object is kept, and refine it against the source frame."""

from typing import Any, Dict, List, Optional
import shutil
from pathlib import Path
from PIL import Image
from ..common import read, save
from .seed import import_seed


def settle_selection(
    *,
    candidate: Any,
    history: List[Dict[str, Any]],
    image_assets: Any,
    input_context: Any,
    item: Dict[str, Any],
    options: Dict[str, Any],
    record: Dict[str, Any],
    root: Path,
    seed: Optional[Dict[str, Any]],
    selected: Any,
) -> Any:
    if selected and record.get('stop_reason') == 'revision_budget_exhausted' and record.get('unaccepted_revision'):
        # A critic finding on one new part must not erase unrelated additions
        # when every previous native contour was preserved exactly.
        from .partial_additions import select as select_additions
        from .adapter import transform_fit

        attempted = root / record['unaccepted_revision']
        reviewed = read(attempted / 'review.json') if (attempted / 'review.json').exists() else {}
        attempted_job = read(attempted / 'job.json')
        partial = select_additions(
            read(root / selected / 'fit_local.json'),
            read(attempted / 'fit_local.json'),
            reviewed,
            attempted_job.get('revision_context'),
        )
        if partial:
            fitted, audit = partial
            target = root / 'partial_additions'
            target.mkdir(exist_ok=True)
            save(target / 'fit_local.json', fitted)
            save(target / 'fit_original.json', transform_fit(fitted))
            for name in attempted_job['input_sha256']:
                destination = target / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(attempted / name, destination)
            save(target / 'job.json', attempted_job)
            save(target / 'observation.json', fitted['observation'])
            save(
                target / 'status.json',
                {
                    'status': 'finished',
                    'observation_status': 'partial',
                    'fit_status': 'partial',
                    'part_counts': fitted['part_counts'],
                    'partial_additions': audit,
                },
            )
            save(
                target / 'selection.json',
                {**audit, 'baseline_revision': selected, 'attempted_revision': record['unaccepted_revision']},
            )
            record.update(
                partial_additions_commit=audit, selection_reason='retain_reviewed_additions_preserve_old_geometry'
            )
            selected = target.name
    from .seed import reviewed_coverage_recovery

    recovered = reviewed_coverage_recovery(history, selected)
    if recovered:
        record['coverage_recovery_retained'] = selected
    fresh = seed and not seed['fit_reused'] and seed.get('fallback_fit_available') and not recovered
    shrunk = False
    if fresh and selected and record['state'] == 'accepted_by_model':
        from .repair_guard import discards_base

        # An accepted repair that was only asked to add parts must not drop the rest.
        shrunk = discards_base(
            (input_context or {}).get('coverage_source_requests', []),
            read(Path(seed['path']) / 'fit_original.json'),
            read(root / selected / 'fit_original.json'),
        )
    if fresh and (record['state'] != 'accepted_by_model' or shrunk):
        # Fresh observation must be free to change the decomposition. Its
        # failed attempt must not erase the previous usable geometry, however.
        import_seed({**seed, 'fit_reused': True}, root / 'revision_baseline', candidate, item)
        record.update(
            attempted_revision=selected,
            state='unresolved',
            selection_reason='repair_discarded_previous_geometry'
            if shrunk
            else 'fresh_observation_not_accepted_preserve_previous_geometry',
        )
        selected = 'revision_baseline'
    if selected and options.get('source_frame_refinement', True):
        from .source_boxes import register
        from .adapter import transform_fit

        previous = root / selected
        fitted = read(previous / 'fit_local.json')
        job = read(previous / 'job.json')
        from .frames import FitFrame

        frame = FitFrame.from_metadata(job['frame'])
        owned_regions = [frame.to_local(a['bbox_2d'][:2]) + frame.to_local(a['bbox_2d'][2:]) for a in image_assets]
        with Image.open(previous / 'clean.png') as clean:
            registration = register(fitted, job, clean, owned_regions=owned_regions)
        save(root / 'source_registration.json', registration)
        conflicts = [
            r
            for r in registration
            if r.get('reason') in ('compact_source_count_conflict', 'source_primitive_count_conflict')
            and not r.get('missing_members_recovered')
        ]
        if conflicts:
            # The existing coverage review owns missing content. Preserve the
            # measured disagreement there without inventing another member or
            # launching a second reviewer inside numerical registration.
            record['source_registration_conflicts'] = conflicts
        else:
            record.pop('source_registration_conflicts', None)
        geometry_applied = any(r.get('applied') for r in registration)
        metadata_parts = [r['part_id'] for r in registration if r.get('metadata_only')]
        if geometry_applied or metadata_parts:
            registered = root / 'source_registered'
            if not registered.exists():
                shutil.copytree(previous, registered)
            save(registered / 'fit_before_registration.json', read(previous / 'fit_original.json'))
            save(registered / 'fit_local.json', fitted)
            save(registered / 'fit_original.json', transform_fit(fitted))
            save(registered / 'observation.json', fitted['observation'])
            status_path = registered / 'status.json'
            if status_path.exists():
                source_status = read(status_path)
                source_status.update(part_counts=fitted['part_counts'])
                if geometry_applied:
                    source_status['source_primitive_registration'] = True
                if metadata_parts:
                    source_status['declared_ownership_repaired'] = True
                save(status_path, source_status)
            save(registered / 'source_registration.json', registration)
            record['source_registration'] = {
                'source_revision': selected,
                'applied_parts': [r['part_id'] for r in registration if r.get('applied')],
                'evidence': (
                    'one_to_one_source_identity_and_four_stroke_sides'
                    if geometry_applied
                    else 'confirmed_source_family_role_metadata'
                ),
                'model_acceptance_unchanged': True,
            }
            if metadata_parts:
                record['source_registration']['metadata_only_parts'] = metadata_parts
            selected = 'source_registered'
    return selected
