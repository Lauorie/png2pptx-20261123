"""Before the revision loop: the crop, the seed and the empty record an object starts from."""

from typing import Any, Dict, Optional, Tuple
import math
import shutil
from pathlib import Path
from ..common import read, save
from .critic import revision_feedback
from .seed import import_seed, checked_job


def open_record(
    *,
    candidate: Any,
    expanded_edit: Any,
    expanded_source: Any,
    input_context: Any,
    item: Dict[str, Any],
    options: Dict[str, Any],
    review_seed: bool,
    root: Path,
    runtime: Any,
    seed: Optional[Dict[str, Any]],
) -> Tuple[Any, ...]:
    if seed and expanded_source:
        # A coverage scope can already fit inside the available clean crop.
        # Keep its verified geometry and the ordinary partial-edit path.
        old_crop = read(Path(seed['path']) / 'job.json')['frame']['source_crop_half_open']
        extent = input_context['coverage_source_extent_original']
        expanded_source = any(extent[i] < old_crop[i] or extent[i + 2] > old_crop[i + 2] - 1 for i in (0, 1))
        if not expanded_source:
            save(
                root / 'source_scope_reuse.json',
                {
                    'requested_extent_original': extent,
                    'existing_source_crop_half_open': old_crop,
                    'geometry_reused': bool(seed.get('fit_reused')),
                    'reason': 'complete_requested_source_scope_already_in_existing_crop',
                },
            )
    if seed and expanded_source:
        # Local-coordinate geometry cannot be reused after the observation
        # frame changes. Observe the complete source extent in a NEW frame;
        # retain the immutable old fit only as an explicitly unresolved fallback.
        checked_job(seed, candidate, item)
        if (
            seed.get('fit_reused')
            and seed.get('source_state') == 'accepted_by_model'
            and review_seed
            and review_seed.get('decision') == 'revise'
        ):
            from .revision import plan_revision

            expanded_edit = plan_revision(Path(seed['path']), review_seed)
        seed = {**seed, 'fit_reused': False}
        save(root / 'source_scope_seed.json', seed)
    seed_job = (
        import_seed(seed, root / 'revision_00', candidate, item, input_context=input_context)
        if seed and not expanded_source
        else None
    )
    save(root / 'input_context.json', input_context)
    observer = (
        runtime.for_stage(shape_schema_retries=options.get('protocol_retries', 1)) if runtime is not None else None
    )
    history, feedback, crop, revision_context = [], [], None, None
    if expanded_edit is not None:
        revision_context = expanded_edit
        feedback = revision_feedback(review_seed)
        original_scope = read(Path(seed['path']) / 'job.json')['frame']['source_crop_half_open']
        extent = input_context['coverage_source_extent_original']
        crop = [
            min(original_scope[0], math.floor(extent[0])),
            min(original_scope[1], math.floor(extent[1])),
            max(original_scope[2], math.ceil(extent[2]) + 1),
            max(original_scope[3], math.ceil(extent[3]) + 1),
        ]
    if seed_job:
        feedback = seed_job.get('revision_feedback', [])
        crop = seed_job['frame']['source_crop_half_open']
    selected = None
    corrections = 0
    contexts = 0
    sam_checked = False
    evidence = getattr(runtime, 'spatial_evidence', None)
    guard_enabled = options.get('geometry_guard_enabled', evidence is not None)
    if expanded_edit is not None:
        # Keep an immutable usable fallback before requesting the bounded
        # patch. Failure in the larger crop cannot erase accepted source parts.
        fallback = root / 'source_fallback'
        fallback.mkdir(exist_ok=True)
        for name in ('fit_local.json', 'fit_original.json', 'observation.json', 'job.json', 'clean.png', 'status.json'):
            source_file = Path(seed['path']) / name
            if source_file.exists():
                shutil.copy2(source_file, fallback / name)
        save(
            fallback / 'reused_revision.json',
            {
                **seed,
                'fit_reused': True,
                'fallback_only': True,
                'reason': 'immutable_source_fallback_for_expanded_bounded_edit',
            },
        )
        selected = fallback.name
    seen_geometry = {}
    record = {
        'object_id': candidate['id'],
        'state': 'pending',
        'selected_revision': None,
        'visual_status': 'unreviewed',
        'history': history,
        'candidate': candidate,
    }
    return (
        contexts,
        corrections,
        crop,
        evidence,
        feedback,
        guard_enabled,
        history,
        observer,
        record,
        revision_context,
        sam_checked,
        seed,
        seed_job,
        seen_geometry,
        selected,
    )
