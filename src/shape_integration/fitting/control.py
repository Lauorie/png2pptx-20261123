"""Bounded object observations, independent checks and model-selected recrops."""

import fcntl


from ..common import read, save, sha, now
from .control_crops import (
    prepared,
)  # noqa: F401  older modules import them from here
from .control_settle import settle_selection  # noqa: F401  older modules import them from here
from .control_open import open_record  # noqa: F401  older modules import them from here
from .control_observe import observe_revision  # noqa: F401  older modules import them from here
from .control_revision import run_revision  # noqa: F401  older modules import them from here
import math
from urllib.parse import quote  # noqa: F401
import shutil
from pathlib import Path  # noqa: F401
from jsonschema import Draft202012Validator  # noqa: F401
from jsonschema.exceptions import ValidationError  # noqa: F401
from PIL import Image  # noqa: F401
from PIL import ImageDraw  # noqa: F401
from PIL import ImageFont  # noqa: F401
from ..common import overlay  # noqa: F401
from ..common import valid_box  # noqa: F401
from ..common import RequestTimeout  # noqa: F401
from .local import prepare_candidate  # noqa: F401
from .local import observe_and_fit  # noqa: F401
from .observation import sanitize  # noqa: F401
from .observation import sanitize_feedback  # noqa: F401
from .observation import source_clipping  # noqa: F401
from .contracts import protocol_error  # noqa: F401
from .critic import check_object  # noqa: F401
from .critic import revision_feedback  # noqa: F401
from .paths import sample_commands  # noqa: F401
from .paths import command_strokes  # noqa: F401
from .views import REVIEW_PALETTE as PALETTE  # noqa: F401
from .views import FONT  # noqa: F401
from .views import inspection_style  # noqa: F401
from .seed import import_seed  # noqa: F401
from .seed import checked_job  # noqa: F401
from .assets import render_asset_source  # noqa: F401
from .coordinates import coordinate_mode  # noqa: F401
from .coordinates import model_size  # noqa: F401
from .coordinates import to_pixels  # noqa: F401
from .coordinates import NORM1000_BOX_CONVENTION  # noqa: F401
from .control_crops import SYSTEM  # noqa: F401
from .control_crops import context_crop  # noqa: F401
from .control_crops import inspection_images  # noqa: F401
from .control_crops import needs_more_source  # noqa: F401
from .control_crops import recrop  # noqa: F401
from .control_crops import safe_id  # noqa: F401
from .control_crops import schema  # noqa: F401
from .control_crops import validate  # noqa: F401
from .control_crops import withheld_source_context  # noqa: F401


class ObjectOwnershipError(RuntimeError):
    """A competing worker must not write receipts or errors into this object."""


def process_object(
    root,
    candidate,
    item,
    workspace,
    runtime,
    options,
    *,
    namespace,
    prepare_only=False,
    input_context=None,
    seed=None,
    image_assets=(),
    review_seed=None,
):
    """One writer owns an object's revisions, including resume and receipts."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.object.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ObjectOwnershipError('Another worker owns fitting object: ' + str(root)) from exc
        return _process_object(
            root,
            candidate,
            item,
            workspace,
            runtime,
            options,
            namespace=namespace,
            prepare_only=prepare_only,
            input_context=input_context,
            seed=seed,
            image_assets=image_assets,
            review_seed=review_seed,
        )


def _process_object(
    root,
    candidate,
    item,
    workspace,
    runtime,
    options,
    *,
    namespace,
    prepare_only=False,
    input_context=None,
    seed=None,
    image_assets=(),
    review_seed=None,
):
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / 'done.json'
    if receipt.exists():
        data = read(receipt)
        if data['record'].get('candidate') != candidate:
            raise ValueError('Completed fitting target identity changed; use a new object checkpoint')
        for name, digest in data['sha256'].items():
            if sha(root / name) != digest:
                raise ValueError('Completed fitting artifact changed: ' + name)
        if data['record'].get('stop_reason') not in {'observation_transport_failed', 'check_transport_failed'}:
            return data['record']
        # Only an explicit resume retries a transient service failure. Keep
        # validated successful calls; no extra geometry/schema retry is spent.
        receipt.unlink()
    source, input_path = workspace / item['original'], workspace / item['input']
    save(root / 'image_assets.json', [{'id': asset['id'], 'bbox_2d': asset['bbox_2d']} for asset in image_assets])
    input_context = input_context or {}
    if seed and review_seed:
        from .seed import reviewed_addition_seed

        seed = reviewed_addition_seed(seed, review_seed)
    expanded_source = input_context.get('coverage_source_extent_original') is not None
    expanded_edit = None
    (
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
    ) = open_record(
        candidate=candidate,
        expanded_edit=expanded_edit,
        expanded_source=expanded_source,
        input_context=input_context,
        item=item,
        options=options,
        review_seed=review_seed,
        root=root,
        runtime=runtime,
        seed=seed,
    )
    for revision in range(1 + options['max_revisions'] + options['max_context_rounds']):
        folder = root / f'revision_{revision:02d}'
        job = (
            seed_job
            if revision == 0 and seed_job
            else prepared(
                source,
                candidate,
                item,
                folder,
                options,
                crop,
                feedback,
                input_context,
                spatial_evidence=getattr(runtime, 'spatial_evidence', None),
                revision_context=revision_context,
            )
        )
        if prepare_only:
            save(root / 'record.json', record)
            return record
        leave, contexts, corrections, crop, evidence, feedback, revision_context, sam_checked, selected = run_revision(
            candidate=candidate,
            contexts=contexts,
            corrections=corrections,
            crop=crop,
            evidence=evidence,
            feedback=feedback,
            folder=folder,
            guard_enabled=guard_enabled,
            history=history,
            input_path=input_path,
            item=item,
            job=job,
            namespace=namespace,
            observer=observer,
            options=options,
            record=record,
            review_seed=review_seed,
            revision=revision,
            revision_context=revision_context,
            root=root,
            runtime=runtime,
            sam_checked=sam_checked,
            seed=seed,
            seen_geometry=seen_geometry,
            selected=selected,
            source=source,
        )
        if leave:
            break
    selected = settle_selection(
        candidate=candidate,
        history=history,
        image_assets=image_assets,
        input_context=input_context,
        item=item,
        options=options,
        record=record,
        root=root,
        seed=seed,
        selected=selected,
    )
    record.update(selected_revision=selected, finished_utc=now(), context_rounds=contexts, corrections=corrections)
    save(root / 'record.json', record)
    hashes = {
        str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'done.json'
    }
    save(receipt, {'record': record, 'sha256': hashes})
    return record
