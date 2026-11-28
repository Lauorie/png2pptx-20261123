"""Bounded object observations, independent checks and model-selected recrops."""

import math
import fcntl
from urllib.parse import quote
import shutil
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from PIL import Image, ImageDraw, ImageFont

from ..common import read, save, sha, now, overlay, valid_box, RequestTimeout
from .local import prepare_candidate, observe_and_fit
from .observation import sanitize, sanitize_feedback, source_clipping
from .contracts import protocol_error
from .critic import check_object, revision_feedback
from .paths import sample_commands, command_strokes
from .views import REVIEW_PALETTE as PALETTE, FONT, inspection_style
from .seed import import_seed, checked_job
from .assets import render_asset_source
from .coordinates import coordinate_mode, model_size, to_pixels, NORM1000_BOX_CONVENTION
from .control_crops import (
    SYSTEM,
    context_crop,
    inspection_images,
    needs_more_source,
    prepared,
    recrop,
    safe_id,
    schema,
    validate,
    withheld_source_context,
)  # noqa: F401  older modules import them from here
from .control_settle import settle_selection  # noqa: F401  older modules import them from here
from .control_open import open_record  # noqa: F401  older modules import them from here
from .control_observe import observe_revision  # noqa: F401  older modules import them from here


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
        try:
            entry, reused, status = observe_revision(
                evidence=evidence,
                folder=folder,
                history=history,
                job=job,
                namespace=namespace,
                observer=observer,
                options=options,
                review_seed=review_seed,
                revision=revision,
                seed=seed,
            )
            if status.get('failed_replacements'):
                record.update(
                    state='unresolved',
                    stop_reason='revision_fit_failed',
                    reason='Previous geometry retained; replacement fitting failed for: '
                    + ', '.join(status['failed_replacements']),
                )
                break
            if guard_enabled and status['status'] == 'finished' and status.get('part_counts', {}).get('succeeded', 0):
                from .geometry_guard import compare_revision, geometry_signature, VERSION

                fit = read(folder / 'fit_original.json')
                signature = geometry_signature(fit)
                complete = fit['fit_status'] == 'ok' and fit['observation_status'] == 'ok'
                guard = {'version': VERSION, 'decision': 'abstain', 'reason': 'initial_geometry'}
                if complete and signature in seen_geometry:
                    guard.update(
                        decision='stop', reason='repeated_geometry', retained_revision=seen_geometry[signature]
                    )
                elif selected:
                    guard = compare_revision(
                        read(root / selected / 'fit_original.json'), fit, source, evidence, candidate
                    )
                    guard['retained_revision'] = selected
                    # An abstaining numeric guard leaves the decision to the
                    # existing post-edit critic, which already sees BEFORE,
                    # AFTER, CLEAN and SAM. No independent vetoing agent.
                save(folder / 'geometry_guard.json', guard)
                entry['geometry_guard'] = guard
                if guard['decision'] in {'stop', 'rollback'}:
                    previous_review = history[-2].get('review', {}) if len(history) > 1 else {}
                    absent_source = any(
                        r.get('visible_line') == 'no'
                        for r in previous_review.get('independent_source_observations', [])
                    )
                    if (
                        guard['reason'] == 'repeated_geometry'
                        and absent_source
                        and contexts < options['max_context_rounds']
                    ):
                        # The old local crop just reproduced a source-disproved
                        # closure. Spend the existing context allowance once;
                        # do not certify it or start another geometry loop.
                        feedback = revision_feedback(previous_review)
                        reason = (
                            'The local edit reproduced a contour independently contradicted by CLEAN. '
                            'Inspect the full image and include the COMPLETE connected source outline; '
                            'the localization box and shape kind are fallible. ' + ' '.join(feedback)
                        )
                        next_crop = context_crop(
                            candidate,
                            item,
                            source,
                            input_path,
                            root / f'context_{contexts:02d}',
                            runtime,
                            options,
                            reason,
                            job,
                        )
                        if next_crop != job['frame']['source_crop_half_open']:
                            guard.update(
                                decision='recrop', reason='repeated_source_conflict', retained_revision=selected
                            )
                            save(folder / 'geometry_guard.json', guard)
                            contexts += 1
                            crop = next_crop
                            revision_context = None
                            continue
                    selected = guard['retained_revision']
                    record.update(
                        state='unresolved',
                        stop_reason='geometry_stalled'
                        if guard['decision'] == 'stop'
                        else 'geometry_regression_blocked',
                        reason='Previous geometry retained: ' + guard['reason'],
                    )
                    break  # No extra critic or observation can override this veto.
                if complete:
                    seen_geometry[signature] = folder.name
            if (
                status.get('part_counts', {}).get('succeeded', 0)
                or status.get('revision_merge', {}).get('removed_ids')
                and status['status'] == 'finished'
            ):
                # Keep the first fit as an explicitly unverified baseline.
                # A replacement must pass the existing critic before commit.
                if selected is None or not options['check_enabled']:
                    selected = folder.name
                else:
                    record['unaccepted_revision'] = folder.name
            if status['status'] != 'finished':
                failure = status.get('failure_kind')
                record.update(
                    state='unresolved',
                    stop_reason='observation_timeout'
                    if failure == 'request_timeout'
                    else 'observation_transport_failed'
                    if failure == 'model_transport'
                    else 'observation_refused'
                    if failure == 'model_refused'
                    else 'observation_protocol_exhausted',
                    reason=status.get('error', 'Observation failed'),
                )
                break
            action = 'revise'
            reason = 'Reobserve the whole target and return complete geometry.'
            next_feedback = []
            review = None
            if status['status'] == 'finished':
                action = 'needs_context' if status['observation_status'] == 'needs_context' else 'revise'
                reason = status.get('reason', '') or 'Review all parts and their point references from the clean image.'
                removal = status.get('revision_merge', {})
                if (
                    status['observation_status'] == 'unsupported'
                    and removal.get('removed_ids')
                    and not removal.get('preserved_ids')
                    and not removal.get('unrepaired_ids')
                    and not status.get('part_counts', {}).get('observed')
                ):
                    # An explicit removal-only edit is a completed decision.
                    # Falling back to the old usable fit resurrects the rejected object.
                    selected = None
                    record.pop('unaccepted_revision', None)
                    record.update(
                        state='accepted_by_model',
                        visual_status='removed_by_model',
                        removed_part_ids=removal['removed_ids'],
                        reason=reason,
                    )
                    break
                if status['observation_status'] == 'unsupported':
                    record.update(state='unsupported', reason=reason)
                    break
                if status.get('part_counts', {}).get('failed') and not status['part_counts'].get('succeeded'):
                    failed = read(folder / 'fit_local.json')['parts']
                    reason = 'Numerical fitting failed: ' + '; '.join(
                        f"{p['id']} ({p['kind']}): {p.get('error', 'invalid geometry')}" for p in failed
                    )
                    reason += ' Reobserve these contours from CLEAN using the appropriate primitive or path.'
                clipped = False
                if options.get('recover_clipped_partial') and status['observation_status'] == 'partial':
                    fit = read(folder / 'fit_local.json')
                    clipped = needs_more_source(fit.get('bbox_2d'), job) or withheld_source_context(job)
                if clipped or status['observation_status'] == 'needs_context':
                    action = 'needs_context'
                    reason = (
                        status.get('reason')
                        or 'Incomplete target touches the crop boundary; inspect the complete target.'
                    )
                    next_feedback = [sanitize_feedback(reason)]
                elif status.get('part_counts', {}).get('succeeded', 0) and options['check_enabled']:
                    evidence = getattr(runtime, 'spatial_evidence', None)
                    inspection_images(folder, show_samples=not getattr(evidence, 'clean_fit_view', False))
                    sam_review = None
                    supplied_review = review_seed if revision == 0 and reused else None
                    if not supplied_review and not sam_checked and getattr(evidence, 'precheck_enabled', False):
                        sam_checked = True
                        try:
                            sam_review = check_object(job, folder, runtime, options, sam_first=True)
                            if sam_review is not None:
                                save(folder / 'sam_review.json', sam_review)
                                entry['sam_review'] = sam_review
                        except (RuntimeError, ValueError) as exc:
                            entry['sam_check_error'] = str(exc)
                    try:
                        review = supplied_review or (
                            check_object(job, folder, runtime, options, preceding_review=sam_review)
                            if sam_review is not None
                            else check_object(job, folder, runtime, options)
                        )
                    except (RuntimeError, ValueError) as exc:
                        entry['check_error'] = str(exc)
                        record.update(
                            state='unresolved',
                            stop_reason='check_timeout'
                            if isinstance(exc, RequestTimeout)
                            else 'check_transport_failed'
                            if type(exc).__name__ == 'ModelTransportError'
                            else 'check_refused'
                            if type(exc).__name__ == 'ModelRefusedError'
                            else 'check_protocol_exhausted',
                            error=str(exc),
                        )
                        break
                    save(folder / 'review.json', review)
                    entry['review'] = review
                    action, reason = review['decision'], review['reason']
                    next_feedback = revision_feedback(review)
                    if action == 'unresolved':
                        record.update(state='unresolved', stop_reason='critic_uncertain', reason=reason)
                        break
                    if (
                        action == 'revise'
                        and job.get('revision_context')
                        and status['fit_status'] == 'ok'
                        and status['observation_status'] == 'ok'
                        and review.get('revision_effect', {}).get('outcome') == 'improved'
                        and job['revision_context']['source_revision'] == str(root / selected)
                    ):
                        # The same BEFORE/AFTER critic confirms a correction
                        # without new defects. Keep it as an unresolved baseline;
                        # an old residual defect must not undo the corrected edge.
                        selected = folder.name
                        record.pop('unaccepted_revision', None)
                        record.setdefault('retained_improvements', []).append(
                            {'revision': folder.name, 'evidence': review['revision_effect']['evidence']}
                        )
                    if action == 'accept' and status['fit_status'] == 'ok' and status['observation_status'] == 'ok':
                        selected = folder.name
                        record.pop('unaccepted_revision', None)
                        record.update(state='accepted_by_model', visual_status='accepted_by_model', reason=reason)
                        break
                    if action == 'accept':
                        if not status.get('part_counts', {}).get('failed', 0):
                            # A historical partial flag is not an actionable edit.
                            # Preserve the warning without contradicting an empty
                            # visual accept by asking another agent to redraw all.
                            record.update(
                                state='unresolved',
                                stop_reason='partial_without_actionable_revision',
                                visual_status='critic_accept_incomplete',
                                reason=status.get('reason')
                                or 'Partial geometry retained; critic supplied no repair target.',
                            )
                            break
                        action = 'revise'  # A checker cannot erase known incomplete geometry.
                        reason = status.get('reason') or 'Some observed parts are missing or failed numerical fitting.'
                        next_feedback = [sanitize_feedback(reason)]
                    if action == 'reject':
                        record.update(state='rejected_by_model', visual_status='rejected_by_model', reason=reason)
                        break
                elif status['fit_status'] == 'ok' and not options['check_enabled']:
                    record.update(state='fitted_unreviewed')
                    break
            record.update(state='unresolved', reason=reason)
            if action == 'needs_context':
                if contexts >= options['max_context_rounds']:
                    record['stop_reason'] = 'context_budget_exhausted'
                    break
                next_crop = context_crop(
                    candidate,
                    item,
                    source,
                    input_path,
                    root / f'context_{contexts:02d}',
                    runtime,
                    options,
                    '\n'.join(next_feedback) if next_feedback else reason,
                    job,
                )
                if next_crop == job['frame']['source_crop_half_open']:
                    record['stop_reason'] = 'repeated_context'
                    break
                contexts += 1
                crop = next_crop
                revision_context = None
            else:
                if corrections >= options['max_revisions']:
                    record['stop_reason'] = 'revision_budget_exhausted'
                    break
                corrections += 1
                from .revision import plan_revision

                revision_context = plan_revision(folder, review)
                crop = list(job['frame']['source_crop_half_open'])
            feedback = next_feedback or [sanitize_feedback(reason)]
        except Exception as exc:
            record.update(
                state='unresolved',
                stop_reason='request_timeout' if isinstance(exc, RequestTimeout) else 'execution_error',
                error=str(exc),
            )
            break
        finally:
            record['selected_revision'] = selected
            save(root / 'record.json', record)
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
