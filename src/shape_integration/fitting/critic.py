"""Point-first visual review: minimal acceptance, image-grounded corrections."""

from pathlib import Path
from typing import Any, Dict, List, Tuple
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from ..common import read, save
from ..scope import COMPOUND_OWNERSHIP, ARROW_OWNERSHIP, PUNCTUATION_OWNERSHIP
from .contracts import protocol_error
from .observation import sanitize, sanitize_feedback, source_clipping, IDENTITY_NOTE_SCOPE
from .views import REVIEW_PALETTE as PALETTE
from .semantics import CONNECTION_EVIDENCE
from .critic_schema import ACTIONABLE, KINDS, _object, review_schema, validate_review  # noqa: F401  older modules import them from here
from .critic_prompt import part_inventory, review_prompt, source_observation_contract, target_context  # noqa: F401  older modules import them from here

SYSTEM = (
    'Compare the clean source with the model sample points and fitted paths. '
    'Check contours and topology; fill, stroke width and dash pattern belong to the later styling stage. '
    'Return one short JSON object. '
    'Every reported defect and correction must be grounded in the supplied images; '
    'never invent a mismatch or a hidden object. Correct results need no written report.'
)


def settle_reply(
    *,
    folder: Path,
    independent: Any,
    options: Dict[str, Any],
    raw: Any,
    runtime: Any,
    sam_first: Any,
    span_images: Any,
    spans: Any,
    validator: Any,
) -> Tuple[Dict[str, Any], str]:
    """Settle the reply of the critic: re-examine an accept against the source spans when there are any; return the reply and its reason."""
    if raw['decision'] == 'accept' and spans and not sam_first:
        from .source_spans import observe_source

        # A prediction-primed accept cannot silently dismiss absent source ink.
        # Explicitly occluded spans stay with the contextual source review.
        for index, span in enumerate(spans):
            ident = 'span_' + span['span']
            primary = next((r for r in raw.get('source_observations', []) if r['id'] == ident), None)
            if primary is None or primary['source_relation'] != 'supported':
                continue
            observation = observe_source(runtime, folder, span, span_images[2 * index][1], options)
            independent.append({'span': span['span'], **observation})
            if observation['visible_line'] == 'yes':
                continue
            save(folder / 'critic_primary_review.json', raw)
            raw = {
                **raw,
                'decision': 'revise' if observation['visible_line'] == 'no' else 'unresolved',
                'issues': [
                    {
                        'kind': 'geometry' if observation['visible_line'] == 'no' else 'ambiguity',
                        'parts': [span['part']],
                        'evidence': observation['source_evidence'],
                        'action': 'Reobserve the actual source contour instead of closing a proposed rectangle '
                        'across this unsupported span. Preserve supported geometry; request more '
                        'context if the connected outline leaves the crop.',
                    }
                ],
                'source_observations': [
                    {
                        **r,
                        'source_relation': ('missing' if observation['visible_line'] == 'no' else 'uncertain'),
                        'evidence': observation['source_evidence'],
                    }
                    if r['id'] == ident
                    else r
                    for r in raw['source_observations']
                ],
            }
            validator(raw)
            break
    # Controller summary is backend-derived; it is not an extra model claim.
    reason = (
        'No defect reported by critic.'
        if raw['decision'] == 'accept'
        else ' '.join(i['evidence'] for i in raw['issues'])
    )
    return raw, reason


def ask_critic(
    *,
    assess_revision: Any,
    clean_paths: Any,
    folder: Path,
    images: Any,
    job: Dict[str, Any],
    mapping: Any,
    options: Dict[str, Any],
    preceding_review: Any,
    prompt: Any,
    retry_builder: Any,
    runtime: Any,
    sam_first: Any,
    span_images: Any,
    spans: Any,
) -> Tuple[Any, Dict[str, Any], str]:
    """Assemble the images of one candidate and ask the critic; return the independent view, the reply and its reason."""
    locator = folder / 'overlay.png'
    if locator.is_file():
        label = 'TARGET OCCURRENCE: original clean crop with magenta ID locator; annotations only'
        images.append((label, locator))
        prompt['target_occurrence'] = {
            'protocol': 'shared_observer_critic_occurrence.1',
            'id': job['object_id'],
            'locator_image': label,
            'rule': 'This is the SAME source occurrence locator supplied to the observer, in the SAME crop coordinates. '
            'The rectangle is a fallible location hint, never a contour or a clipping boundary. '
            'A source-supported member of this same object or group may extend beyond the locator. '
            'Being outside it is not extra-part evidence: establish a separate peer/image owner or actual lack of source support. '
            'If the observation crop cuts that member, request context. '
            'Establish the intended physical source object from CLEAN and this locator before checking fitted parts. '
            'Previous names, colors and the fitted paths may be wrong; do not switch to a similarly named neighbor '
            'or request other independently located rows from this crop. If identity is ambiguous, report unresolved '
            'instead of treating a neighboring occurrence as a missing part.',
        }
    observation_ids = source_observation_contract(prompt, mapping)
    prompt['output_schema'] = review_schema(mapping, observation_ids, revision=assess_revision)
    if preceding_review and preceding_review['issues']:
        prompt['preliminary_sam_findings'] = {
            'issues': [
                {k: issue[k] for k in ('kind', 'parts', 'evidence', 'action')} for issue in preceding_review['issues']
            ],
            'rule': 'These are fallible preliminary findings, not required edits. Verify or dismiss each '
            'against Image 1 and the fitted paths. Report only defects supported by the source; '
            'do not copy a SAM boundary or invent a correction to agree with the preliminary check.',
        }

    def validator(raw: Dict[str, Any]) -> Dict[str, Any]:
        validate_review(raw, mapping, observation_ids, revision=assess_revision)
        return raw

    # A critic returns a short decision, not a second full geometry observation.
    # Keep its inference bounded independently of the coordinate-generation budget.
    checker = runtime.for_stage(
        shape_schema_retries=options.get('check_retries', 1),
        reasoning_effort=options.get('check_reasoning_effort', 'low'),
    )
    system = SYSTEM.replace('model sample points and fitted paths', 'fitted paths') if clean_paths else SYSTEM
    raw = checker.call(
        folder / 'calls',
        'sam_check' if sam_first else 'check',
        system,
        prompt,
        images,
        validator,
        min(options['check_max_tokens'], 16384),
        retry_builder=retry_builder(system, prompt, images, validator),
    )
    independent = []
    raw, reason = settle_reply(
        folder=folder,
        independent=independent,
        options=options,
        raw=raw,
        runtime=runtime,
        sam_first=sam_first,
        span_images=span_images,
        spans=spans,
        validator=validator,
    )
    return independent, raw, reason


def check_object(job, folder, runtime, options, *, sam_first=False, preceding_review=None):
    from .critic_retry import retry_builder

    if not (folder / 'inspection.json').exists() or not (folder / 'critic_source.png').exists():
        from .control import inspection_images

        inspection_images(
            folder, show_samples=not getattr(getattr(runtime, 'spatial_evidence', None), 'clean_fit_view', False)
        )
    local = read(folder / 'fit_local.json')
    mapping, _, _ = part_inventory(local)
    save(folder / 'critic_part_map.json', mapping)
    inspection = read(folder / 'inspection.json')
    prompt = review_prompt(job, local, {**inspection, 'sample_points_shown': False})
    clean_paths = True
    if not (folder / 'fit_geometry.png').exists():
        from .views import geometry_only

        geometry_only(
            local,
            job['frame']['actual_crop_input_size_px'],
            folder / 'fit_geometry.png',
            inspection.get('line_width_px', 3),
        )
    images = [
        ('Source with image-asset boxes', folder / 'critic_source.png'),
        ('Fitted geometry ONLY, same coordinates; no source pixels', folder / 'fit_geometry.png'),
    ]
    prompt['geometry_view_rule'] = (
        '先看干净原图，再看白底拟合图；白底图才是实际生成的几何。'
        '叠加图的原图底色不属于恢复结果。逐一比较轮廓位置、宽高、间隔及连接，'
        '数量相同不代表正确。标注框和描述不是几何证据。'
    )
    from .source_spans import inspect as inspect_spans

    spans, span_images = inspect_spans(local, job, folder) if options.get('source_span_checks') else ([], [])
    if spans:
        prompt['source_span_checks'] = {
            'spans': spans,
            'rule': 'The extra CLEAN/overlay pair magnifies a long fitted span with weak nearby source '
            'edge support. Magenta is a prediction, not a source stroke. Inspect whether '
            'the span is invented, displaced, occluded, unstroked or a real dash gap. '
            'No automatic removal follows this numeric flag. If a grouping boundary '
            'continues outside the crop, request context; do not close it along a guessed '
            'rectangle side. A material unsupported edge needs revision or unresolved.',
        }
        images.extend(span_images)
    assess_revision = False
    if job.get('revision_context'):
        from pathlib import Path

        previous = Path(job['revision_context']['source_revision'])
        if (previous / 'fit_geometry.png').exists():
            assess_revision = True
            images.append(
                ('Previous geometry ONLY, BEFORE this edit; old F labels only', previous / 'fit_geometry.png')
            )
            prompt['revision_context']['previous_part_ids'] = (
                read(previous / 'critic_part_map.json') if (previous / 'critic_part_map.json').exists() else {}
            )
            prompt['revision_comparison'] = (
                'Compare BEFORE and AFTER against the same clean source. improved requires a visible correction with no new '
                'defect or loss of supported geometry anywhere in the edit; unresolved old defects may remain. '
                'Any new defect is regressed, even if another edge improved. Use uncertain when correspondence or progress is unclear. '
                'Give one brief source-grounded observation; report remaining defects in issues as usual.'
            )
    evidence = getattr(runtime, 'spatial_evidence', None)
    if sam_first:
        prompt, images = evidence.precritic(prompt, images, job, folder)
        if 'sam_auxiliary_evidence' not in prompt:
            return None  # No matched measurement: do not run an empty SAM check.
    elif evidence is not None and hasattr(evidence, 'critic'):
        prompt, images = evidence.critic(prompt, images, job, folder)
    if prompt.get('network_connections'):
        from .connectivity import connection_views

        images.extend(connection_views(local, job, folder, evidence))
    if prompt.get('repeated_structure_check'):
        from .views import repeated_details

        images.extend(repeated_details(local, job, folder))
    independent, raw, reason = ask_critic(
        assess_revision=assess_revision,
        clean_paths=clean_paths,
        folder=folder,
        images=images,
        job=job,
        mapping=mapping,
        options=options,
        preceding_review=preceding_review,
        prompt=prompt,
        retry_builder=retry_builder,
        runtime=runtime,
        sam_first=sam_first,
        span_images=span_images,
        spans=spans,
    )
    return {
        **raw,
        'reason': reason,
        'reason_origin': 'backend_summary',
        'protocol_version': prompt['version'],
        'part_id_map': mapping,
        **({'independent_source_observations': independent} if independent else {}),
        'issues': [{**i, 'part_ids': [mapping[p] for p in i['parts']]} for i in raw['issues']],
    }


def revision_feedback(review: Dict[str, Any]) -> List[Any]:
    if review['decision'] == 'accept':
        return []
    if 'issues' not in review:  # Read-only compatibility for historical reports.
        lines = [review['reason']] + [
            f"{i['feature']}: clean source: {i['source_observation']}; previous fit: "
            f"{i['fitted_observation']}; evidence: {i['evidence']}"
            for i in review['checks']
            if i['comparison'] != 'aligned'
        ]
    else:
        lines = [
            'Address the image-supported issues below; preserve unaffected geometry and supported shared vertices.'
        ]
        for issue in review['issues']:
            owners = ', '.join(issue.get('part_ids', issue['parts'])) or 'no existing fitted counterpart'
            evidence = issue.get('evidence') or f"source: {issue['source']}; previous fit: {issue['fit']}"
            lines.append(
                f"{issue['kind']}; affected part IDs: {owners}; evidence: {evidence}; action: {issue['action']}"
            )
    return [value for line in lines if (value := sanitize_feedback(line))]
