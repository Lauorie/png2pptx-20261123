"""What a geometry review must contain, and the check that a reply does."""

from typing import Any, Dict

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from .contracts import protocol_error


ACTIONABLE = {'missing', 'extra', 'geometry', 'topology', 'occlusion'}


KINDS = sorted(ACTIONABLE | {'ownership', 'context', 'ambiguity', 'wrong_target'})


def _object(properties: Dict[str, Any]) -> Dict[str, Any]:
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def review_schema(part_ids=None, observation_ids=(), *, revision=False):
    text = {'type': 'string', 'minLength': 1}
    ident = {**text, **({'enum': list(part_ids)} if part_ids is not None else {})}
    issue = _object(
        {
            'kind': {
                'enum': KINDS,
                'description': 'extra removes an ENTIRE unsupported part. Use geometry/topology to repair segments of a source-supported part.',
            },
            'parts': {'type': 'array', 'items': ident, 'uniqueItems': True},
            'evidence': {
                **text,
                'description': 'Locate the visible source feature and its actual point/path mismatch; for hidden geometry state the visible constraints.',
            },
            'action': {
                **text,
                'description': 'Specific correction supported by that evidence, or exactly what evidence is needed.',
            },
        }
    )
    properties = {
        'decision': {'enum': ['accept', 'revise', 'needs_context', 'reject', 'unresolved']},
        'issues': {'type': 'array', 'items': issue},
    }
    if revision:
        properties['revision_effect'] = _object(
            {'outcome': {'enum': ['improved', 'unchanged', 'regressed', 'uncertain']}, 'evidence': text}
        )
    if observation_ids:
        relations = ['supported', 'occluded', 'missing', 'uncertain']
        if any(ident.startswith('coverage_request_') for ident in observation_ids):
            relations.append('not_present')
        properties['source_observations'] = {
            'type': 'array',
            'minItems': len(observation_ids),
            'maxItems': len(observation_ids),
            'items': _object(
                {'id': {'enum': list(observation_ids)}, 'source_relation': {'enum': relations}, 'evidence': text}
            ),
        }
    return _object(properties)


def validate_review(raw, part_ids, observation_ids=(), *, revision=False):
    try:
        Draft202012Validator(review_schema(part_ids, observation_ids, revision=revision)).validate(raw)
    except ValidationError as exc:
        raise ValueError(protocol_error(exc)) from exc
    kinds = {i['kind'] for i in raw['issues']}
    for index, issue in enumerate(raw['issues']):
        if issue['kind'] == 'extra' and len(issue['parts']) != 1:
            raise ValueError(
                f'issues.{index}.parts: extra removes exactly one whole part. Identify that unsupported F part; for a family count/layout mismatch use topology and preserve supported members.'
            )
        if not issue['parts'] and issue['kind'] in {'extra', 'geometry', 'topology', 'occlusion'}:
            raise ValueError(
                f'issues.{index}.parts: identify affected F labels; missing/context/ownership/ambiguity/wrong_target may have no fitted part'
            )
        if any(not issue[k].strip() for k in ('evidence', 'action')):
            raise ValueError(f'issues.{index}: evidence and action must contain concrete information')
    decision = raw['decision']
    if observation_ids:
        observed = raw['source_observations']
        if {r['id'] for r in observed} != set(observation_ids) or len({r['id'] for r in observed}) != len(observed):
            raise ValueError('source_observations: resolve each flagged source observation exactly once')
        if any(not r['evidence'].strip() for r in observed):
            raise ValueError('source_observations: concrete source evidence is required')
        if any(r['source_relation'] == 'not_present' and not r['id'].startswith('coverage_request_') for r in observed):
            raise ValueError('source_observations: not_present only dismisses a disproven coverage request')
        if decision == 'accept' and any(r['source_relation'] in ('missing', 'uncertain') for r in observed):
            raise ValueError('decision: accept contradicts a missing or uncertain source observation')
    if decision == 'accept' and raw['issues']:
        raise ValueError('decision: accept contradicts nonempty issues; resolve the defect or material doubt')
    if decision != 'accept' and not raw['issues']:
        raise ValueError('issues: a non-accept decision requires image evidence and a specific action')
    if decision == 'revise' and not kinds <= ACTIONABLE:
        raise ValueError(
            'decision: revise requires actionable geometry defects; resolve material ownership/context ambiguity first'
        )
    if decision == 'needs_context' and 'context' not in kinds:
        raise ValueError('decision: needs_context requires an actual clipping or insufficient-context issue')
    if decision == 'unresolved' and not kinds & {'ownership', 'ambiguity'}:
        raise ValueError('decision: unresolved requires a material ownership or ambiguity issue')
    if decision == 'reject' and 'wrong_target' not in kinds:
        raise ValueError('decision: reject requires evidence that this is the wrong target')
    if 'wrong_target' in kinds and decision != 'reject':
        raise ValueError('decision: a confirmed wrong_target requires reject, not geometry revision')
    return raw
