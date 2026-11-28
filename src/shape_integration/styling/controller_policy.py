"""Which styles a run may change, and how parts are grouped into units of bounded size."""

from typing import Any, Dict, List, Optional, Tuple
import copy
from pathlib import Path
from ..common import read, sha, digest
from .code_family import family_files
from .native_stroke import PROTOCOL as NATIVE_PROTOCOL


LINE_PROTOCOL = NATIVE_PROTOCOL


# Rule reasons that a reliable contour measurement answers without the model.
LINE_REASONS = {'no_separate_stroke_evidence', 'partial_boundary_support', 'width_ambiguous', 'dash_needs_visual_check'}


def unchanged_styles(
    scene: Dict[str, Any], table: Dict[str, Any], root: Optional[Path], assets: Tuple[Any, ...] = ()
) -> Tuple[Any, ...]:
    """Recheck existing paint instead of regenerating it for unchanged geometry."""
    if not root:
        return {}, None
    seed = Path(root) / scene['case_id']
    old = read(seed / 'fitting/scene.json')
    document = read(seed / 'styling/styles.json')
    if old['source_sha256'] != scene['source_sha256']:
        raise ValueError('Style seed source differs')
    identity = {'geometry': sha(seed / 'fitting/scene.json'), 'styles': sha(seed / 'styling/styles.json')}
    # Geometry equality does not validate an old semantic/numeric policy.
    if document.get('input', {}).get('style_policy') != style_policy() or document.get('input', {}).get(
        'assets_sha256'
    ) != digest(list(assets)):
        return {}, {**identity, 'reused_parts': 0, 'reason': 'style_policy_changed'}
    previous = {(p['object_id'], p['id']): (k, p) for k, p in old['parts'].items()}
    matched = {}
    for key, part in table.items():
        entry = previous.get((part['object_id'], part['id']))
        if not entry:
            continue
        name, p = entry
        if name not in document['parts']:
            continue
        if document['parts'][name].get('state') != 'critic_accept':
            continue
        if any(part.get(f) != p.get(f) for f in ('kind', 'commands', 'native_parameters_original')):
            continue
        matched[key] = copy.deepcopy(document['parts'][name]['style'])
    # A changed neighbour or asset can change both visibility and source sampling.
    # Seed only an unchanged scene; exact request caching still works separately.
    old_geometry = sorted((p['object_id'], p['id'], p['kind'], p.get('commands')) for p in old['parts'].values())
    geometry = sorted((p['object_id'], p['id'], p['kind'], p.get('commands')) for p in table.values())
    if old_geometry != geometry:
        matched = {}
    return matched, {**identity, 'reused_parts': len(matched)}


POLICY_STEMS = ('controller', 'model', 'native_stroke', 'occlusion', 'views', 'export')


def policy_files(folder: Path) -> List[Path]:
    """The modules whose text decides a style, each with the modules split off it."""
    return sorted({path for stem in POLICY_STEMS for path in family_files(folder, stem)})


def style_policy() -> Dict[str, str]:
    """The fingerprint of the styling code; earlier styles are reused only while it is unchanged."""
    return {path.name: sha(path) for path in policy_files(Path(__file__).parent)}


def bounded_units(units: List[Any], limit: int) -> List[Any]:
    """Bound reply size, retaining the whole component as visual context."""
    result = []
    for unit in units:
        if len(unit['keys']) <= limit:
            result.append(unit)
            continue
        for index, start in enumerate(range(0, len(unit['keys']), limit)):
            result.append(
                {
                    **unit,
                    'id': unit['id'] + f'_batch_{index:02d}',
                    'root': unit['root'] / f'batch_{index:02d}',
                    'keys': unit['keys'][start : start + limit],
                    'context_keys': unit['keys'],
                }
            )
    return result
