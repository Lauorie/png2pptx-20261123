"""Which native fill patterns exist, and which parts of a scene may carry a texture."""

from typing import Any, Dict, List

import re
from shapely.geometry import Polygon
from .handoff import strokes


PATTERNS = ('smCheck', 'smGrid', 'diagCross', 'ltDnDiag', 'ltUpDiag', 'pct25', 'pct50')


def texture_candidates(scene: Dict[str, Any], edit_enabled: bool = False) -> List[Any]:
    out = []
    for oid, obj in scene['objects'].items():
        evidence = ' '.join(
            [
                obj.get('candidate', {}).get('label', ''),
                *[h.get('observation', {}).get('reason', '') for h in obj.get('history', [])],
                *[str(scene['parts'][k].get('id', '')) for k in obj.get('part_keys', []) if k in scene['parts']],
            ]
        )
        expression = r'hatch|textur|pattern|\bgrid\b|网格|纹理|填充图案'
        if edit_enabled:
            expression += r'|cloud|backdrop|image.stack|image.plane|mosaic|云朵|背景图案'
        if re.search(expression, evidence, re.I):
            out.append(oid)
    return out


def polygon(part):
    cs = part.get('commands', [])
    if not cs or cs[-1][0] != 'Z':
        return None
    paths = strokes(cs, samples=48)
    if len(paths) != 1:
        return None
    value = Polygon(paths[0])
    return value if value.is_valid and value.area > 4 else None
