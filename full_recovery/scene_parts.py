"""Which native parts of a scene survive, and the id each one carries in the slide."""

from typing import Any, Dict


def surviving_scene(scene: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
    """Read the same surviving disconnected strokes as the native merge."""
    dropped = set(plan.get('drop_shape_keys', ()))
    suppression = plan.get('shape_subpath_suppression', {})
    parts = {}
    for key, part in scene['parts'].items():
        if key in dropped:
            continue
        ref = part['object_id'] + '/' + part.get('id', json_part_id(key))
        indices = set(suppression.get(ref, ()))
        if indices:
            commands = part.get('commands', [])
            if any(c[0] == 'Z' for c in commands):
                raise ValueError('Subpath ownership requires open strokes')
            groups = []
            for c in commands:
                if c[0] == 'M':
                    groups.append([])
                if not groups:
                    raise ValueError('Invalid disconnected contour')
                groups[-1].append(c)
            if not indices <= set(range(len(groups))):
                raise ValueError('Invalid scene subpath index')
            commands = [c for i, g in enumerate(groups) if i not in indices for c in g]
            if not commands:
                continue
            part = {**part, 'commands': commands}
        parts[key] = part
    return {**scene, 'parts': parts}


def json_part_id(key: str) -> str:
    # Canonical scene keys contain provenance, owner and local part ID.
    import json

    try:
        return str(json.loads(key)[-1])
    except (ValueError, TypeError, IndexError):
        return str(key)
