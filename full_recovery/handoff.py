"""Reconcile already recovered objects at composition; no model requests.

Only coincident intrinsic strokes and fully represented operator glyphs are
deduplicated. Containers, labels and neighbouring occurrences stay intact.
"""

from typing import Any, Dict, Optional
from pathlib import Path

import math
import numpy as np
from .stroke_geometry import distances, strokes  # noqa: F401  older modules import them from here
from PIL import Image
from shapely.geometry import Polygon, Point
from shapely.ops import unary_union
from .stroke_geometry import arrow_strokes, resample  # noqa: F401  older modules import them from here
from .scene_parts import json_part_id, surviving_scene  # noqa: F401  older modules import them from here
from .duplicate_arrows import duplicate_arrow_routes, duplicate_arrows, has_matching_heads  # noqa: F401  older modules import them from here
from .duplicate_braces import split_brace_duplicates  # noqa: F401  older modules import them from here
from .duplicate_text import (
    bracket_kind,
    duplicate_bracket_text,
    duplicate_ellipsis_text,
    duplicate_operator_text,
    ellipsis_shape_ownership,
    enclosed_glyph_shapes,
)  # noqa: F401  older modules import them from here
from .source_occlusion import source_occlusion  # noqa: F401  older modules import them from here


def reconcile(
    scene: Dict[str, Any],
    style_data: Dict[str, Any],
    arrow_scene: Dict[str, Any],
    text_scene: Dict[str, Any],
    source: Optional[Path] = None,
    *,
    quality: Optional[Dict[str, Any]] = None,
    texture: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    styles = {k: v['style'] for k, v in style_data['parts'].items()}
    quality = quality or {}
    texture = texture or {}
    dropped = set(quality.get('drop_shape_keys', [])) | set(texture.get('drop_shape_keys', []))
    image_parts = {
        k: scene['parts'][k]
        for asset in texture.get('assets', ())
        for k in asset.get('replace_parts', ())
        if k in scene['parts']
    }
    scene = surviving_scene(scene, {**quality, 'drop_shape_keys': list(dropped)})
    # Source/native ownership and source protections are final.
    # Only uncovered legacy cases enter the fallback.
    selected_drop = set(quality.get('drop_arrow_names', [])) | set(texture.get('drop_arrow_names', []))
    same_branch, same_branch_audit = duplicate_arrow_routes(
        [r for r in arrow_scene['arrows'] if r['id'] not in selected_drop], source
    )
    reviewed = set(quality.get('reviewed_arrow_names', []))
    unreviewed = [
        r
        for r in arrow_scene['arrows']
        if r['id'] not in reviewed and r['id'] not in selected_drop and r['id'] not in set(same_branch)
    ]
    # Ordinary routes have one owner: quality_choice. Running the old line
    # selector afterwards silently changes the branch shown to the reviewer.
    # Keep compatibility for old callers and opaque block-contour ownership.
    source_owned = quality.get('ordinary_line_owner') in ('source_objects', 'local_competitor_groups')
    fallback = (
        [r for r in unreviewed if r.get('kind') == 'block_arrow']
        if source_owned or quality.get('line_ownership_complete')
        else unreviewed
    )
    arrows, arrow_audit = duplicate_arrows(scene, styles, fallback, source, represented_image_parts=image_parts)
    arrows.extend(same_branch)
    arrow_audit.extend(same_branch_audit)
    braces, brace_audit = split_brace_duplicates(
        scene, styles, [] if source_owned or quality.get('line_ownership_complete') else unreviewed, source, arrows
    )
    arrows.extend(braces)
    arrow_audit.extend(brace_audit)
    arrows = sorted(set(arrows) | set(quality.get('drop_arrow_names', [])) | set(texture.get('drop_arrow_names', [])))
    texts, text_audit = duplicate_operator_text(scene, styles, text_scene['texts'])
    from .text_product import exact_audit_duplicates

    repeated, repeat_audit = exact_audit_duplicates(text_scene['texts'])
    texts = sorted(set(texts) | set(repeated))
    text_audit.extend(repeat_audit)
    ellipsis_shapes = []
    ellipsis_names = []
    if source is not None:
        ellipsis_shapes, ellipse_audit = ellipsis_shape_ownership(
            scene, styles, text_scene['texts'], source, [r for r in arrow_scene['arrows'] if r['id'] not in set(arrows)]
        )
        ellipsis_names = [scene['parts'][k]['object_id'] + '/' + json_part_id(k) for k in ellipsis_shapes]
        dropped.update(ellipsis_shapes)
        scene = surviving_scene(scene, {'drop_shape_keys': ellipsis_shapes})
    else:
        ellipses, ellipse_audit = duplicate_ellipsis_text(scene, styles, text_scene['texts'])
        texts.extend(ellipses)
    text_audit.extend(ellipse_audit)
    glyph_shapes, glyph_audit = enclosed_glyph_shapes(scene, styles, text_scene['texts'])
    dropped.update(glyph_shapes)
    ellipsis_names.extend(scene['parts'][k]['object_id'] + '/' + json_part_id(k) for k in glyph_shapes)
    scene = surviving_scene(scene, {'drop_shape_keys': glyph_shapes})
    text_audit.extend(glyph_audit)
    brackets, bracket_audit = duplicate_bracket_text(scene, styles, text_scene['texts'], source)
    texts.extend(brackets)
    text_audit.extend(bracket_audit)
    parts, part_audit = source_occlusion(
        scene, styles, arrow_scene['arrows'], source, set(arrows), part_placements=True, texts=text_scene['texts']
    )
    from .node_terminal_ownership import observe as round_terminal_ownership

    caps, cap_audit = (
        round_terminal_ownership(scene, styles, arrow_scene['arrows'], source, set(arrows))
        if source is not None
        else ({}, [])
    )
    # Compatibility view for older readers; production consumes part placements.
    placements = {}
    for arrow, spec in parts.items():
        owners = {name.rsplit('/', 1)[0] for name in spec['before']}
        visible = {name.rsplit('/', 1)[0] for name in spec['after']}
        if owners - visible:
            placements[arrow] = sorted(owners - visible)
    return {
        'protocol': 'native_composition_ownership.11',
        'drop_arrow_names': arrows,
        'drop_shape_names': sorted(
            set(quality.get('drop_shape_names', [])) | set(texture.get('drop_shape_names', [])) | set(ellipsis_names)
        ),
        'drop_shape_keys': sorted(dropped),
        'quality_choice': quality,
        'texture_fallback': texture,
        'shape_segment_suppression': quality.get('shape_segment_suppression', {}),
        'shape_subpath_suppression': quality.get('shape_subpath_suppression', {}),
        'fallback_assets': [],  # Assets have one commit before arrow/text merge.
        'drop_text_ids': texts,
        'arrow_audit': arrow_audit,
        'text_audit': text_audit,
        'arrows_before_shape_owners': placements,
        'source_occlusion_audit': part_audit,
        'arrows_between_shape_parts': parts,
        'source_part_occlusion_audit': part_audit,
        'arrow_round_terminal_suppression': caps,
        'source_node_terminal_audit': cap_audit,
        'model_calls': quality.get('model_calls', 0) + texture.get('model_calls', 0),
        'shape_image_dedup_unchanged': False,
        'image_ownership_protocol': texture.get('protocol'),
    }
