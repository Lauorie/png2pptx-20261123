"""Native editable styles plus an actual PPT render, with invariant geometry audit."""

from typing import Any, Dict, List, Optional, Tuple

import copy
import fcntl
import math
import os
import shutil
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
import cairosvg
import fitz
from lxml import etree
from PIL import Image
from pptx.oxml.xmlchemy import OxmlElement
from pptx.dml.color import RGBColor
from ..common import save, read, sha, digest, compare
from ..fitting.scene import write_pptx
from .geometry import part_key, gradient_line, fill_frame
from .export_render import PDF_CROP_PROTOCOL, _PDF_LOCK, render_native, render_pdf_crop  # noqa: F401  older modules import them from here

NS = {
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
}


def pattern(style: Dict[str, Any]) -> Optional[List[Any]]:
    if not style.get('stroke') or style['dash'] == 'solid':
        return None
    w = style['width_px']
    return (
        style.get('dash_pattern_px')
        or {'dash': [4 * w, 3 * w], 'dot': [w, 3 * w], 'dash_dot': [4 * w, 3 * w, w, 3 * w]}[style['dash']]
    )


def path_pattern(style: Dict[str, Any], backend: str = 'svg') -> Optional[List[Any]]:
    """Convert visible on/off lengths to path lengths before round end caps."""
    visible = pattern(style)
    if not visible or style['dash'] != 'dot':
        return visible
    width = style['width_px']
    out = []
    for on, gap in zip(visible[::2], visible[1::2]):
        if backend == 'pptx' and abs(on - width) <= 0.25 * width:
            # Office/LibreOffice recognise a one-width custom dash as a native
            # circular dot. Near-zero custom dashes instead get a default length
            # and grow to about two widths. SVG needs the usual cap subtraction.
            out.extend([width, gap])
        else:
            out.extend([max(width * 0.00001, on - width), gap + width])
    return out


def apply_style(shape, part, scale, style):
    f = style['fill']
    if f is None:
        if hasattr(shape, 'fill'):
            shape.fill.background()
    elif isinstance(f, str):
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor.from_string(f[1:])
    else:
        shape.fill.gradient()
        gf = shape._element.spPr.find('a:gradFill', NS)
        for node in list(gf):
            gf.remove(node)
        gf.set('rotWithShape', '1')
        gslist = OxmlElement('a:gsLst')
        for position, color in [(0, f['start_color']), (100000, f['end_color'])]:
            stop = OxmlElement('a:gs')
            stop.set('pos', str(position))
            rgb = OxmlElement('a:srgbClr')
            rgb.set('val', color[1:])
            stop.append(rgb)
            gslist.append(stop)
        gf.append(gslist)
        linear = OxmlElement('a:lin')
        rotation = math.degrees(fill_frame(part)[3])
        linear.set('ang', str(round(((f['angle_deg'] - rotation) % 360) * 60000)))
        linear.set('scaled', '0')
        gf.append(linear)
        tile = OxmlElement('a:tileRect')
        gf.append(tile)
    if f is not None:
        # Native fill alpha leaves the face's own border opaque. Rear grids
        # are then composited by PowerPoint, instead of recoloring their cells.
        for fill_node in shape._element.spPr:
            if etree.QName(fill_node).localname not in ('solidFill', 'gradFill'):
                continue
            for rgb in fill_node.iter('{' + NS['a'] + '}srgbClr'):
                for alpha in list(rgb.findall('a:alpha', NS)):
                    rgb.remove(alpha)
                if style.get('fill_opacity', 1) < 1:
                    alpha = OxmlElement('a:alpha')
                    alpha.set('val', str(round(style['fill_opacity'] * 100000)))
                    rgb.append(alpha)
    if style['stroke'] is None or not style['width_px'] > 0:
        shape.line.fill.background()
        return
    shape.line.color.rgb = RGBColor.from_string(style['stroke'][1:])
    shape.line.width = max(1, round(style['width_px'] * scale))
    line = shape._element.spPr.find('a:ln', NS)
    for node in list(line):
        if etree.QName(node).localname in ('prstDash', 'custDash'):
            line.remove(node)
    dash = path_pattern(style, 'pptx')
    if dash:
        node = OxmlElement('a:custDash')
        for a, b in zip(dash[::2], dash[1::2]):
            seg = OxmlElement('a:ds')
            seg.set('d', str(max(1, round(a / style['width_px'] * 100000))))
            seg.set('sp', str(max(1, round(b / style['width_px'] * 100000))))
            node.append(seg)
    else:
        node = OxmlElement('a:prstDash')
        node.set('val', 'solid')
    line.append(node)
    line.set('cap', 'rnd' if style['dash'] == 'dot' else 'flat')


def ordered_scene(scene: Dict[str, Any], relations: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(scene)
    order = relations['object_order'] + [k for k in scene['objects'] if k not in relations['object_order']]
    out['objects'] = {k: out['objects'][k] for k in order}
    for k, ids in relations['part_orders'].items():
        obj = out['objects'][k]
        obj['part_keys'] = ids + [p for p in obj['part_keys'] if p not in ids]
    return out


def source_safe_native_scene(
    scene: Dict[str, Any], styles: Dict[str, Any], relations: Dict[str, Any]
) -> Tuple[Any, ...]:
    """Do not let Office's hardcoded can-top lightening alter recovered paint."""
    out = scene
    fallbacks = []
    rank = {key: i for i, key in enumerate(relations['flat_order'])}
    for key, part in scene['parts'].items():
        if (part.get('native_parameters_original') or {}).get('preset') != 'can' or not styles.get(key, {}).get('fill'):
            continue
        cap = next(
            (
                k
                for k, p in scene['parts'].items()
                if p['object_id'] == part['object_id'] and p['id'] == part.get('native_top_face_id')
            ),
            None,
        )
        top = styles.get(cap, {})
        if (
            cap is None
            or not top.get('fill')
            or top.get('fill_opacity', 1) < 1
            or rank.get(cap, -1) <= rank.get(key, -1)
        ):
            # Same fitted commands and source styles, different editable
            # representation only. The top ellipse remains native.
            if out is scene:
                out = copy.deepcopy(scene)
            out['parts'][key]['native_parameters_original'] = None
            fallbacks.append({'part': key, 'reason': 'native_can_top_lightening_not_hidden_by_opaque_top_face'})
    return out, fallbacks


def svg(scene: Dict[str, Any], styles: Dict[str, Any], relations: Dict[str, Any]) -> str:
    w, h = scene['source_size']
    defs = []
    paths = []
    for index, key in enumerate(relations['flat_order']):
        p = scene['parts'][key]
        s = styles[key]
        f = s['fill']
        fill_value = f or 'none'
        if isinstance(f, dict):
            a, b = gradient_line(p, f['angle_deg'])
            ident = f'gradient_{index}'
            defs.append(
                f'<linearGradient id="{ident}" gradientUnits="userSpaceOnUse" x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}"><stop offset="0" stop-color="{f["start_color"]}"/><stop offset="1" stop-color="{f["end_color"]}"/></linearGradient>'
            )
            fill_value = 'url(#' + ident + ')'
        d = ' '.join(c[0] + ' ' + ' '.join(format(v, '.12g') for v in c[1:]) for c in p['commands'])
        dash = path_pattern(s)
        extra = '' if not dash else ' stroke-dasharray="' + ','.join(map(str, dash)) + '"'
        cap = 'round' if s['dash'] == 'dot' else 'butt'
        paths.append(
            f'<path id="{escape(p["object_id"]+"/"+p["id"], {chr(34):"&quot;"})}" d="{d}" fill="{fill_value}" fill-opacity="{s.get("fill_opacity",1)}" stroke="{s["stroke"] or "none"}" stroke-width="{s["width_px"]}" stroke-linecap="{cap}"{extra}/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="-.5 -.5 {w} {h}"><defs>'
        + ''.join(defs)
        + '</defs><rect x="-.5" y="-.5" width="100%" height="100%" fill="white"/>'
        + ''.join(paths)
        + '</svg>'
    )


def geometry_signature(path: Path) -> Dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        root = etree.fromstring(archive.read('ppt/slides/slide1.xml'))
    rows = {}

    def walk(node, parent='slide'):
        for child in node:
            name = etree.QName(child).localname
            if name == 'grpSp':
                ident = child.find('p:nvGrpSpPr/p:cNvPr', NS).get('name')
                key = parent + '/' + ident
                rows[key] = {
                    'parent': parent,
                    'group_xfrm': etree.tostring(child.find('p:grpSpPr/a:xfrm', NS)).decode(),
                }
                walk(child, key)
            elif name == 'sp':
                ident = child.find('p:nvSpPr/p:cNvPr', NS).get('name')
                sp = child.find('p:spPr', NS)
                geometry = sp.find('a:prstGeom', NS)
                if geometry is None:
                    geometry = sp.find('a:custGeom', NS)
                rows[parent + '/' + ident] = {
                    'parent': parent,
                    'xfrm': etree.tostring(sp.find('a:xfrm', NS)).decode(),
                    'geometry': etree.tostring(geometry).decode(),
                }

    walk(root.find('p:cSld/p:spTree', NS))
    return rows


def export(scene, styles, relations, folder, source, options, render_slots, *, native=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = {
        'scene': digest(scene),
        'styles': digest(styles),
        'relations': digest(relations),
        'source': sha(source),
        'native': native,
        'native_representation_protocol': 'source_safe_can.1',
        'native_paint_order_protocol': 'contiguous_owner_runs.1',
        'pdf_crop_protocol': PDF_CROP_PROTOCOL,
    }
    if (folder / 'export.json').exists():
        previous = read(folder / 'export.json')
        if previous.get('identity') != identity:
            raise ValueError('Rendering input changed; use a new revision')
        for name, expected in previous['files'].items():
            if sha(folder / name) != expected:
                raise ValueError('Saved style rendering changed: ' + name)
        return previous
    keys = set(relations['flat_order'])
    if not keys <= set(styles):
        raise ValueError('Missing style for exportable geometry')
    content = svg(scene, styles, relations)
    (folder / 'styled.svg').write_text(content)
    cairosvg.svg2png(bytestring=content.encode(), write_to=str(folder / 'styled.png'))
    native_scene, native_fallbacks = source_safe_native_scene(scene, styles, relations)
    paint_order = relations['flat_order'] if relations.get('cross_part_effective_edges') else None
    write_pptx(native_scene, folder / 'geometry_reference.pptx', paint_order=paint_order)
    counts = write_pptx(
        ordered_scene(native_scene, relations),
        folder / 'styled.pptx',
        style_writer=lambda shape, p, scale: apply_style(shape, p, scale, styles[part_key(p)]),
        paint_order=paint_order,
    )
    before = geometry_signature(folder / 'geometry_reference.pptx')
    after = geometry_signature(folder / 'styled.pptx')
    if before != after:
        raise ValueError('Style export changed geometry or group membership')
    if native:
        with render_slots:
            render_native(
                folder / 'styled.pptx',
                folder / 'native_render',
                scene['source_size'],
                options['render_timeout_seconds'],
            )
        compare(
            [source, folder / 'native.png'],
            ['Source', 'Actual PPT render (shapes only)'],
            folder / 'comparison.png',
            width_cap=1600,
        )
    result = {
        'identity': identity,
        'geometry_unchanged': True,
        'counts': counts,
        'gradient_parts': sorted(k for k in keys if isinstance(styles[k]['fill'], dict)),
        'native_representation_fallbacks': native_fallbacks,
        'native_paint_order': 'contiguous_owner_runs' if paint_order is not None else 'whole_components',
        'native_rendered': native,
        'powerpoint_ui_editing_verified': False,
        'pptx_sha256': sha(folder / 'styled.pptx'),
        'visual_accuracy_verified': False,
    }
    result['files'] = {
        name: sha(folder / name)
        for name in ['styled.svg', 'styled.png', 'styled.pptx']
        + (['native.pdf', 'native.png', 'comparison.png'] if native else [])
    }
    save(folder / 'export.json', result)
    return result
