"""Write one decided picture into the slide package, replacing the parts it stands for."""

from pathlib import Path

from typing import Any, Dict, List, Sequence
import numpy as np
from .handoff import json_part_id
from .texture_layer import above_covering, behind_contained, opaque_boxes
import functools


def commit_child(node, *, parent):
    while node.getparent() is not parent:
        node = node.getparent()
    return node


def commit_asset(
    *,
    A: Any,
    P: Any,
    ancestors: Any,
    asset: Any,
    inserted: Any,
    leaves: Any,
    matches_name: Any,
    name: Any,
    removed: Any,
    scale: Any,
    seen: Any,
    sha: Any,
    slide: Any,
    tree: Any,
) -> None:
    """One pass of commit: put one image asset into the slide tree in place of the shapes it replaces."""
    owner = asset.get('owner')
    identity = owner or asset['id']
    if identity in seen:
        raise ValueError('Two assets claim one owner: ' + identity)
    seen.add(identity)
    if sha(asset['path']) != asset['sha256']:
        raise ValueError('Asset bytes changed')
    refs = set(asset.get('replace_names', [])) or (
        {owner + '/' + json_part_id(k) for k in asset.get('replace_parts', [])} if owner else set()
    )
    scoped = 'replace_parts' in asset or 'replace_names' in asset
    targets = [
        n
        for n in leaves(tree)
        if any(matches_name(name(n), ref) for ref in (refs if scoped else [owner] if owner else []))
    ]
    if (refs or owner and not scoped) and not targets:
        raise ValueError('Missing native replacement parts: ' + identity)
    if any(not any(matches_name(name(n), ref) for n in targets) for ref in refs):
        raise ValueError('Incomplete native replacement parts: ' + identity)
    parent = (
        next((n for n in ancestors(targets[0]) if all(n in ancestors(t) for t in targets)), tree) if targets else tree
    )
    if asset['role'] == 'background':
        parent = tree

    child = functools.partial(commit_child, parent=parent)

    indices = [parent.index(child(n)) for n in targets]
    # Replacing several pieces creates one visual unit at their frontmost
    # layer. The first piece may sit behind a retained card/cell fill and
    # would hide the whole replacement, even with no protected frame.
    index = max(indices) + 1 if indices else len(parent)
    b = np.asarray(asset['placement_source_half_open'], float) * scale
    if asset['role'] == 'background':
        # A backdrop sits behind everything, except an opaque shape that would hide it.
        index = above_covering(tuple(b), [opaque_boxes(node) for node in tree], 2)
    # Invert each ancestor's axis-aligned coordinate frame. The bitmap is
    # already in slide coordinates; moving it into a group must not rescale
    # or offset it a second time. Native leaf transforms remain untouched.
    chain = []
    node = parent
    while node is not tree:
        chain.append(node)
        node = node.getparent()
    for group in reversed(chain):
        x = group.find('{' + P + '}grpSpPr/{' + A + '}xfrm')
        if x is None:
            continue
        if any(x.get(k, '0') not in ('0', 'false') for k in ('rot', 'flipH', 'flipV')):
            raise ValueError('Raster replacement requires an axis-aligned parent group')
        off = x.find('{' + A + '}off')
        ext = x.find('{' + A + '}ext')
        co = x.find('{' + A + '}chOff')
        ce = x.find('{' + A + '}chExt')
        for i, (axis, extent) in enumerate((('x', 'cx'), ('y', 'cy'))):
            factor = int(ce.get(extent)) / max(1, int(ext.get(extent)))
            b[[i, i + 2]] = (b[[i, i + 2]] - int(off.get(axis))) * factor + int(co.get(axis))
    if asset['role'] == 'texture' and not targets and parent is tree:
        bounds = {s._element: (s.left, s.top, s.left + s.width, s.top + s.height) for s in slide.shapes}
        index = behind_contained(tuple(b), [bounds.get(node) for node in parent], index)
    pic = slide.shapes.add_picture(asset['path'], round(b[0]), round(b[1]), round(b[2] - b[0]), round(b[3] - b[1]))
    pic.name = 'IMG ' + asset['id']
    tree.remove(pic._element)
    parent.insert(index, pic._element)
    inserted.append(pic._element)
    enclosure = asset.get('native_enclosure')
    if enclosure:
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.dml.color import RGBColor
        from pptx.util import Pt

        cx, cy = enclosure['center']
        w, h = enclosure['size']
        frame = slide.shapes.add_shape(
            MSO_SHAPE.OVAL,
            round((cx + 0.5 - w / 2) * scale),
            round((cy + 0.5 - h / 2) * scale),
            max(1, round(w * scale)),
            max(1, round(h * scale)),
        )
        frame.name = 'NATIVE_ENCLOSURE ' + asset['id']
        frame.rotation = enclosure['rotation_deg']
        frame.fill.background()
        frame.line.color.rgb = RGBColor.from_string(enclosure['stroke'][1:])
        frame.line.width = Pt(enclosure['width_px'] * scale / 12700)
        inserted.append(frame._element)
    for node in targets:
        removed.add(node)
        node.getparent().remove(node)


def commit(base: Path, output: Path, assets: List[Any], size: Sequence[Any]) -> Dict[str, Any]:
    """Replace exact leaves, including nested parts; preserve parent transforms."""
    from lxml import etree
    from pptx import Presentation
    from shape_integration.common import sha
    from .compose import matches_name, P, A

    deck = Presentation(str(base))
    slide = deck.slides[0]
    tree = slide.shapes._spTree
    if len(deck.slides) != 1 or abs(deck.slide_width / deck.slide_height - size[0] / size[1]) > 1e-4:
        raise ValueError('Asset commit requires a single slide in source coordinates')

    def leaves(root):
        return [n for n in root.iter() if etree.QName(n).localname in ('sp', 'pic', 'cxnSp', 'graphicFrame')]

    originals = {n: etree.tostring(n) for n in leaves(tree)}
    claims = {}
    for asset in assets:
        for ref in asset.get('replace_names', []):
            if ref in claims:
                raise ValueError('Conflicting image replacement ownership: ' + ref)
            claims[ref] = asset['id']
    groups = {n: etree.tostring(n.find('{' + P + '}grpSpPr')) for n in tree.iter('{' + P + '}grpSp')}
    removed = set()
    inserted = []
    seen = set()
    scale = deck.slide_width / size[0]

    def name(node):
        n = node.find('.//{' + P + '}cNvPr')
        return n.get('name', '') if n is not None else ''

    def ancestors(node):
        out = []
        parent = node.getparent()
        while parent is not None:
            out.append(parent)
            if parent is tree:
                break
            parent = parent.getparent()
        return out

    for asset in assets:
        commit_asset(
            A=A,
            P=P,
            ancestors=ancestors,
            asset=asset,
            inserted=inserted,
            leaves=leaves,
            matches_name=matches_name,
            name=name,
            removed=removed,
            scale=scale,
            seen=seen,
            sha=sha,
            slide=slide,
            tree=tree,
        )
    expected = [xml for node, xml in originals.items() if node not in removed]
    if expected != [etree.tostring(n) for n in leaves(tree) if n not in inserted]:
        raise ValueError('Image commit modified unrelated vector or text XML')
    if any(etree.tostring(n.find('{' + P + '}grpSpPr')) != value for n, value in groups.items()):
        raise ValueError('Image commit changed parent transforms')
    deck.save(output)
    loaded = Presentation(str(output))
    image_names = {'IMG ' + a['id'] for a in assets}
    image_names.update('NATIVE_ENCLOSURE ' + a['id'] for a in assets if a.get('native_enclosure'))
    if expected != [etree.tostring(n) for n in leaves(loaded.slides[0].shapes._spTree) if name(n) not in image_names]:
        raise ValueError('Saving asset commit changed unrelated objects')
    return {
        'images': len(assets),
        'removed_owner_groups': len(removed),
        'unrelated_objects_unchanged': True,
        'images_before_arrow_and_text_merge': True,
        'owners': [a.get('owner') for a in assets],
    }
