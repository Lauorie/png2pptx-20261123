"""Read and address the parts of a slide package, and filter its native objects."""

from typing import Any, Dict, Tuple, Union

import hashlib
from pathlib import Path
import posixpath
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree


P = 'http://schemas.openxmlformats.org/presentationml/2006/main'


A = 'http://schemas.openxmlformats.org/drawingml/2006/main'


R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'


PR = 'http://schemas.openxmlformats.org/package/2006/relationships'


CT = 'http://schemas.openxmlformats.org/package/2006/content-types'


MC = 'http://schemas.openxmlformats.org/markup-compatibility/2006'


SLIDE = 'ppt/slides/slide1.xml'


RELS = 'ppt/slides/_rels/slide1.xml.rels'


def sha(path: Union[str, Path]) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_package(path: Path) -> Dict[str, Any]:
    with ZipFile(path) as archive:
        return {n: archive.read(n) for n in archive.namelist()}


def xml_bytes(node):
    return etree.tostring(node, xml_declaration=True, encoding='UTF-8', standalone=True)


def size(package: Dict[str, Any]) -> Tuple[Any, ...]:
    root = etree.fromstring(package['ppt/presentation.xml'])
    slides = root.find('{' + P + '}sldIdLst')
    if slides is None or len(slides) != 1:
        raise ValueError('Each stage must provide exactly one slide')
    value = root.find('{' + P + '}sldSz')
    return int(value.get('cx')), int(value.get('cy'))


def normalize_group_frames(tree):
    """Convert child EMUs and absolute paint to target units; retain native paths."""
    audit = []
    for group in list(tree.iter('{' + P + '}grpSp')):
        transform = group.find('{' + P + '}grpSpPr/{' + A + '}xfrm')
        if transform is None:
            continue
        values = {name: transform.find('{' + A + '}' + name) for name in ('off', 'ext', 'chOff', 'chExt')}
        if any(value is None for value in values.values()):
            continue
        off, extent, origin, span = (values[k] for k in ('off', 'ext', 'chOff', 'chExt'))
        x, y, cx, cy = (int(off.get('x')), int(off.get('y')), int(extent.get('cx')), int(extent.get('cy')))
        ox, oy, wx, wy = (int(origin.get('x')), int(origin.get('y')), int(span.get('cx')), int(span.get('cy')))
        if wx <= 0 or wy <= 0 or (x, y, cx, cy) == (ox, oy, wx, wy):
            continue
        sx, sy = cx / wx, cy / wy
        if abs(sx - sy) > 1e-4 * max(sx, sy):
            audit.append({'applied': False, 'reason': 'nonuniform_group_scale'})
            continue
        tx, ty = x - ox * sx, y - oy * sy
        changed = 0
        for child in group:
            if etree.QName(child).localname in ('nvGrpSpPr', 'grpSpPr', 'extLst'):
                continue
            for frame in child.iter('{' + A + '}xfrm'):
                for name, attrs in [
                    ('off', ('x', 'y')),
                    ('chOff', ('x', 'y')),
                    ('ext', ('cx', 'cy')),
                    ('chExt', ('cx', 'cy')),
                ]:
                    node = frame.find('{' + A + '}' + name)
                    if node is None:
                        continue
                    position = name in ('off', 'chOff')
                    for attr, factor, shift in zip(attrs, (sx, sy), (tx, ty)):
                        node.set(attr, str(round(int(node.get(attr)) * factor + (shift if position else 0))))
                changed += 1
            for node in child.iter():
                local = etree.QName(node).localname
                namespace = etree.QName(node).namespace
                fields = (
                    ('w',)
                    if local == 'ln'
                    else ('sz', 'spc')
                    if local in ('rPr', 'defRPr', 'endParaRPr')
                    else ('lIns', 'rIns', 'tIns', 'bIns')
                    if local == 'bodyPr'
                    else ('marL', 'marR', 'indent', 'defTabSz')
                    if local == 'pPr'
                    else ('val',)
                    if local in ('spcPts', 'buSzPts')
                    else ('blurRad', 'dist', 'rad', 'z', 'extrusionH', 'contourW')
                    if local in ('outerShdw', 'innerShdw', 'softEdge', 'glow', 'sp3d')
                    else ()
                )
                if namespace == A:
                    for attr in fields:
                        if node.get(attr) is not None:
                            node.set(attr, str(round(int(node.get(attr)) * sx)))
        origin.set('x', str(x))
        origin.set('y', str(y))
        span.set('cx', str(cx))
        span.set('cy', str(cy))
        ident = group.find('{' + P + '}nvGrpSpPr/{' + P + '}cNvPr')
        audit.append(
            {
                'applied': True,
                'group': ident.get('name', '') if ident is not None else '',
                'scale_xy': [sx, sy],
                'translation_xy': [tx, ty],
                'child_transforms': changed,
            }
        )
    return audit


def rel_path(part: str) -> str:
    parent, name = posixpath.split(part)
    return posixpath.join(parent, '_rels', name + '.rels')


def resolve(part: str, target: str) -> str:
    path = (
        posixpath.normpath(posixpath.join(posixpath.dirname(part), target))
        if not target.startswith('/')
        else target[1:]
    )
    if path.startswith('../') or path == '..':
        raise ValueError('Relationship escapes its package')
    return path


def matches_name(name: str, reference: str) -> bool:
    return name == reference or name.startswith(reference + '/') or name.startswith(reference + ' [')


def filter_objects(tree, references, *, keep=False):
    """Filter native leaves in place, retaining complete parent transforms."""
    metadata = {'nvGrpSpPr', 'grpSpPr', 'extLst'}

    def visit(node, inherited=False):
        tag = etree.QName(node).localname
        if tag in metadata:
            return True
        nv = (
            node.find('./{' + P + '}nvGrpSpPr/{' + P + '}cNvPr') if tag == 'grpSp' else node.find('.//{' + P + '}cNvPr')
        )
        name = nv.get('name', '') if nv is not None else ''
        selected = inherited or any(matches_name(name, ref) for ref in references)
        if tag == 'grpSp':
            for child in list(node):
                if not visit(child, selected):
                    node.remove(child)
            return any(etree.QName(c).localname not in metadata for c in node)
        return selected if keep else not selected

    for node in list(tree):
        if not visit(node):
            tree.remove(node)


def subset(source, output, references):
    """Isolate existing native objects for evidence, without rebuilding paint."""
    package = read_package(source)
    root = etree.fromstring(package[SLIDE])
    tree = root.find('{' + P + '}cSld/{' + P + '}spTree')
    filter_objects(tree, set(references), keep=True)
    package[SLIDE] = xml_bytes(root)
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for name, data in package.items():
            archive.writestr(name, data)
