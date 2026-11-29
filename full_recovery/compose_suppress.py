"""Hide selected strokes of a native object without rebuilding it, for evidence views and merging."""

from typing import Any, List
from pathlib import Path

from copy import deepcopy
from zipfile import ZipFile, ZIP_DEFLATED
from lxml import etree
from .compose_package import (
    A,
    P,
    SLIDE,
    matches_name,
    read_package,
    subset,
    xml_bytes,
)  # noqa: F401  older modules import them from here


def suppress_round_caps(tree, selections):
    audit = []
    for node in tree.iter():
        if etree.QName(node).localname not in ('sp', 'cxnSp'):
            continue
        ident = node.find('.//{' + P + '}cNvPr')
        name = ident.get('name', '') if ident is not None else ''
        sides = next((v for k, v in selections.items() if matches_name(name, k)), ())
        if not sides:
            continue
        props = node.find('{' + P + '}spPr')
        line = props.find('{' + A + '}ln') if props is not None else None
        if line is None:
            continue
        for side in sides:
            cap = line.find('{' + A + '}' + ('headEnd' if side == 0 else 'tailEnd'))
            if cap is None or cap.get('type') != 'oval':
                continue
            cap.set('type', 'none')
            audit.append(
                {'name': name, 'side': side, 'node_owns_round_cap': True, 'shaft_and_other_paint_preserved': True}
            )
    return audit


def suppress_segments(tree, selections):
    """Suppress selected border strokes while retaining the face's closed fill.

    Keep its native coordinate frame, transform, IDs and paint. The fill path stays
    closed; only the selected redundant border strokes are assigned to arrows.
    """
    audit = []
    for node in tree.iter('{' + P + '}sp'):
        ident = node.find('.//{' + P + '}cNvPr')
        name = ident.get('name', '') if ident is not None else ''
        indices = next((set(v) for ref, v in selections.items() if matches_name(name, ref)), None)
        if not indices:
            continue
        props = node.find('{' + P + '}spPr')
        paths = props.find('{' + A + '}custGeom/{' + A + '}pathLst')
        if paths is None or len(paths) != 1:
            raise ValueError('Segment ownership requires one linear custom contour: ' + name)
        path = paths[0]
        commands = list(path)
        if (
            not commands
            or commands[0].tag != '{' + A + '}moveTo'
            or any(etree.QName(c).localname not in ('moveTo', 'lnTo', 'close') for c in commands)
        ):
            raise ValueError('Segment ownership requires a linear contour: ' + name)
        points = [c.find('{' + A + '}pt') for c in commands if c.tag in ('{' + A + '}moveTo', '{' + A + '}lnTo')]
        if len(points) > 1 and points[-1].attrib == points[0].attrib:
            points = points[:-1]
        if not indices <= set(range(len(points))):
            raise ValueError('Invalid native border segment index')
        # No other shape paint or geometry is rebuilt. Reuse every existing
        # point exactly, including the same virtual closing side.
        path.set('stroke', 'false')
        stroke = etree.SubElement(
            paths,
            '{' + A + '}path',
            **{k: v for k, v in path.attrib.items() if k not in ('fill', 'stroke')},
            fill='none',
            stroke='true',
        )
        previous = None
        for i, start in enumerate(points):
            if i in indices:
                continue
            if previous != i - 1:
                move = etree.SubElement(stroke, '{' + A + '}moveTo')
                move.append(deepcopy(start))
            end = etree.SubElement(stroke, '{' + A + '}lnTo')
            end.append(deepcopy(points[(i + 1) % len(points)]))
            previous = i
        audit.append({'name': name, 'suppressed_segments': sorted(indices), 'closed_fill_path_preserved': True})
    return audit


def suppress_subpaths(tree, selections):
    """Remove only approved disconnected strokes from an unfilled custom path."""
    audit = []
    for node in tree.iter('{' + P + '}sp'):
        ident = node.find('.//{' + P + '}cNvPr')
        name = ident.get('name', '') if ident is not None else ''
        indices = next((set(v) for ref, v in selections.items() if matches_name(name, ref)), None)
        if not indices:
            continue
        props = node.find('{' + P + '}spPr')
        paths = props.find('{' + A + '}custGeom/{' + A + '}pathLst')
        if paths is None or len(paths) != 1 or paths[0].get('fill') != 'none':
            raise ValueError('Subpath ownership requires one unfilled custom path: ' + name)
        path = paths[0]
        contours = []
        for command in path:
            kind = etree.QName(command).localname
            if kind == 'moveTo':
                contours.append([])
            if not contours or kind not in ('moveTo', 'lnTo', 'cubicBezTo', 'quadBezTo', 'arcTo'):
                raise ValueError('Subpath ownership requires disconnected open strokes: ' + name)
            contours[-1].append(command)
        if not indices <= set(range(len(contours))):
            raise ValueError('Invalid native subpath index')
        # Independent approved removals can together cover every subpath.
        # The scene consumer already omits this exhausted part; remove the
        # exact native leaf too, without touching its owner's other parts.
        if indices == set(range(len(contours))):
            node.getparent().remove(node)
            audit.append(
                {
                    'name': name,
                    'suppressed_subpaths': sorted(indices),
                    'retained_subpaths': 0,
                    'whole_native_leaf_removed': True,
                }
            )
            continue
        for i in indices:
            for command in contours[i]:
                path.remove(command)
        audit.append(
            {
                'name': name,
                'suppressed_subpaths': sorted(indices),
                'retained_subpaths': len(contours) - len(indices),
                'transform_and_paint_preserved': True,
            }
        )
    return audit


def evidence_path(props):
    preset = props.find('{' + A + '}prstGeom')
    if preset is not None and preset.get('prst') == 'rect':
        # Evidence only: isolate a native rectangle's actual edge using its
        # unchanged transform and line paint. The delivered preset stays native.
        geometry = etree.Element('{' + A + '}custGeom')
        for tag in ('avLst', 'gdLst', 'ahLst', 'cxnLst'):
            etree.SubElement(geometry, '{' + A + '}' + tag)
        etree.SubElement(geometry, '{' + A + '}rect', l='0', t='0', r='r', b='b')
        paths = etree.SubElement(geometry, '{' + A + '}pathLst')
        poly = etree.SubElement(paths, '{' + A + '}path', w='100000', h='100000')
        for i, (x, y) in enumerate([(0, 0), (100000, 0), (100000, 100000), (0, 100000)]):
            command = etree.SubElement(poly, '{' + A + '}moveTo' if i == 0 else '{' + A + '}lnTo')
            etree.SubElement(command, '{' + A + '}pt', x=str(x), y=str(y))
        etree.SubElement(poly, '{' + A + '}close')
        props.replace(preset, geometry)
    path = props.find('{' + A + '}custGeom/{' + A + '}pathLst/{' + A + '}path')
    if path is None:
        raise ValueError('Partial evidence requires custom geometry or a rectangle')
    return path


def selection_subset(source: Path, output: Path, rows: List[Any]) -> None:
    """Isolate the entire decision in place, retaining native order and paint.

    Partial strokes are pruned inside their original objects. Attached heads
    remain complete objects in their original positions in the slide tree.
    """
    refs = {ref for row in rows for ref in row['refs']}
    whole = {ref for row in rows if 'segment' not in row and 'subpath' not in row for ref in row['refs']}
    whole.update(ref for row in rows for ref in row.get('attachment_refs', []))
    subset(source, output, refs)
    package = read_package(output)
    root = etree.fromstring(package[SLIDE])
    tree = root.find('{' + P + '}cSld/{' + P + '}spTree')
    for node in tree.iter('{' + P + '}sp'):
        name = node.find('.//{' + P + '}cNvPr').get('name', '')
        if any(matches_name(name, ref) for ref in whole):
            continue
        partial = [r for r in rows if matches_name(name, r['refs'][0]) and ('segment' in r or 'subpath' in r)]
        if not partial:
            continue
        props = node.find('{' + P + '}spPr')
        path = evidence_path(props)
        mode = 'segment' if 'segment' in partial[0] else 'subpath'
        if any(mode not in r for r in partial):
            raise ValueError('Mixed native selection modes: ' + name)
        chosen = {i for r in partial for i in (r.get('subpaths', [r[mode]]) if mode == 'subpath' else [r[mode]])}
        if mode == 'subpath':
            count = len(path.findall('{' + A + '}moveTo'))
            if not chosen <= set(range(count)):
                raise ValueError('Invalid evidence subpath index')
            suppress_subpaths(tree, {name: set(range(count)) - chosen})
        else:
            points = [c.find('{' + A + '}pt') for c in path if c.tag in ('{' + A + '}moveTo', '{' + A + '}lnTo')]
            if points[-1].attrib == points[0].attrib:
                points = points[:-1]
            if not chosen <= set(range(len(points))):
                raise ValueError('Invalid evidence segment index')
            suppress_segments(tree, {name: set(range(len(points))) - chosen})
            # Only an explicitly selected face BORDER omits its contextual fill.
            # Arrowheads always enter through whole/attachment refs above.
            for child in list(props):
                if etree.QName(child).localname in ('solidFill', 'gradFill', 'pattFill', 'blipFill', 'noFill'):
                    props.remove(child)
            etree.SubElement(props, '{' + A + '}noFill')
    package[SLIDE] = xml_bytes(root)
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for name, data in package.items():
            archive.writestr(name, data)


def subpath_subset(source: Path, output: Path, references: List[Any], index: int) -> None:
    selection_subset(source, output, [{'refs': references, 'subpath': index}])


def segment_subset(source: Path, output: Path, references: List[Any], segment_index: int) -> None:
    selection_subset(source, output, [{'refs': references, 'segment': segment_index}])
