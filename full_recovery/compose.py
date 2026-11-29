"""Merge native slide objects and their OPC dependencies without rebuilding them.

Office Math alternate content and its preview image are copied together.
Imported child coordinates and absolute paint sizes use the target EMU frame.
This also avoids renderer-dependent stroke widths in scaled imported groups.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import posixpath
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree
from .compose_package import (
    A,
    CT,
    MC,
    P,
    PR,
    R,
    RELS,
    SLIDE,
    filter_objects,
    matches_name,
    normalize_group_frames,
    read_package,
    rel_path,
    resolve,
    sha,
    size,
    subset,
    xml_bytes,
)  # noqa: F401  older modules import them from here
from .compose_suppress import (
    evidence_path,
    segment_subset,
    selection_subset,
    subpath_subset,
    suppress_round_caps,
    suppress_segments,
    suppress_subpaths,
)  # noqa: F401  older modules import them from here

COMPOSITION_PROTOCOL = 'local_competitor_branch_choice.147'


def merge(
    base,
    layers,
    output,
    *,
    exclude_names=None,
    exclude_base_names=(),
    suppress_base_segments=None,
    suppress_base_subpaths=None,
    before_objects=None,
    between_objects=None,
    suppress_round_terminals=None,
):
    """Append [(label, pptx)] above base, retaining every native object."""
    output = Path(output)
    paths = [Path(base), *[Path(p) for _, p in layers]]
    if output.resolve() in {p.resolve() for p in paths}:
        raise ValueError('Do not overwrite stage outputs')
    identities = {str(p): sha(p) for p in paths}
    packages = [read_package(p) for p in paths]
    target = packages[0]
    canvas = size(target)
    root = etree.fromstring(target[SLIDE])
    tree = root.find('{' + P + '}cSld/{' + P + '}spTree')
    filter_objects(tree, set(exclude_base_names))
    segment_audit = suppress_segments(tree, suppress_base_segments or {})
    subpath_audit = suppress_subpaths(tree, suppress_base_subpaths or {})
    relationships = etree.fromstring(target.get(RELS, ('<Relationships xmlns="' + PR + '"/>').encode()))
    types = etree.fromstring(target['[Content_Types].xml'])
    overrides = {n.get('PartName') for n in types if etree.QName(n).localname == 'Override'}
    defaults = {n.get('Extension') for n in types if etree.QName(n).localname == 'Default'}
    next_id = max([int(n.get('id')) for n in root.iter('{' + P + '}cNvPr')] + [1]) + 1
    # Permit an arrow between native children of one compound. Keep each
    # child's complete transform ancestry; never reconstruct its geometry.
    # Groups with aggregate effects cannot be split without changing paint.
    split_audit = []
    unsplittable = set()
    references = {
        name
        for layer in (between_objects or {}).values()
        for spec in layer.values()
        for side in ('before', 'after')
        for name in spec.get(side, [])
    }

    def names(node):
        return [p.get('name', '') for p in node.iter('{' + P + '}cNvPr')]

    def split_group(node):
        nonlocal next_id
        if node.tag != '{' + P + '}grpSp':
            return [node]
        props = node.find('{' + P + '}grpSpPr')
        if props is not None and any(n.tag != '{' + A + '}xfrm' for n in props):
            raise ValueError('aggregate_group_effect')
        result = []
        children = [n for n in node if etree.QName(n).localname not in ('nvGrpSpPr', 'grpSpPr', 'extLst')]
        for child in children:
            for leaf in split_group(child):
                wrapper = deepcopy(node)
                for n in list(wrapper):
                    if etree.QName(n).localname not in ('nvGrpSpPr', 'grpSpPr', 'extLst'):
                        wrapper.remove(n)
                ident = wrapper.find('{' + P + '}nvGrpSpPr/{' + P + '}cNvPr')
                ident.set('id', str(next_id))
                next_id += 1
                wrapper.append(deepcopy(leaf))
                result.append(wrapper)
        return result

    for node in list(tree):
        if node.tag != '{' + P + '}grpSp':
            continue
        if not any(matches_name(name, ref) for name in names(node)[1:] for ref in references):
            continue
        try:
            pieces = split_group(node)
        except ValueError as exc:
            unsplittable.update(ref for ref in references if any(matches_name(name, ref) for name in names(node)[1:]))
            split_audit.append({'group': names(node)[0], 'applied': False, 'reason': str(exc)})
            continue
        index = tree.index(node)
        tree.remove(node)
        for piece in reversed(pieces):
            tree.insert(index, piece)
        split_audit.append({'group': names(node)[0], 'applied': True, 'native_children': len(pieces)})
    base_objects = [n for n in tree if n.find('.//{' + P + '}cNvPr') is not None]
    next_rel = 1
    used_rels = {n.get('Id') for n in relationships}
    audit = []
    namespaces = dict(root.nsmap)
    ignorable = set(root.get('{' + MC + '}Ignorable', '').split())
    for (label, path), source in zip(layers, packages[1:]):
        source_size = size(source)
        if abs(canvas[0] / canvas[1] - source_size[0] / source_size[1]) > 1e-4:
            raise ValueError('Stage canvas aspect ratios differ: ' + label)
        source_root = etree.fromstring(source[SLIDE])
        for prefix, uri in source_root.nsmap.items():
            if prefix in namespaces and namespaces[prefix] != uri:
                raise ValueError('Conflicting XML namespace prefix: ' + str(prefix))
            namespaces[prefix] = uri
        ignorable.update(source_root.get('{' + MC + '}Ignorable', '').split())
        src_tree = source_root.find('{' + P + '}cSld/{' + P + '}spTree')
        excluded = set((exclude_names or {}).get(label, ()))
        src_tree = deepcopy(src_tree)
        filter_objects(src_tree, excluded)
        cap_audit = suppress_round_caps(src_tree, (suppress_round_terminals or {}).get(label, {}))
        children = [deepcopy(n) for n in src_tree if etree.QName(n).localname not in ('nvGrpSpPr', 'grpSpPr', 'extLst')]
        src_rels = etree.fromstring(source.get(RELS, ('<Relationships xmlns="' + PR + '"/>').encode()))
        relation_table = {r.get('Id'): r for r in src_rels}
        type_root = etree.fromstring(source['[Content_Types].xml'])
        source_types = {
            n.get('PartName', '').lstrip('/'): n.get('ContentType')
            for n in type_root
            if etree.QName(n).localname == 'Override'
        }
        source_defaults = {
            n.get('Extension'): n.get('ContentType') for n in type_root if etree.QName(n).localname == 'Default'
        }
        part_map = {}
        relation_map = {}
        id_map = {}

        def clone_part(part: str) -> str:
            if part in part_map:
                return part_map[part]
            if part not in source:
                raise ValueError('Missing related part: ' + part)
            dest = posixpath.join('ppt/imported', label, part)
            if dest in target:
                raise ValueError('Package destination collision: ' + dest)
            part_map[part] = dest
            target[dest] = source[part]
            if part in source_types and '/' + dest not in overrides:
                etree.SubElement(types, '{' + CT + '}Override', PartName='/' + dest, ContentType=source_types[part])
                overrides.add('/' + dest)
            else:
                extension = part.rsplit('.', 1)[-1]
                if extension in source_defaults and extension not in defaults:
                    etree.SubElement(
                        types, '{' + CT + '}Default', Extension=extension, ContentType=source_defaults[extension]
                    )
                    defaults.add(extension)
            nested = rel_path(part)
            if nested in source:
                rels = etree.fromstring(source[nested])
                for rel in rels:
                    if rel.get('TargetMode') != 'External':
                        child = clone_part(resolve(part, rel.get('Target')))
                        rel.set('Target', posixpath.relpath(child, posixpath.dirname(dest)))
                target[rel_path(dest)] = xml_bytes(rels)
            return dest

        for child in children:
            for node in child.iter():
                if node.tag == '{' + P + '}cNvPr':
                    old = node.get('id')
                    if old not in id_map:
                        id_map[old] = str(next_id)
                        next_id += 1
                    node.set('id', id_map[old])
        for child in children:
            for node in child.iter():
                if node.tag in ('{' + A + '}stCxn', '{' + A + '}endCxn') and node.get('id') in id_map:
                    node.set('id', id_map[node.get('id')])
                if node.get('spid') in id_map:
                    node.set('spid', id_map[node.get('spid')])
                for key, old in list(node.attrib.items()):
                    if not key.startswith('{' + R + '}'):
                        continue
                    if old not in relation_map:
                        if old not in relation_table:
                            raise ValueError('Missing slide relationship ' + old)
                        while 'rId' + str(next_rel) in used_rels:
                            next_rel += 1
                        new = 'rId' + str(next_rel)
                        used_rels.add(new)
                        next_rel += 1
                        rel = deepcopy(relation_table[old])
                        rel.set('Id', new)
                        if rel.get('TargetMode') != 'External':
                            dest = clone_part(resolve(SLIDE, rel.get('Target')))
                            rel.set('Target', posixpath.relpath(dest, posixpath.dirname(SLIDE)))
                        relationships.append(rel)
                        relation_map[old] = new
                    node.set(key, relation_map[old])
        group = etree.Element('{' + P + '}grpSp')
        nv = etree.SubElement(group, '{' + P + '}nvGrpSpPr')
        etree.SubElement(nv, '{' + P + '}cNvPr', id=str(next_id), name=label)
        next_id += 1
        etree.SubElement(nv, '{' + P + '}cNvGrpSpPr')
        etree.SubElement(nv, '{' + P + '}nvPr')
        transform = etree.SubElement(etree.SubElement(group, '{' + P + '}grpSpPr'), '{' + A + '}xfrm')
        for tag, attrs in [
            ('off', {'x': '0', 'y': '0'}),
            ('ext', {'cx': str(canvas[0]), 'cy': str(canvas[1])}),
            ('chOff', {'x': '0', 'y': '0'}),
            ('chExt', {'cx': str(source_size[0]), 'cy': str(source_size[1])}),
        ]:
            etree.SubElement(transform, '{' + A + '}' + tag, **attrs)
        for child in children:
            group.append(child)
        tree.append(group)
        placed = []
        unplaced = []
        for child in children:
            ident = child.find('.//{' + P + '}cNvPr')
            name = ident.get('name') if ident is not None else ''
            spec = (between_objects or {}).get(label, {}).get(name)
            owners = set(
                spec.get('before', []) if spec is not None else (before_objects or {}).get(label, {}).get(name, ())
            )
            after = set(spec.get('after', []) if spec is not None else [])
            targets = [n for n in base_objects if any(matches_name(v, o) for v in names(n) for o in owners)]
            behind = [n for n in base_objects if any(matches_name(v, o) for v in names(n) for o in after)]
            missing = [
                ref for ref in owners | after if not any(matches_name(v, ref) for n in base_objects for v in names(n))
            ]
            if spec is not None and (missing or (owners | after) & unsplittable):
                unplaced.append(
                    {
                        'name': name,
                        'reason': 'unavailable_native_part_placement',
                        'missing': missing,
                        'unsplittable': sorted((owners | after) & unsplittable),
                    }
                )
                continue
            if not targets:
                continue
            upper = min(tree.index(n) for n in targets)
            lower = max((tree.index(n) + 1 for n in behind), default=0)
            if lower > upper:
                unplaced.append(
                    {
                        'name': name,
                        'before': sorted(owners),
                        'after': sorted(after),
                        'reason': 'no_slot_preserving_source_visible_parts',
                    }
                )
                continue
            earlier = deepcopy(group)
            for n in list(earlier):
                if etree.QName(n).localname not in ('nvGrpSpPr', 'grpSpPr'):
                    earlier.remove(n)
            nv = earlier.find('{' + P + '}nvGrpSpPr/{' + P + '}cNvPr')
            nv.set('id', str(next_id))
            next_id += 1
            nv.set('name', label + ' ' + ident.get('name'))
            group.remove(child)
            earlier.append(child)
            tree.insert(upper, earlier)
            placed.append({'name': ident.get('name'), 'before_owners': sorted(owners), 'after_parts': sorted(after)})
        audit.append(
            {
                'layer': label,
                'source': str(path),
                'source_sha256': identities[str(Path(path))],
                'native_objects': len(children),
                'related_parts': len(part_map),
                'object_ids_remapped': len(id_map),
                'source_canvas': source_size,
                'target_canvas': canvas,
                'ownership_excluded_names': sorted(excluded),
                'source_node_round_terminal_ownership': cap_audit,
                'source_occlusion_placements': placed,
                'source_occlusion_unresolved': unplaced,
                'native_math': sum(1 for n in group.iter() if etree.QName(n).localname == 'oMath'),
            }
        )
    # Requires="a14" is a prefix-valued attribute, so retain source namespace
    # declarations even if that prefix appears only inside alternate content.
    merged = etree.Element(root.tag, nsmap=namespaces)
    merged.attrib.update(root.attrib)
    if ignorable:
        merged.set('{' + MC + '}Ignorable', ' '.join(sorted(ignorable)))
    for child in root:
        merged.append(child)
    coordinate_audit = normalize_group_frames(merged.find('{' + P + '}cSld/{' + P + '}spTree'))
    target[SLIDE] = xml_bytes(merged)
    target[RELS] = xml_bytes(relationships)
    target['[Content_Types].xml'] = xml_bytes(types)
    for element in merged.iter('{' + MC + '}Choice'):
        for prefix in element.get('Requires', '').split():
            if prefix not in element.nsmap:
                raise ValueError('Lost alternate-content namespace ' + prefix)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + '.partial')
    with ZipFile(temporary, 'w', ZIP_DEFLATED) as archive:
        for name, body in target.items():
            archive.writestr(name, body)
    with ZipFile(temporary) as archive:
        if archive.testzip():
            raise ValueError('Corrupt composed package')
    if any(sha(p) != identities[str(p)] for p in paths):
        raise ValueError('A stage source changed during composition')
    temporary.replace(output)
    return {
        'base_sha256': identities[str(Path(base))],
        'output_sha256': sha(output),
        'layers': audit,
        'group_coordinate_normalization': coordinate_audit,
        'native_group_splits': split_audit,
        'native_border_segment_ownership': segment_audit,
        'native_subpath_ownership': subpath_audit,
        'stage_sources_unchanged': True,
        'native_objects_copied_without_geometry_reconstruction': True,
    }
