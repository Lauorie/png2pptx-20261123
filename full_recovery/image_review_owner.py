"""Decide how one owner is shown: kept native, as a native pattern, or as a picture."""

from typing import Any
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from shapely.geometry import box
from .foreground_candidates import overlapping as foreground_candidates
from .handoff import json_part_id, strokes, arrow_strokes
from .texture_patterns import PATTERNS, polygon
from png2pptx.images.ownership import IMAGE_OWNERSHIP
from .image_scope import (
    compact_unit,
    connected_owner,
    native_frames,
)  # noqa: F401  older modules import them from here
import functools
from .image_owner_choice import chosen_image_scope, validate_owner_choice, whole_pixel_box  # noqa: F401  older modules import them from here
from .image_asset_make import ASSET_SCOPE_PROTOCOL, make_image_asset  # noqa: F401  older modules import them from here
from .part_extent import part_extent


def ask_owner_choice(
    *,
    foreign: Any,
    keys: Any,
    local: Any,
    preserve_icon_pixels: Any,
    prompt: Any,
    registered: Any,
    runtime: Any,
    validate: Any,
) -> Any:
    """Keep a registered original that has no native alternative; otherwise ask the reviewer and validate the reply."""
    if preserve_icon_pixels and registered and not keys and not foreign:
        # There is no native alternative to vote on. The registered
        # original supplies the target pixels; source ownership later
        # decides external lines, and only explicit labels are cleaned.
        d = validate(
            {
                'action': 'image',
                'method': 'edit',
                'role': 'icon',
                'reason': 'Registered source image has no native competitor or foreign foreground',
                'replace_parts': [],
                'replace_arrows': [],
                'foreground_parts': [],
                'edit_target': registered[0].get('keep') or registered[0].get('target') or '原始图形',
                'remove_overlays': [],
            }
        )
        d['model_call_skipped'] = 'no_representation_choice'
    else:
        d = runtime.call(
            local / 'calls',
            'review',
            '只根据给定图像做一次选择，返回JSON。',
            prompt,
            [('Source and current native', local / 'comparison.png')],
            validate,
            8192,
        )
    if not keys and d['action'] == 'keep_native':
        d.update(action='unresolved', unresolved=True)
    return d


def review_owner(
    oid,
    registered,
    *,
    arrows,
    cached_assets,
    clean,
    clear_image_copies,
    covered,
    defer_cleanup,
    editor,
    folder,
    incomplete,
    matched_parts,
    native,
    native_ellipsis,
    preserve_icon_pixels,
    protected_keys,
    registry_parts,
    runtime,
    save,
    scene,
    sha,
    styles,
    texts,
    transparent_exterior,
    unfitted,
):
    """Decide for one owner whether it stays native, becomes a native pattern, or becomes a picture."""
    ident = oid or registered[0]['id']
    local = folder / ident
    local.mkdir(exist_ok=True)
    keys = (
        [k for k, p in scene['parts'].items() if p['object_id'] == oid and k not in covered]
        if oid
        else registry_parts.get(ident, [])
    )
    keys = [*keys, *matched_parts.get(oid, [])]
    owner_frames = native_frames(scene, keys)
    if registered and keys:
        # Registry scope owns the icon, not its enclosing card/background.
        regions = [box(*a['source_box_half_open']).buffer(3) for a in registered]
        scoped = [k for k in keys if any(g.covers(part_extent(scene['parts'][k]['bbox_2d'])) for g in regions)]
        partial = bool(scoped and len(scoped) < len(keys))
        if partial:
            keys = scoped
    else:
        partial = False
    surfaces = [k for k in keys if polygon(scene['parts'][k]) is not None]
    frames = list(dict.fromkeys([*owner_frames, *native_frames(scene, keys)]))
    obj = scene['objects'].get(oid, {}).get('candidate', {})
    label = '; '.join(a.get('target', 'image') for a in registered) if registered else obj.get('label') or oid
    boxes = [scene['parts'][k]['bbox_2d'] for k in keys]
    if obj.get('bbox_2d') and not partial:
        boxes.append(obj['bbox_2d'])
    boxes.extend(a['source_box_half_open'] for a in registered)
    if not boxes:
        return {'owner': oid, 'action': 'keep_native', 'reason': 'No source bounds'}
    target_box = [
        max(0, min(x[0] for x in boxes)),
        max(0, min(x[1] for x in boxes)),
        min(clean.width, max(x[2] for x in boxes)),
        min(clean.height, max(x[3] for x in boxes)),
    ]
    b = [
        max(0, int(min(x[0] for x in boxes)) - 4),
        max(0, int(min(x[1] for x in boxes)) - 4),
        min(clean.width, int(np.ceil(max(x[2] for x in boxes))) + 5),
        min(clean.height, int(np.ceil(max(x[3] for x in boxes))) + 5),
    ]
    overlay = clean.copy()
    outline = ImageDraw.Draw(overlay)
    for key in surfaces:
        for points in strokes(scene['parts'][key].get('commands', [])):
            outline.line([tuple(p) for p in points], fill='#FF00BB', width=2)
    sheet = Image.new('RGB', (1200, 430), '#edf0f3')
    draw = ImageDraw.Draw(sheet)
    for i, (title, im) in enumerate(
        [('SOURCE', clean), ('CURRENT NATIVE PPT', native), ('SOURCE + FITTED OUTLINE', overlay)]
    ):
        draw.text((400 * i + 8, 8), title, fill='black')
        tile = ImageOps.contain(im.crop(b), (384, 380), Image.Resampling.NEAREST)
        sheet.paste(tile, (400 * i + (400 - tile.width) // 2, 32 + (380 - tile.height) // 2))
    sheet.save(local / 'comparison.png')
    network = connected_owner(scene, oid, keys, arrows)
    allowed = (b[2] - b[0]) * (b[3] - b[1]) <= 0.65 * clean.width * clean.height
    hint = [
        {
            k: a.get(k)
            for k in (
                'id',
                'target',
                'keep',
                'remove',
                'background',
                'extraction_method',
                'boundary_status',
                'quality_flags',
            )
        }
        for a in registered
    ]
    labels = [
        {'text': t.get('text'), 'bbox': t['bbox_2d']}
        for t in texts
        if t.get('bbox_2d') and box(*b).intersection(box(*t['bbox_2d'])).area > 0
    ]
    contained = []
    foreign = foreground_candidates(scene['parts'], styles, keys, target_box)
    for arrow in arrows:
        paths = arrow_strokes(arrow)
        if not paths:
            continue
        points = np.concatenate(paths)
        if np.all(points >= np.asarray(b[:2])) and np.all(points <= np.asarray(b[2:])):
            contained.append(
                {
                    'id': arrow['id'],
                    'bbox': [*points.min(0), *points.max(0)],
                    'heads': arrow.get('heads'),
                    'color': arrow.get('style', {}).get('color'),
                }
            )
    aliases = {f'P{i}': key for i, key in enumerate(keys)}
    short = {key: alias for alias, key in aliases.items()}
    foreign_aliases = {f'O{i}': part['key'] for i, part in enumerate(foreign)}
    missing = [
        {'id': p.get('id'), 'kind': p.get('kind'), 'error': p.get('error')}
        for p in unfitted.values()
        if p.get('object_id') == oid
    ]
    owner = scene['objects'].get(oid, {})
    ownership = owner.get('declared_ownership') or {}
    selected_observation = next(
        (
            row.get('observation', {})
            for row in owner.get('history', [])
            if row.get('directory') == owner.get('selected_revision')
        ),
        {},
    )
    prompt = {
        'task': '对比 SOURCE 与当前原生PPT，仅对指定目标选择一种表示。截图登记是候选，不会自动再次插入。',
        'target': label,
        'source_box': b,
        'target_box': target_box,
        'existing_image_proposals': hint,
        'whole_owner_image_available': allowed and not network,
        'local_image_available': allowed,
        'editor_available': editor is not None,
        'separate_native_labels': labels,
        'contained_arrow_candidates': contained,
        'compact_visual_unit': bool(oid and compact_unit(scene, oid)),
        'connected_native_unit': network,
        'source_part_ownership': ownership,
        **({'unfitted_parts': missing} if missing else {}),
        **(
            {
                'incomplete_native_target': {
                    'observation_status': owner.get('observation_status'),
                    'recorded_reason': selected_observation.get('reason', owner.get('reason', '')),
                    'rule': '拟合记录仅说明待核对的缺口，不构成截图理由。按统一source表示边界决定局部image，已移交的文字和箭头不属于shape缺口。',
                }
            }
            if oid in incomplete
            else {}
        ),
        'overlapping_native_parts': [{**part, 'key': alias} for alias, part in zip(foreign_aliases, foreign)],
        'rules': [
            IMAGE_OWNERSHIP,
            'parts是当前已拟合内容，source_part_ownership是同次原图观察的归属。compact_visual_unit只提名一次审查；粉色轮廓和旧截图登记都不能改变归属。connected_native_unit不能整组截图；复杂立体的固有棱边和顶点不因此成为连接网络。reason说明原图中确实需要位图的视觉内容，而非仅描述拟合失败。',
            'separate_native_labels会由文字分支加入。不得仅因原生预览缺少这些文字而转图片，也不得把这些文字再画进图片。',
            '截图登记中的keep/remove/background是旧提案，不是处理结果；与本次separate_native_labels或protected归属冲突时，以本次归属为准。source_crop仍是原始矩形；crop只去相连白底，需要清理覆盖物时选edit。',
            'keep_native原样保留当前parts，不会再补画。按当前可见结果选择表示，不能以理论上可原生重建为由丢弃尚未实现的图像内容。规则细密的双色纹理选 native_pattern，保留边界，只列出被替代的同面纹理线。',
            '有机曲线轮廓（如云形）若已明显变为折线或丢失凹凸，可将整个非文字轮廓作为同一复杂单元编辑；不要只编辑内部图标却无条件保留失真的外轮廓。普通矩形边框、有限网格仍保留可编辑几何。',
            'replace_parts列出被图片完整替代的P编号。保留正确的外框和文字；内部图案的圆圈、符号应作为同一视觉单元处理，不能混用错位的原生圆圈和截图弧线。protected外框保留。edit_box仅在明确只修复局部时填写，坐标用原图像素。',
            'source_box扩边只用于观察。overlapping_native_parts仅是相交候选，不代表前景。foreground_parts只列原图中确实挡在目标前面的O编号；后方底板/卡片不要列入。crop中混入的背景、文字或外部连线需要edit清理。',
            '局部编辑会提供完整目标作参照，仅提交edit_box内像素；其余登记像素保留。编辑提示词只能修复该区域，不要把整个目标重画进局部。',
            'role=background 保留后方背景并清理前景；role=icon 保留获准的复杂非文字几何；role=texture 保留纹理/透视。三种角色均不能接收明显箭头。编辑描述与已登记的原生文字、边框、节点和箭头归属一致。',
            'replace_arrows仅用于真实图片内不可分的图像内容，不得接收独立连接或明显箭头；按source_part_ownership移交的箭头继续使用原生产物，replace_arrows为空。需要移除外部覆盖物时选edit；crop不能完成此类清理。',
            '仅method=edit填写edit_target和remove_overlays。edit_target只描述非文字目标的外观；remove_overlays只列外部覆盖物。文字移除、角色、坐标和背景去除由程序统一加入，不要重复写指令，也不要要求透明背景。清理截图时保留原画法；只有局部错误时用最小edit_box。已有原生对象且证据不足时选 keep_native。',
        ],
        'parts': [
            {
                'key': short[k],
                'kind': scene['parts'][k]['kind'],
                'closed_surface': k in surfaces,
                'source_role': ownership.get('retained_roles', {}).get(json_part_id(k), 'uncertain'),
                'bbox': scene['parts'][k]['bbox_2d'],
                'protected': k in protected_keys or k in frames,
            }
            for k in keys
        ],
        'patterns': list(PATTERNS),
        'output': {
            'action': 'keep_native|native_pattern|image',
            'reason': '可见依据',
            'role': 'background|texture|icon',
            'method': 'crop|edit',
            'edit_target': '仅edit填写：非文字目标的外观',
            'remove_overlays': ['仅edit填写：待移除的外部覆盖物；不要重复列原生文字'],
            'replace_arrows': ['仅不可分的真实图像内容；独立或明显箭头使用空数组'] if contained else [],
            'foreground_parts': ['原图中挡在目标前面的O编号；没有则[]'],
            'edit_box': 'optional [x0,y0,x1,y1] inside target_box; only the failed interior',
            'surface_part': 'native_pattern: exact closed key',
            'replace_parts': ['exact keys replaced by image or native_pattern'],
            'pattern': 'native_pattern: listed preset',
            'foreground': '#RRGGBB',
            'background': '#RRGGBB',
        },
    }

    image_scope = functools.partial(chosen_image_scope, keys=keys, scene=scene, target_box=target_box)

    pixel_box = functools.partial(whole_pixel_box, clean=clean)

    validate = functools.partial(
        validate_owner_choice,
        aliases=aliases,
        allowed=allowed,
        b=b,
        clean=clean,
        contained=contained,
        editor=editor,
        foreign=foreign,
        foreign_aliases=foreign_aliases,
        frames=frames,
        image_scope=image_scope,
        keys=keys,
        labels=labels,
        network=network,
        oid=oid,
        owner_frames=owner_frames,
        ownership=ownership,
        pixel_box=pixel_box,
        protected_keys=protected_keys,
        registered=registered,
        scene=scene,
        surfaces=surfaces,
        target_box=target_box,
        transparent_exterior=transparent_exterior,
    )

    d = ask_owner_choice(
        foreign=foreign,
        keys=keys,
        local=local,
        preserve_icon_pixels=preserve_icon_pixels,
        prompt=prompt,
        registered=registered,
        runtime=runtime,
        validate=validate,
    )
    d.update(owner=oid, registry_ids=[a['id'] for a in registered])
    save(local / 'decision.json', d)
    if d['action'] == 'image':
        return make_image_asset(
            arrows=arrows,
            cached_assets=cached_assets,
            clean=clean,
            clear_image_copies=clear_image_copies,
            d=d,
            defer_cleanup=defer_cleanup,
            editor=editor,
            frames=frames,
            ident=ident,
            image_scope=image_scope,
            keys=keys,
            labels=labels,
            local=local,
            native_ellipsis=native_ellipsis,
            oid=oid,
            pixel_box=pixel_box,
            preserve_icon_pixels=preserve_icon_pixels,
            registered=registered,
            save=save,
            scene=scene,
            sha=sha,
            styles=styles,
            target_box=target_box,
            transparent_exterior=transparent_exterior,
        )
    return d
