"""Take one figure through localization, fitting, styling and export."""

from typing import Any, Dict, List, Tuple
from pathlib import Path
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from run_shapes_io import ROOT, read, save, sha


def case_row(
    *,
    SLIDE_WIDTH_PT: Any,
    began: Any,
    case: Any,
    etree: Any,
    geometry_summary: Any,
    ident: Any,
    item: Dict[str, Any],
    run: Any,
    scene_hash: Any,
    settings: Any,
    style_summary: Any,
    zipfile: Any,
) -> Dict[str, Any]:
    """The summary row of one finished case."""
    styles = read(case / 'styling/styles.json')
    widths = [
        v['style']['width_px'] * SLIDE_WIDTH_PT / item['source_size'][0]
        for v in styles['parts'].values()
        if v['style'].get('stroke')
    ]
    maximum_width = settings.get('maximum_stroke_width_pt')
    if maximum_width is not None and any(w > maximum_width + 1e-8 for w in widths):
        raise AssertionError('Stroke limit exceeded')
    pptx = case / 'styling/styled.pptx'
    with zipfile.ZipFile(pptx) as z:
        xml = etree.fromstring(z.read('ppt/slides/slide1.xml'))
        native_widths = [
            int(n.get('w')) / 12700
            for n in xml.findall('.//{http://schemas.openxmlformats.org/drawingml/2006/main}ln')
            if n.get('w') and n.find('{http://schemas.openxmlformats.org/drawingml/2006/main}noFill') is None
        ]
        if maximum_width is not None and any(w > maximum_width + 0.0001 for w in native_widths):
            raise AssertionError('Native PPT exceeds width limit')
    deliver = run / 'delivery' / ident
    deliver.mkdir(exist_ok=True)
    for src, name in (
        (pptx, 'shapes.pptx'),
        (case / 'styling/native.png', 'preview.png'),
        (case / 'styling/comparison.png', 'comparison.png'),
    ):
        shutil.copy2(src, deliver / name)
    quality = (
        'completed'
        if style_summary['state'] == 'completed' and geometry_summary['state'] == 'completed'
        else 'completed_with_unresolved'
    )
    row = {
        'id': ident,
        'state': quality,
        'geometry': geometry_summary['state'],
        'styling': style_summary['state'],
        'pptx': str(deliver / 'shapes.pptx'),
        'pptx_sha256': sha(deliver / 'shapes.pptx'),
        'parts': len(styles['parts']),
        'max_width_pt': max(widths, default=0),
        'distinct_widths': len(set(round(w, 4) for w in widths)),
        'capped_parts': sum(
            any(h.get('stage') == 'maximum_stroke_width' for h in v.get('history', []))
            for v in styles['parts'].values()
        ),
        'geometry_sha256': scene_hash,
        'wall_seconds': time.monotonic() - began,
    }
    return row


def process_case(
    item,
    fit_pool,
    style_pool,
    sam_pool,
    *,
    FixedSamEvidence,
    FreshRuntime,
    Image,
    SLIDE_WIDTH_PT,
    STYLE_CATEGORIES,
    batch,
    checkpoint_root,
    config,
    discover,
    etree,
    frame_crop,
    group_duplicates,
    image_bridge,
    line_evidence,
    models,
    normalize_predictions,
    pixel_slots,
    public_proposal,
    render_slots,
    run,
    run_case,
    run_shape,
    runtime,
    settings,
    source_manifest,
    style_case,
    style_options,
    zipfile,
):
    """Run every stage of the shape branch for one figure."""
    ident = item['id']
    case = run / 'geometry/cases' / ident
    receipt = case / 'complete.json'
    if receipt.exists():
        row = read(receipt)
        if sha(Path(row['pptx'])) != row['pptx_sha256']:
            raise ValueError('Completed output changed')
        return row
    local = run / 'localization/cases' / ident
    local.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    save(case / 'stage.json', {'stage': 'discovery_and_images', 'at': time.time()})
    if not (local / 'summary.json').exists():
        with ThreadPoolExecutor(max_workers=2) as first_pool:
            seed = first_pool.submit(discover, Path(item['original']), Path(item['input']), local / 'shapes', runtime)
            assets_job = first_pool.submit(image_bridge.detect, Path(item['original']), local / 'images', config)
            _, plan, _ = seed.result()
            # SAM depends on the layout, not image-asset review; overlap
            # the same evidence calls while retaining the ownership barrier.
            cache = run / 'sam_geometry' / ident
            index_path = cache / 'index.json'
            if index_path.exists():
                index = read(index_path)
            else:
                with Image.open(item['original']) as opened:
                    source = opened.convert('RGB')
                views = [('full', [0, 0, source.width - 1, source.height - 1])]
                views += [
                    (
                        r['id'],
                        [
                            v * item['source_size'][i % 2] / item['input_size'][i % 2]
                            for i, v in enumerate(r['bbox_2d'])
                        ],
                    )
                    for r in plan['regions']
                ]

                def infer(view: Tuple[Any, ...]) -> List[Any]:
                    name, box = view
                    png, frame = frame_crop(source, box, cache / name)
                    pred = models.sam(png, cache / name / 'masks')
                    return normalize_predictions(pred, frame, name, source.size)

                predictions = []
                for rows in sam_pool.map(infer, views):
                    predictions.extend(rows)
                groups = group_duplicates(predictions)
                index = {
                    'source_sha256': item['source_sha256'],
                    'candidate_threshold': settings['sam_threshold'],
                    'groups': [{'id': g['id'], 'representative': public_proposal(g['representative'])} for g in groups],
                }
                save(index_path, index)
            inventory = assets_job.result()
        from png2pptx.frames import scale_box

        assets = [
            {**a, 'bbox_2d': scale_box(a['bbox'], inventory['input_size'], item['source_size'])}
            for a in inventory['assets']
        ]
        provider = FixedSamEvidence(index['groups'], assets, mode='critic', precheck=False, **settings['evidence'])
        current = FreshRuntime(models, config, None, provider)
        shapes = run_shape(Path(item['original']), Path(item['input']), local / 'shapes', current)
        batch.finish_case(local, Path(item['original']), item, shapes, inventory, {}, config, current)
    else:
        index = read(run / 'sam_geometry' / ident / 'index.json')
        assets = read(local / 'dedup/image_boxes_original.json')['assets']
        provider = FixedSamEvidence(index['groups'], assets, mode='critic', precheck=False, **settings['evidence'])
        current = FreshRuntime(models, config, None, provider)
    save(case / 'stage.json', {'stage': 'geometry', 'at': time.time()})
    provenance = source_manifest(run / 'localization', [item])
    scene_path = case / 'fitting/scene.json'
    summary_path = case / 'fitting/summary.json'
    cached_scene = read(scene_path) if scene_path.exists() else None
    finished_geometry = (
        settings.get('resume_finished_geometry', False)
        and cached_scene is not None
        and summary_path.exists()
        and read(summary_path).get('state') in ('completed', 'completed_with_unresolved')
        and cached_scene['source_sha256'] == item['source_sha256']
        and not any(
            o.get('stop_reason') in ('observation_transport_failed', 'check_transport_failed')
            for o in cached_scene['objects'].values()
        )
    )
    geometry_summary = (
        read(summary_path)
        if finished_geometry
        else run_case(ROOT, run / 'geometry', item, current, config, fit_pool, run / 'localization', provenance, False)
    )
    scene = read(scene_path)
    scene_hash = sha(scene_path)
    service_failures = [
        oid
        for oid, obj in scene['objects'].items()
        if obj.get('stop_reason') in {'observation_transport_failed', 'check_transport_failed'}
    ]
    if service_failures:
        raise RuntimeError(
            'Incomplete model transport; resume this case after service recovery: ' + ', '.join(service_failures)
        )
    save(case / 'stage.json', {'stage': 'native_sam_crops', 'at': time.time()})
    line_evidence(
        {'id': ident, 'original': item['original'], 'scene': str(scene_path)},
        {'side': 96, 'prompts': 'both', 'categories': list(STYLE_CATEGORIES), 'score_threshold': 0.5},
        checkpoint_root / 'sam_styles',
        models.sam,
        sam_pool,
    )
    save(case / 'stage.json', {'stage': 'styling', 'at': time.time()})
    opt = style_options(config)
    opt['sam_evidence_root'] = str(checkpoint_root / 'sam_styles')
    style_summary = style_case(
        scene,
        Path(item['original']),
        case / 'styling',
        current,
        opt,
        style_pool,
        render_slots,
        assets=assets,
        pixel_slots=pixel_slots,
    )
    if sha(scene_path) != scene_hash:
        raise AssertionError('Styles mutated geometry')
    row = case_row(
        SLIDE_WIDTH_PT=SLIDE_WIDTH_PT,
        began=began,
        case=case,
        etree=etree,
        geometry_summary=geometry_summary,
        ident=ident,
        item=item,
        run=run,
        scene_hash=scene_hash,
        settings=settings,
        style_summary=style_summary,
        zipfile=zipfile,
    )
    save(receipt, row)
    save(case / 'stage.json', {'stage': 'completed', 'at': time.time()})
    print('CASE_COMPLETE', ident, row, flush=True)
    return row
