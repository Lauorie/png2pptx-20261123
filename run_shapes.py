"""One resumable shape + style workflow, from original PNGs to editable PPTX.

Prepare on the submit host; run inference, pixel fitting and rendering in rjob.
No historical shape/image detections, fitted scenes or semantic seeds are used.
"""

from typing import Any, Callable, Dict, List, Optional
import argparse
import fcntl
import os
from pathlib import Path
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
import functools

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ['SHAPE_REFERENCE_ROOT'] = str(ROOT)
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor'), str(ROOT / 'experiment/shape_sam_guided')]

from run_shapes_case import process_case  # noqa: E402
from run_shapes_io import read, save, sha  # noqa: E402,F401
from run_shapes_prepare import input_records, prepare  # noqa: E402,F401  callers use run_shapes.prepare


def process_cases(
    *,
    Image: Any,
    fitz: Any,
    items: Any,
    process_unlimited: Any,
    progress: Any,
    report_root: Any,
    results: Any,
    run: Any,
    settings: Any,
    zipfile: Any,
) -> None:
    """Process every case on the fit, style and SAM pools; raise when any case failed."""

    def process(
        item: Dict[str, Any], fit_pool: ThreadPoolExecutor, style_pool: ThreadPoolExecutor, sam_pool: ThreadPoolExecutor
    ) -> Dict[str, Any]:
        slot_config = settings.get('case_slot_config')
        if slot_config:
            from full_recovery.case_slots import CaseSlots

            with CaseSlots(slot_config, 'shape').acquire(item['id']):
                return process_unlimited(item, fit_pool, style_pool, sam_pool)
        return process_unlimited(item, fit_pool, style_pool, sam_pool)

    progress()
    with (
        ThreadPoolExecutor(max_workers=settings.get('fitting_workers', 24)) as fit_pool,
        ThreadPoolExecutor(max_workers=settings.get('styling_workers', 16)) as style_pool,
        ThreadPoolExecutor(max_workers=8) as sam_pool,
        ThreadPoolExecutor(max_workers=settings.get('case_workers', 2)) as case_pool,
    ):
        pending = {case_pool.submit(process, item, fit_pool, style_pool, sam_pool): item for item in items}
        for future in as_completed(pending):
            item = pending[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {'id': item['id'], 'state': 'failed', 'error': str(exc), 'traceback': traceback.format_exc()}
                save(run / 'geometry/cases' / item['id'] / 'failure.json', row)
                print('CASE_FAILED', row, flush=True)
            results[item['id']] = row
            progress()
        if settings.get('resume_transport_cases_once', False):

            def transient_transport(row):
                error = row.get('error', '')
                return (
                    'Incomplete model transport' in error
                    or 'Model transport failed' in error
                    and any(f'HTTP {status}' in error for status in (408, 425, 429, 500, 502, 503, 504))
                )

            retry = [
                item
                for item in items
                if results[item['id']]['state'] == 'failed' and transient_transport(results[item['id']])
            ]
            # Retry only interrupted streams and transient provider statuses;
            # completed case receipts are hash-checked and skipped.
            retried = {case_pool.submit(process, item, fit_pool, style_pool, sam_pool): item for item in retry}
            for future in as_completed(retried):
                item = retried[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = {'id': item['id'], 'state': 'failed', 'error': str(exc), 'traceback': traceback.format_exc()}
                    save(run / 'geometry/cases' / item['id'] / 'failure.json', row)
                results[item['id']] = row
                progress()
    bundle_root = report_root / 'delivery'
    bundle_root.mkdir(parents=True, exist_ok=True)
    pdf = fitz.open()
    for item in items:
        comparison = run / 'delivery' / item['id'] / 'comparison.png'
        if comparison.exists():
            with Image.open(comparison) as im:
                w, h = im.size
            page = pdf.new_page(width=960, height=960 * h / w + 24)
            page.insert_text((10, 16), item['id'])
            page.insert_image(fitz.Rect(0, 24, 960, 960 * h / w + 24), filename=str(comparison))
    if len(pdf):
        pdf.save(bundle_root / 'comparison_125.pdf', garbage=4, deflate=True)
    pdf.close()
    with zipfile.ZipFile(bundle_root / 'editable_shapes.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for item in items:
            path = run / 'delivery' / item['id'] / 'shapes.pptx'
            if path.exists():
                archive.write(path, item['id'] + '.pptx')
    failed = [k for k, v in results.items() if v['state'] == 'failed']
    final = {
        'state': 'completed_with_failures'
        if failed
        else 'completed_with_unresolved'
        if any(v['state'] != 'completed' for v in results.values())
        else 'completed',
        'expected': len(items),
        'exported': len(items) - len(failed),
        'failed': failed,
        'cases': results,
        'maximum_stroke_width_pt': settings['maximum_stroke_width_pt'],
        'scope': 'shape_geometry_and_style',
        'original_inputs_unchanged': all(sha(i['original']) == i['source_sha256'] for i in items),
        'at': time.time(),
        'visual_accuracy_verified': False,
    }
    save(report_root / 'summary.json', final)
    if report_root == run:
        save(run / 'delivery/validation.json', final)
    else:
        save(report_root / 'validation.json', final)
    if failed:
        raise RuntimeError(str(len(failed)) + ' cases failed; checkpoints retained')


def execute(run, *, resume_settings=None, selected_ids=None, report_root=None):
    if os.environ.get('STYLE_CLUSTER_WORKER') != '1':
        raise RuntimeError('Execute through scripts/submit_shapes.sh')
    from PIL import Image
    from models import Models
    from runtime import ForwardRuntime
    from evidence import frame_crop, normalize_predictions, group_duplicates
    from core import public_proposal
    from shape_integration import image_bridge, batch
    from shape_integration.shape import discover, run_shape
    from shape_integration.sam_fixed import FixedSamEvidence
    from shape_integration.pipeline import run_case, source_manifest
    from shape_integration.styling import options as style_options
    from shape_integration.styling.controller import run_case as style_case
    from shape_integration.styling.width_limit import SLIDE_WIDTH_PT

    sys.path.insert(0, str(ROOT / 'experiment/style_line_sam'))
    from sam_tiles import run_case as line_evidence, STYLE_CATEGORIES
    import fitz
    import zipfile
    from lxml import etree

    class FreshRuntime(ForwardRuntime):
        def client(self, folder, budget):
            owner = self

            class Detector:
                root = Path(folder)
                base_url = owner.models.config['glm_url']

                def request_parameters(self) -> Dict[str, Any]:
                    return {
                        'model': 'GLM-5.3-Flash',
                        'max_tokens': min(budget, owner.models.config['glm_max_tokens']),
                        'temperature': 0,
                        'seed': owner.models.config['seed'],
                        'thinking': owner.config.get('thinking', 'on'),
                        'reasoning_effort': owner.config.get(
                            'reasoning_effort', owner.models.config.get('reasoning_effort', 'high')
                        ),
                    }

                def call(
                    self,
                    tag: str,
                    system: str,
                    prompt: Dict[str, Any],
                    images: List[Any],
                    validator: Optional[Callable[..., Any]] = None,
                ) -> Dict[str, Any]:
                    target = self.root / tag
                    try:
                        value = owner.call(target, 'detect', system, prompt, images, validator or (lambda x: x), budget)
                    except (RuntimeError, ValueError) as exc:
                        save(target / 'error_0.json', {'error': str(exc), 'type': type(exc).__name__})
                        raise
                    save(target / 'result.json', value)
                    return value

            return Detector()

    settings = read(run / 'settings.json')
    config = read(run / 'pipeline_config.json')
    if resume_settings is not None:
        overrides = read(resume_settings)
        allowed = {
            'case_slot_config',
            'sam_url',
            'sam_urls',
            'case_workers',
            'glm_concurrency',
            'fitting_workers',
            'styling_workers',
            'checkpoint_path_root',
            'resume_finished_geometry',
            'resume_transport_cases_once',
        }
        if set(overrides) - allowed:
            raise ValueError('Resume may only override scheduling/service settings')
        settings.update(overrides)
        if 'glm_concurrency' in overrides:
            limit = overrides['glm_concurrency']
            if type(limit) is not int or limit < 1:
                raise ValueError('Positive API concurrency required')
            config['api_concurrency'] = limit
    report_root = Path(report_root) if report_root is not None else run
    report_root.mkdir(parents=True, exist_ok=True)
    settings['sam_output_root'] = str(run)
    # Partition views have private aggregate manifests, but use canonical input
    # and SAM paths so an unchanged styling checkpoint keeps its exact identity.
    checkpoint_root = Path(settings.get('checkpoint_path_root', run))
    owner = (run / '.pipeline.lock').open('a')
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    items = []
    manifest = read(run / 'source_manifest.json')
    if selected_ids is not None:
        selected = set(read(selected_ids))
        if not selected <= {item['id'] for item in manifest['images']}:
            raise ValueError('Resume selection contains unknown shape cases')
        manifest = {**manifest, 'images': [item for item in manifest['images'] if item['id'] in selected]}
    for original in manifest['images']:
        path = Path(original['original'])
        if sha(path) != original['source_sha256']:
            raise ValueError('Original changed: ' + str(path))
        dest = checkpoint_root / 'inputs' / (original['id'] + '.png')
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            with Image.open(path) as image:
                ratio = 2048 / max(image.size)
                image.convert('RGB').resize(
                    tuple(max(1, round(v * ratio)) for v in image.size), Image.Resampling.LANCZOS
                ).save(dest)
        with Image.open(dest) as image:
            size = list(image.size)
        items.append({**original, 'input': str(dest), 'input_size': size, 'input_sha256': sha(dest)})
    for stage in ('localization', 'geometry'):
        save(
            run / stage / 'manifest.json',
            {'images': items, 'config': config, 'localization_source': str(run / 'localization')},
        )
    models = Models(settings)
    runtime = FreshRuntime(models, config, None)
    image_bridge.configure(runtime)
    render_slots = threading.BoundedSemaphore(2)
    pixel_slots = threading.BoundedSemaphore(2)
    results = {}
    state_lock = threading.Lock()
    pdf_lock = threading.Lock()

    def progress() -> None:
        save(
            report_root / 'progress.json',
            {
                'done': len(results),
                'expected': len(items),
                'failed': sum(r.get('state') == 'failed' for r in results.values()),
                'cases': results,
                'at': time.time(),
            },
        )

    process_unlimited = functools.partial(
        process_case,
        FixedSamEvidence=FixedSamEvidence,
        FreshRuntime=FreshRuntime,
        Image=Image,
        SLIDE_WIDTH_PT=SLIDE_WIDTH_PT,
        STYLE_CATEGORIES=STYLE_CATEGORIES,
        batch=batch,
        checkpoint_root=checkpoint_root,
        config=config,
        discover=discover,
        etree=etree,
        frame_crop=frame_crop,
        group_duplicates=group_duplicates,
        image_bridge=image_bridge,
        line_evidence=line_evidence,
        models=models,
        normalize_predictions=normalize_predictions,
        pixel_slots=pixel_slots,
        public_proposal=public_proposal,
        render_slots=render_slots,
        run=run,
        run_case=run_case,
        run_shape=run_shape,
        runtime=runtime,
        settings=settings,
        source_manifest=source_manifest,
        style_case=style_case,
        style_options=style_options,
        zipfile=zipfile,
    )

    process_cases(
        Image=Image,
        fitz=fitz,
        items=items,
        process_unlimited=process_unlimited,
        progress=progress,
        report_root=report_root,
        results=results,
        run=run,
        settings=settings,
        zipfile=zipfile,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--input-root', type=Path)
    p.add_argument('--ids', nargs='+')
    p.add_argument(
        '--max-stroke-pt',
        type=float,
        default=None,
        help='Optional physical stroke ceiling; default preserves source-measured widths',
    )
    p.add_argument('--resume-settings', type=Path)
    p.add_argument('--selected-ids', type=Path)
    p.add_argument('--report-root', type=Path)
    p.add_argument('--prepare', action='store_true')
    args = p.parse_args()
    if args.prepare:
        if args.input_root is None:
            p.error('--prepare needs --input-root')
        if args.max_stroke_pt is not None and not 0 < args.max_stroke_pt < 100:
            p.error('Invalid stroke ceiling')
        prepare(args)
    else:
        execute(
            args.run_dir.resolve(),
            resume_settings=args.resume_settings,
            selected_ids=args.selected_ids,
            report_root=args.report_root,
        )


if __name__ == '__main__':
    main()
