"""Compose verified existing branches with the current ownership/image/text logic.

No shape/arrow/text recognition or SAM requests are scheduled. Inputs remain
read-only, and every case writes to its own resumable composition directory.
"""

from typing import Any, Dict, List
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from zipfile import ZipFile, ZIP_DEFLATED

from .compose import merge, sha, COMPOSITION_PROTOCOL
import functools
from .merge_case import compose_case, read, save  # noqa: F401  older modules import them from here
from .merge_prepare import inspect_sources, prepare  # noqa: F401  older modules import them from here


def write_delivery(
    *,
    Image: Any,
    completed: Any,
    errors: Any,
    fitz: Any,
    records: Dict[str, Dict[str, Any]],
    run: Any,
    settings: Any,
    sources: Any,
) -> None:
    """Write the delivery archive and the summary of the composed records; raise if any composition failed."""
    document = fitz.open()
    with ZipFile(run / 'delivery/editable_pptx.zip', 'w', ZIP_DEFLATED) as archive:
        for record in records:
            cid = record['item']['id']
            folder = run / 'delivery' / cid
            if cid not in completed:
                continue
            archive.write(folder / 'combined.pptx', cid + '.pptx')
            with Image.open(folder / 'comparison.png') as im:
                w, h = im.size
            page = document.new_page(width=1440, height=1440 * h / w)
            page.insert_image(page.rect, filename=str(folder / 'comparison.png'))
    if len(document):
        document.save(run / 'delivery/comparison.pdf', garbage=4, deflate=True)
    document.close()
    unresolved = [
        cid
        for cid, value in completed.items()
        if not value.get(
            'composition_ownership_complete',
            value.get('ownership', {}).get('quality_choice', {}).get('line_ownership_complete', True),
        )
    ]
    summary = {
        'state': 'completed_with_failures' if errors else 'completed_with_unresolved' if unresolved else 'completed',
        'unresolved_ownership_cases': unresolved,
        'expected': len(records),
        'requested': settings['requested'],
        'exported': len(completed),
        'errors': errors,
        'missing_sources': sources['missing'],
        'sam_requests': 0,
        'stage_recovery_requests': 0,
        'composition_only': True,
        'at': time.time(),
    }
    save(run / 'summary.json', summary)
    save(run / 'delivery/validation.json', summary)
    if errors:
        raise RuntimeError('Composition failures retained for resume')


def execute(run, *, record_stream=None):
    from PIL import Image, ImageDraw
    import fitz

    sys.path[:0] = [str(run / 'shape/code/src'), str(run / 'shape/code/vendor')]
    from shape_integration.common import Runtime
    from shape_integration.composition import extract
    from .quality_choice import review as choose_native
    from .image_assets import review as choose_texture, commit as commit_assets
    from .handoff import reconcile, surviving_scene

    settings = read(run / 'settings.json')
    sources = read(run / 'sources.json')
    records = [] if record_stream is not None else list(sources['ready'])
    code = run / 'code'
    expected = settings.get('expected', settings['requested']) if record_stream is not None else len(records)
    lock = (run / 'pipeline.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(run / 'shape/pipeline_config.json')
    runtime = Runtime(
        {
            **config,
            'api_concurrency': settings['api_global_concurrency'],
            'shape_schema_retries': 1,
            'reasoning_effort': 'high',
            'request_timeout_seconds': 360,
            'source_scope_workers': settings.get('source_scope_workers', 2),
            'mapping_workers': settings.get('mapping_workers', 2),
            'reuse_output_root': str(run),
            'reuse_request_roots': settings.get('reuse_request_roots', []),
        },
        settings['glm_url'],
        '',
    )
    editor = None
    if settings.get('image_edit', {}).get('enabled'):
        from .image_edit import Editor

        editor = Editor(settings['image_edit'])
    progress = {}
    mutex = threading.Lock()

    def notify(cid, **changes):
        with mutex:
            progress.setdefault(cid, {}).update(changes)
            save(
                run / 'progress.json',
                {
                    'expected': expected,
                    'requested': settings['requested'],
                    'completed': sum(r.get('state') == 'completed' for r in progress.values()),
                    'failed': sum(r.get('state') == 'failed' for r in progress.values()),
                    'missing_sources': len(sources['missing']),
                    'cases': progress,
                    'at': time.time(),
                },
            )

    def command(cid: str, tag: str, args: List[Any]) -> None:
        with (run / 'logs' / (cid + '_' + tag + '.log')).open('a') as log:
            p = subprocess.run(
                [sys.executable, '-B', str(code / 'full_recovery/text_stage.py'), *map(str, args)],
                cwd=code,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if p.returncode:
            raise RuntimeError(tag + ' failed; see logs/' + cid + '_' + tag + '.log')

    one = functools.partial(
        compose_case,
        Image=Image,
        ImageDraw=ImageDraw,
        choose_native=choose_native,
        choose_texture=choose_texture,
        code=code,
        command=command,
        commit_assets=commit_assets,
        editor=editor,
        extract=extract,
        notify=notify,
        reconcile=reconcile,
        run=run,
        runtime=runtime,
        settings=settings,
        surviving_scene=surviving_scene,
    )

    completed = {}
    errors = {}

    def tracked_one(record: Dict[str, Any]) -> Dict[str, Any]:
        # Streaming can wait a long time for the next source product. Publish
        # a failed case as soon as its own work finishes, independently of it.
        try:
            return one(record)
        except Exception as exc:
            cid = record['item']['id']
            save(run / 'cases' / cid / 'failure.json', {'error': str(exc), 'traceback': traceback.format_exc()})
            notify(cid, state='failed', error=str(exc))
            print('COMPOSITION_FAILED', cid, str(exc), flush=True)
            raise

    for record in records:
        notify(record['item']['id'], state='pending')
    with ThreadPoolExecutor(max_workers=settings['case_workers']) as pool:
        futures = {}
        for record in record_stream if record_stream is not None else list(records):
            if record_stream is not None:
                records.append(record)
                notify(record['item']['id'], state='pending')
            futures[pool.submit(tracked_one, record)] = record['item']['id']
        for future in as_completed(futures):
            cid = futures[future]
            try:
                completed[cid] = future.result()
            except Exception as exc:
                errors[cid] = str(exc)
    if record_stream is not None:
        sources = read(run / 'sources.json')
        order = {r['id']: i for i, r in enumerate(read(run / 'source_manifest.json')['images'])}
        records.sort(key=lambda r: order[r['item']['id']])
    write_delivery(
        Image=Image,
        completed=completed,
        errors=errors,
        fitz=fitz,
        records=records,
        run=run,
        settings=settings,
        sources=sources,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--shape-run', type=Path)
    p.add_argument('--text-run', type=Path)
    p.add_argument('--arrow-run', type=Path)
    p.add_argument(
        '--text-source', type=Path, help='Current text implementation; defaults to the same source as run_ppt.py'
    )
    p.add_argument(
        '--runtime-source',
        type=Path,
        help='API endpoint/font/renderer environment; credentials use the current default or --api-key-file',
    )
    p.add_argument(
        '--api-key-file', type=Path, action='append', help='Protected credential source; repeat for multiple files'
    )
    p.add_argument('--api-base-url', help='Explicit current provider endpoint; otherwise use the selected runtime')
    p.add_argument('--namespace', default='ailab-intern10')
    p.add_argument('--charged-group', default='intern10_proxy')
    p.add_argument('--worker-cpu', type=int, default=16)
    p.add_argument('--worker-memory-mib', type=int, default=65536)
    p.add_argument('--ids', nargs='+', help='Compose only the named source cases, preserving all other deliveries')
    p.add_argument('--case-workers', type=int, default=8)
    p.add_argument('--api-concurrency', type=int, default=24)
    p.add_argument('--resume-from', type=Path, help='Reuse only verified completed compositions read-only')
    p.add_argument(
        '--require-all', action='store_true', help='Refuse preparation while any requested branch product is incomplete'
    )
    p.add_argument('--image-edit-url', help='Optional SenseNova JSON /v1 image edit endpoint; disabled by default')
    p.add_argument('--image-edit-model', default='SenseNova-U1.5-8B-MoT')
    p.add_argument('--image-edit-concurrency', type=int, default=2)
    p.add_argument(
        '--reuse-assets-from',
        type=Path,
        help='Reuse validated image assets only with identical branch inputs and unchanged target/role/replacement scope',
    )
    args = p.parse_args()
    if args.prepare:
        if not all([args.shape_run, args.text_run, args.arrow_run]):
            p.error('Prepare needs all three existing product paths')
        prepare(Path(__file__).resolve().parents[1], args)
    else:
        execute(args.run_dir.resolve())


if __name__ == '__main__':
    main()
