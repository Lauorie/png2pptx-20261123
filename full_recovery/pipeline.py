"""Run preserved per-stage schedulers and compose completed cases as they arrive."""

from typing import Any, Dict, Tuple
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile, ZIP_DEFLATED

from .compose import merge, sha, COMPOSITION_PROTOCOL
from .handoff import reconcile
import functools
from .pipeline_cases import pipeline_compose_case, pipeline_text_case, read, save  # noqa: F401  older modules import them from here


def check_branch_failures(
    *,
    arrow_future: Any,
    cancel: Any,
    composed: Any,
    errors: Any,
    items: Any,
    run: Any,
    shape_future: Any,
    text_futures: Any,
) -> None:
    """Raise the failure of a finished branch, save the stage status and wait a little for a cancel."""
    if shape_future.done() and shape_future.exception():
        # Per-case shape failures are already explicit; a global
        # failure with no such markers must stop the integration.
        if not any((run / 'shape/geometry/cases' / i['id'] / 'failure.json').exists() for i in items):
            raise shape_future.exception()
    if arrow_future.done() and arrow_future.exception():
        raise arrow_future.exception()
    for future in text_futures:
        if future.done() and future.exception():
            raise future.exception()
    save(
        run / 'stage_status.json',
        {
            'shape_batch_done': shape_future.done(),
            'text_workers_done': sum(f.done() for f in text_futures),
            'composed': len(composed),
            'failed': len(errors),
            'expected': len(items),
            'at': time.time(),
        },
    )
    if len(composed) + len(errors) < len(items):
        cancel.wait(10)


def run_branches_and_compose(
    *,
    Image: Any,
    cancel: Any,
    code: Any,
    command: Any,
    editor: Any,
    items: Any,
    notify: Any,
    run: Any,
    settings: Any,
    shape_env: Any,
    stop: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run the shape, arrow and text branches and compose each case; return what was composed and the errors."""

    def shape_batch() -> None:
        command('shape_batch', [run / 'shape/code/run_shapes.py', '--run-dir', run / 'shape'], shape_env)

    def arrow_batch() -> None:
        remaining = [i['id'] for i in items if not arrow_complete(i)]
        if not remaining:
            return
        command(
            'arrow_batch',
            [
                code / 'full_recovery/arrow_stage.py',
                '--backend',
                run / 'backends/arrow',
                '--run',
                run / 'arrows',
                '--config',
                run / 'arrows/config.json',
                '--frozen',
                '--cases',
                *remaining,
            ],
        )

    text_case = functools.partial(
        pipeline_text_case, code=code, command=command, notify=notify, run=run, settings=settings
    )

    def text_worker(index):
        for item in items[index :: settings['text_workers']]:
            if cancel.is_set():
                break
            try:
                text_case(item, index)
            except Exception as exc:
                save(
                    run / 'texts' / item['id'] / 'failure.json',
                    {'error': str(exc), 'traceback': traceback.format_exc()},
                )
                notify(item['id'], text='failed', text_error=str(exc))

    def arrow_complete(item):
        folder = run / 'arrows/cases' / item['id']
        if not (folder / 'completed.json').exists():
            return None
        if read(folder / 'source_manifest.json')['image_sha256'] != item['source_sha256']:
            raise ValueError('Arrow source hash mismatch: ' + item['id'])
        if not (folder / 'arrows.pptx').exists():
            raise ValueError('Arrow completion lacks PPTX')
        return folder

    compose_case = functools.partial(
        pipeline_compose_case,
        Image=Image,
        code=code,
        command=command,
        editor=editor,
        notify=notify,
        run=run,
        settings=settings,
    )

    for item in items:
        notify(item['id'], state='pending')
    composed = {}
    pending = {}
    errors = {}
    pool = ThreadPoolExecutor(max_workers=2)
    with ThreadPoolExecutor(max_workers=2 + settings['text_workers']) as stages:
        shape_future = stages.submit(shape_batch)
        arrow_future = stages.submit(arrow_batch)
        text_futures = [stages.submit(text_worker, i) for i in range(settings['text_workers'])]
        try:
            while len(composed) + len(errors) < len(items):
                if cancel.is_set():
                    raise RuntimeError('Cancelled')
                for item in items:
                    ident = item['id']
                    if ident in composed or ident in errors or ident in pending:
                        continue
                    if (run / 'shape/geometry/cases' / ident / 'failure.json').exists():
                        errors[ident] = 'Shape stage failed'
                        notify(ident, state='failed', error=errors[ident])
                        continue
                    if (run / 'texts' / ident / 'failure.json').exists():
                        errors[ident] = 'Text stage failed'
                        notify(ident, state='failed', error=errors[ident])
                        continue
                    arrow = arrow_complete(item)
                    if (
                        arrow
                        and (run / 'shape/geometry/cases' / ident / 'complete.json').exists()
                        and (run / 'texts' / ident / 'summary.json').exists()
                    ):
                        pending[ident] = pool.submit(compose_case, item, arrow)
                    elif arrow_future.done() and not arrow:
                        errors[ident] = 'Arrow stage ended without this case'
                        notify(ident, state='failed', error=errors[ident])
                    elif shape_future.done() and not (run / 'shape/geometry/cases' / ident / 'complete.json').exists():
                        errors[ident] = 'Shape stage ended without this case'
                        notify(ident, state='failed', error=errors[ident])
                for ident, future in list(pending.items()):
                    if not future.done():
                        continue
                    try:
                        composed[ident] = future.result()
                    except Exception as exc:
                        errors[ident] = str(exc)
                        notify(ident, state='failed', error=str(exc))
                        save(
                            run / 'cases' / ident / 'failure.json',
                            {'error': str(exc), 'traceback': traceback.format_exc()},
                        )
                    del pending[ident]
                check_branch_failures(
                    arrow_future=arrow_future,
                    cancel=cancel,
                    composed=composed,
                    errors=errors,
                    items=items,
                    run=run,
                    shape_future=shape_future,
                    text_futures=text_futures,
                )
        except BaseException:
            stop()
            raise
        finally:
            pool.shutdown(wait=True)
    return composed, errors


def execute(run):
    if os.environ.get('STYLE_CLUSTER_WORKER') != '1':
        raise RuntimeError('Use scripts/submit_ppt.sh')
    from PIL import Image
    import fitz

    code = run / 'code'
    settings = read(run / 'settings.json')
    items = read(run / 'source_manifest.json')['images']
    editor = None
    if settings.get('image_edit', {}).get('enabled'):
        from .image_edit import Editor

        editor = Editor(settings['image_edit'])
    owner = (run / 'pipeline.lock').open('a')
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    children = []
    children_lock = threading.Lock()
    cancel = threading.Event()
    statuses = {}
    state_lock = threading.RLock()
    main_env = {**os.environ, 'PPT_LOCAL_GLM': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    stage_env = {**main_env, 'PYTHONPATH': str(Path(settings['source_project']) / '.runtime/shape_layers_py311')}

    def command(name, argv, env=stage_env, affinity=None):
        logpath = run / 'logs' / (name + '.log')
        logpath.parent.mkdir(exist_ok=True)
        with logpath.open('a', buffering=1) as log:
            cpu_set = set(affinity) if affinity else None
            child = subprocess.Popen(
                [sys.executable, '-B', '-u', *map(str, argv)],
                env=env,
                cwd=run,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                preexec_fn=(lambda: os.sched_setaffinity(0, cpu_set)) if cpu_set else None,
            )
            with children_lock:
                children.append(child)
            while child.poll() is None:
                if cancel.wait(2):
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    child.wait(timeout=30)
                    raise RuntimeError('Workflow cancelled')
            if child.returncode:
                raise RuntimeError(name + ' exited ' + str(child.returncode) + '; see ' + str(logpath))

    def stop(*signals):
        cancel.set()
        with children_lock:
            for child in children:
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
        if signals:
            raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    def notify(ident, **row):
        with state_lock:
            statuses.setdefault(ident, {}).update(row)
            save(
                run / 'progress.json',
                {
                    'expected': len(items),
                    'completed': sum(v.get('state') == 'completed' for v in statuses.values()),
                    'failed': sum(v.get('state') == 'failed' for v in statuses.values()),
                    'cases': statuses,
                    'at': time.time(),
                },
            )

    shape_env = {**stage_env, 'SHAPE_REFERENCE_ROOT': str(run / 'shape/code')}

    composed, errors = run_branches_and_compose(
        Image=Image,
        cancel=cancel,
        code=code,
        command=command,
        editor=editor,
        items=items,
        notify=notify,
        run=run,
        settings=settings,
        shape_env=shape_env,
        stop=stop,
    )
    document = fitz.open()
    with ZipFile(run / 'delivery/editable_pptx.zip', 'w', ZIP_DEFLATED) as archive:
        for item in items:
            folder = run / 'delivery' / item['id']
            if not (folder / 'combined.pptx').exists():
                continue
            archive.write(folder / 'combined.pptx', item['id'] + '.pptx')
            with Image.open(folder / 'comparison.png') as image:
                w, h = image.size
            page = document.new_page(width=1440, height=1440 * h / w)
            page.insert_image(page.rect, filename=str(folder / 'comparison.png'))
    if len(document):
        document.save(run / 'delivery/comparison.pdf')
    document.close()
    summary = {
        'state': 'completed_with_failures' if errors else 'completed',
        'expected': len(items),
        'exported': len(composed),
        'errors': errors,
        'cases': composed,
        'originals_unchanged': all(sha(i['original']) == i['source_sha256'] for i in items),
        'visual_accuracy_verified': False,
        'at': time.time(),
    }
    save(run / 'summary.json', summary)
    save(run / 'delivery/validation.json', summary)
    if errors:
        raise RuntimeError('Some cases failed; inspect explicit per-case records')
