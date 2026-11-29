"""All-candidate shape refinement, independent local checks and model-selected discovery."""

from typing import Any, Dict, Optional
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
from pathlib import Path
import shutil
import threading
import traceback
import httpx
from PIL import Image
from . import full_prompts as prompts
from .api.stream_client import StreamingRelayClient
from .frames import Crop
from .pipeline import prepare_image, digest
from .render import export_scene
from .scene import save, now
from .full_pipeline_ownership import inventory, check_ownership, apply_full_refinement, ownership_state, full_summary  # noqa: F401
from .full_pipeline_refine import RefinementSteps
from .full_pipeline_discovery import DiscoverySteps


class FullImageRunner(RefinementSteps, DiscoverySteps):
    # One thread owns each scene. Network concurrency is across images, so scene commits are serialized.
    def __init__(self, scene, root, clients, args):
        self.scene = scene
        self.root = root
        self.clients = clients
        self.args = args
        self.case = scene['image']['id']
        self.folder = root / 'results' / self.case
        self.folder.mkdir(parents=True, exist_ok=True)
        self.image = Image.open(root / scene['image']['input']).convert('RGB')
        self.scene_path = self.folder / 'scene.json'
        self.segment = getattr(args, 'segment', None)
        if getattr(args, 'resume', False):
            scene.setdefault('continuations', []).append(
                {
                    'segment': self.segment,
                    'utc': now(),
                    'previous_run_state': scene.get('run_state'),
                    'previous_summary': full_summary(scene),
                    'crop_scale': args.crop_scale,
                    'crop_max_edge': args.crop_max_edge,
                }
            )
            scene['run_state'] = 'running'
        else:
            scene.update(
                scope='Full candidate shape experiment; separate geometry checks and model-selected discovery; other categories pending',
                coverage_checks=[],
                search_regions=[],
                crop_plans=[],
                run_state='running',
            )
            for o in scene['objects'].values():
                o.update(selected=True, status='required_pending', origin='seed', attempted=False, export_enabled=False)
        self.checkpoint()

    def make_crop(self, box):
        crop = Crop.from_model(box, self.image.size)
        factor = getattr(self.args, 'crop_scale', None)
        return crop.scaled(factor, getattr(self.args, 'crop_max_edge', 2048)) if factor is not None else crop

    def call_tag(self, tag):
        return f'{self.case}/segments/{self.segment}/{tag}' if self.segment else f'{self.case}/{tag}'

    def request_path(self, tag):
        return 'calls/' + self.call_tag(tag) + '/request.json'

    def checkpoint(self, export=False):
        result = full_summary(self.scene)
        save(self.scene_path, self.scene)
        save(self.folder / 'summary.json', result)
        if export:
            try:
                result['export_counts'] = export_scene(self.scene, self.folder, self.image)
                save(self.folder / 'summary.json', result)
            except Exception as exc:
                self.error('export', exc)
        return result

    def error(self, stage, exc, ident=None):
        event = {'type': 'execution_error', 'stage': stage, 'object_id': ident, 'error': str(exc), 'utc': now()}
        self.scene['issues'].append(event)
        save(
            self.folder / 'errors' / (stage.replace('/', '_') + '.json'), {**event, 'traceback': traceback.format_exc()}
        )
        print(f'{self.case} {stage}: ERROR {str(exc)[:200]}', flush=True)

    def call(self, stage, tag, prompt, images, validator):
        def normalized_result(raw):
            return validator(prompts.round_coordinates(validator(raw)))

        return self.clients[stage].call(
            self.call_tag(tag), prompts.SYSTEM, prompts.coordinate_prompt(prompt), images, normalized_result
        )

    def process_queue(self, ids, round_name):
        crops = self.plan(ids, round_name)
        for index, ident in enumerate(ids):
            try:
                self.refine(ident, crops[ident])
            except Exception as exc:
                self.error('object_fatal_' + ident, exc, ident)
                self.scene['objects'][ident].update(attempted=True, status='failed')
            if (index + 1) % self.args.export_every == 0:
                self.checkpoint(export=True)
        self.checkpoint(export=True)

    def run(self):
        if getattr(self.args, 'resume', False):
            check_ids = [
                i
                for i, o in self.scene['objects'].items()
                if o.get('fit')
                and o.get('export_enabled')
                and o['status'] in ('refined_unverified', 'failed_with_diagnostic_fit', 'processing')
            ]
            skip = {'accepted_by_model', 'rejected', 'rejected_by_model', 'duplicate', 'represented_by_children'}
            retry_ids = [
                i
                for i, o in self.scene['objects'].items()
                if i not in check_ids and (not o['attempted'] or o['status'] not in skip)
            ]
            save(
                self.folder / f'continuation_{self.segment}.json',
                {
                    'check_existing_ids': check_ids,
                    'refinement_queue': retry_ids,
                    'preserved_ids': [i for i in self.scene['objects'] if i not in check_ids and i not in retry_ids],
                },
            )
            for ident in check_ids:
                try:
                    self.recheck_existing(ident)
                except Exception as exc:
                    self.error('resume_check_' + ident, exc, ident)
            if retry_ids:
                self.process_queue(retry_ids, 'resumed_pending')
            for record in list(self.scene['search_regions']):
                if record['status'] in ('pending', 'failed'):
                    record.setdefault('history', []).append(
                        {'status': record['status'], 'utc': now(), 'segment': self.segment}
                    )
                    self.discover(record, 0)
            pending = [i for i, o in self.scene['objects'].items() if not o['attempted']]
            if pending:
                self.process_queue(pending, 'resumed_discovery')
        else:
            self.process_queue(list(self.scene['objects']), 'initial')
        for r in range(self.args.coverage_rounds + 1):
            try:
                records = self.coverage(r)
            except Exception as exc:
                self.error(f'coverage_round_{r}', exc)
                continue
            if not records:
                break
            if r == self.args.coverage_rounds:
                for record in records:
                    record['status'] = 'coverage_budget_exhausted'
                break
            for record in records:
                self.discover(record, 0)
            # No per-region or per-image target limit; sweep persisted inventory, including partial discoveries.
            ids = [i for i, o in self.scene['objects'].items() if not o['attempted']]
            if ids:
                self.process_queue(ids, f'expansion_{r}')
        # Catch any pending objects even if a discovery failed after committing candidates.
        pending = [i for i, o in self.scene['objects'].items() if not o['attempted']]
        if pending:
            self.process_queue(pending, 'final_pending')
        self.scene.update(run_state='ended', ended_utc=now())
        result = self.checkpoint(export=True)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result


def run_configured(*, args: Any, previous: Any, root: Path, seed: Optional[Dict[str, Any]]) -> None:
    """Check the model endpoint, then run the stages of the configured job under its root."""
    project = Path(__file__).resolve().parents[1]
    with httpx.Client(trust_env=False, timeout=20) as session:
        response = session.get(args.base_url.rstrip('/') + '/models')
        response.raise_for_status()
        models = response.json()
    matching = [m for m in models['data'] if m['id'] == args.model]
    if not matching:
        raise ValueError('Requested model absent from live service')
    if matching[0].get('max_model_len', args.max_tokens + 1) <= args.max_tokens:
        raise ValueError('Output token budget leaves no room for inputs')
    segment_root = root / 'segments' / args.segment if args.resume else root
    if args.resume:
        segment_root.mkdir(parents=True, exist_ok=False)
    save(segment_root / 'live_models.json', models)
    snapshot = segment_root / 'code_snapshot'
    snapshot.mkdir()
    for name in ['png2pptx', 'tests', 'design']:
        shutil.copytree(project / name, snapshot / name, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['run_full.py', 'review_full.py', 'review_m1.py', 'REQUIREMENTS.zh-CN.md', 'README.md']:
        shutil.copyfile(project / name, snapshot / name)
    save(
        segment_root / 'code_sha256.json',
        {str(f.relative_to(snapshot)): digest(f) for f in sorted(snapshot.rglob('*')) if f.is_file()},
    )
    if args.resume:
        save(segment_root / 'previous_manifest.json', previous)
        for item in previous['images']:
            checkpoint = segment_root / 'source_checkpoints' / item['id']
            checkpoint.mkdir(parents=True)
            for name in ['scene.json', 'summary.json']:
                shutil.copyfile(root / 'results' / item['id'] / name, checkpoint / name)
        scenes = [json.loads((root / 'results' / item['id'] / 'scene.json').read_text()) for item in previous['images']]
        for scene in scenes:
            with Image.open(root / scene['image']['input']) as image:
                if list(image.size) != scene['image']['input_size'] or max(image.size) != 2048:
                    raise ValueError('Global input changed during resume')
        manifest = copy.deepcopy(previous)
        manifest.setdefault('initial_config', copy.deepcopy(previous['config']))
    else:
        old = json.loads((seed / 'manifest.json').read_text())
        scenes = [prepare_image(seed, root, item) for item in sorted(old['images'], key=lambda i: i['id'])]
        manifest = {
            'schema_version': 'png2pptx.shape_full.2',
            'started_utc': now(),
            'seed_run': str(seed),
            'initial_candidate_count': sum(len(s['objects']) for s in scenes),
            'images': [s['image'] for s in scenes],
        }
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    segment_record = {
        'id': args.segment or 'initial',
        'started_utc': now(),
        'prompt_version': prompts.VERSION,
        'config': config,
        'code_snapshot': str(snapshot.relative_to(root)),
        'source': 'existing scene checkpoints' if args.resume else 'seed bbox inventory',
    }
    manifest.setdefault('execution_segments', []).append(segment_record)
    manifest.update(
        run_kind='Continuation from existing scene checkpoints; accepted geometry preserved with original provenance; current requests use new settings'
        if args.resume
        else 'Fresh full-inventory calls using reused seed bboxes and clean images',
        prompt_version=prompts.VERSION,
        config=config,
        model=args.model,
        base_url=args.base_url,
        thinking='on',
        input_long_edge=2048,
        max_tokens=args.max_tokens,
        max_targets_per_image=None,
        active_segment=args.segment,
        crop_resize_policy={
            'requested_scale': args.crop_scale,
            'max_long_edge': args.crop_max_edge,
            'formula': 'min(requested_scale, max_long_edge / crop_long_edge)',
        },
        coordinate_precision={
            'model_coordinate_decimals': 2,
            'internal_transforms': 'full floating-point precision',
            'raw_model_responses': 'preserved unchanged',
        },
        budgets_note='Every candidate is processed. Iteration budgets can leave explicit unresolved objects/search regions; candidate processing is not measured visual recall.',
        coordinate_policy='Global input long edge 2048; crop scale is min(3,2048/crop_long_edge) by default. New model coordinates round to 2 decimals; internal Pillow half-pixel transforms retain full precision. Historical request frames remain authoritative.',
    )
    save(root / 'manifest.json', manifest)
    save(segment_root / 'segment.json', segment_record)
    semaphore = threading.Semaphore(args.workers)
    lock = threading.Lock()
    clients = {}
    for stage in ['refine', 'plan', 'check', 'coverage', 'discovery']:
        clients[stage] = StreamingRelayClient(
            root / 'calls',
            args.model,
            semaphore,
            args.base_url,
            None,
            max_tokens=args.max_tokens,
            max_attempts=1,
            read_timeout=1800,
            thinking='on',
        )
        clients[stage].lock = lock
    results = []

    def global_status(state):
        summaries = [json.loads(f.read_text()) for f in sorted((root / 'results').glob('*/summary.json'))]
        save(
            root / 'summary.json',
            {
                'state': state,
                'active_segment': args.segment,
                'updated_utc': now(),
                'completed_images': len(results),
                'total_images': len(scenes),
                'results': summaries,
                'fatal_errors': [r for r in results if 'fatal_error' in r],
            },
        )

    runners = [FullImageRunner(s, root, clients, args) for s in scenes]
    global_status('running')
    print(
        f'RUN segment={args.segment or "initial"} max_tokens={args.max_tokens} crop_scale={args.crop_scale} crop_max_edge={args.crop_max_edge} coordinates=2dp',
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(r.run): r.case for r in runners}
        for future in as_completed(jobs):
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({'case': jobs[future], 'fatal_error': str(exc), 'traceback': traceback.format_exc()})
                save(
                    root / 'results' / jobs[future] / ('fatal_error_' + (args.segment or 'initial') + '.json'),
                    results[-1],
                )
            global_status('running')
    global_status('ended')


def main(argv=None):
    from datetime import datetime
    import fcntl

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed-run', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--segment')
    p.add_argument('--base-url', default='http://10.102.252.163:10088/v1')
    p.add_argument('--model', default='GLM-5.3-Flash')
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--plan-batch-size', type=int, default=8)
    p.add_argument('--context-rounds', type=int, default=2)
    p.add_argument('--correction-rounds', type=int, default=1)
    p.add_argument('--error-retries', type=int, default=1)
    p.add_argument('--coverage-rounds', type=int, default=2)
    p.add_argument('--discovery-depth', type=int, default=2)
    p.add_argument('--export-every', type=int, default=4)
    p.add_argument(
        '--max-tokens',
        type=int,
        default=150000,
        help='One uniform output budget for every model stage, including thinking.',
    )
    p.add_argument('--crop-scale', type=float, default=3)
    p.add_argument('--crop-max-edge', type=int, default=2048)
    args = p.parse_args(argv)
    if min(args.workers, args.plan_batch_size, args.export_every, args.max_tokens) < 1:
        p.error('Positive execution sizes required')
    if (
        min(args.context_rounds, args.correction_rounds, args.error_retries, args.coverage_rounds, args.discovery_depth)
        < 0
    ):
        p.error('Budgets must be nonnegative')
    Crop.from_model([0, 0, 10, 10], [2048, 2048]).scaled(args.crop_scale, args.crop_max_edge)
    root = args.output.resolve()
    previous = None
    if args.resume:
        previous = json.loads((root / 'manifest.json').read_text())
        args.segment = args.segment or 'resume_' + datetime.now().strftime('%Y%m%d_%H%M%S')
        if not args.segment or any(not (c.isalnum() or c in '_-') for c in args.segment):
            p.error('Invalid segment ID')
        if not args.seed_run:
            args.seed_run = Path(previous['seed_run'])
    else:
        if not args.seed_run:
            p.error('--seed-run is required for a fresh run')
        if args.segment:
            p.error('--segment is reserved for continuation')
        root.mkdir(parents=True, exist_ok=False)
    run_lock = (root / 'run.lock').open('a+')
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another controller already holds this run lock')
    seed = args.seed_run.resolve()
    run_configured(args=args, previous=previous, root=root, seed=seed)
    print('FULL RUN ENDED ' + str(root), flush=True)


if __name__ == '__main__':
    main()
