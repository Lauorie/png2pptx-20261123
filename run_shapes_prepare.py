"""Prepare a shape run on the submit host: the inputs, the settings and the frozen code."""

from typing import Any, List, Optional

import json
from pathlib import Path
import shutil
import time
from run_shapes_io import ROOT, read, save, sha


def input_records(dataset: Path, requested_ids: Optional[List[Any]] = None) -> List[Any]:
    """Read the existing taskset format or a bounded package catalog."""
    dataset = Path(dataset).resolve()
    taskset = dataset / 'taskset.txt'
    if taskset.is_file():
        ids = taskset.read_text().split()
        if requested_ids:
            unknown = set(requested_ids) - set(ids)
            if unknown:
                raise ValueError('Unknown task IDs: ' + ','.join(sorted(unknown)))
            ids = [ident for ident in ids if ident in set(requested_ids)]
        return [(ident, dataset / 'tasks' / ident / 'reference.png') for ident in ids]

    catalogs = [dataset / 'catalog.json']
    catalogs.extend(path / 'catalog.json' for path in sorted(dataset.iterdir()) if path.is_dir())
    catalog_path = next((path for path in catalogs if path.is_file()), None)
    if catalog_path is None:
        raise ValueError('Input root needs taskset.txt or a package catalog.json')
    catalog = read(catalog_path)
    rows = catalog.get('items') if isinstance(catalog, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError('Package catalog needs a nonempty items list')
    first = rows[0]
    relative = first.get('image') if isinstance(first, dict) else None
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('Catalog image paths must be relative to the package root')
    roots = [dataset, catalog_path.parent, dataset.parent]
    package_root = next((root.resolve() for root in roots if (root / relative).is_file()), None)
    if package_root is None:
        raise FileNotFoundError('Catalog image is missing: ' + relative)

    records = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('image'), str):
            raise ValueError('Catalog item needs an image path')
        ident = row.get('case_key') or row.get('id_padded') or row.get('id')
        if ident is None:
            raise ValueError('Catalog item needs a stable case identifier')
        path = Path(row['image'])
        if path.is_absolute():
            raise ValueError('Catalog image paths must be relative')
        resolved = package_root / path
        if not resolved.is_file():
            raise FileNotFoundError(str(resolved))
        records.append((str(ident), resolved))
    ids = [ident for ident, _ in records]
    if len(set(ids)) != len(ids):
        raise ValueError('Catalog case identifiers must be unique')
    if requested_ids:
        unknown = set(requested_ids) - set(ids)
        if unknown:
            raise ValueError('Unknown catalog cases: ' + ','.join(sorted(unknown)))
        selected = set(requested_ids)
        records = [record for record in records if record[0] in selected]
    return records


def prepare(args):
    """Freeze only executable dependencies and an original-input manifest."""
    from PIL import Image

    run = args.run_dir.resolve()
    dataset = args.input_root.resolve()
    if run.exists():
        raise ValueError('Use a new run directory: ' + str(run))
    records = input_records(dataset, args.ids)
    items = []
    for ident, path in records:
        with Image.open(path) as image:
            size = list(image.size)
        items.append({'id': ident, 'original': str(path), 'source_size': size, 'source_sha256': sha(path)})
    settings = read(ROOT / 'experiment/shape_sam_guided/settings.recommended.json')
    settings.update(
        project_root=str(ROOT),
        input_root=str(dataset),
        case_workers=2,
        namespace='ailab-llmmultimodal',
        charged_group='llmmultimodal_gpu_pool',
        worker_cpu=32,
        glm_tp=4,
        glm_max_tokens=100000,
        glm_concurrency=12,
        glm_request_timeout_seconds=3600,
        sam_cache_only=False,
        reuse_sam_indices=[],
        sam_cache_run=None,
        worker_max_seconds=86400,
        idle_stop_seconds=1800,
        sam_python='/data/dongdaozhu/conda/envs/sam3/bin/python',
        glm_ports=[10088, 10089],
        glm_max_model_len=262144,
        glm_max_num_seqs=24,
        sam_checkpoint_sha256='1a1df9b2d12bb57a6c20038171ef6f1c2d831b9064f7af3aff11096d8f26f285',
        maximum_stroke_width_pt=args.max_stroke_pt,
    )
    settings['sam_checkpoint'] = str(Path(settings['training_run']) / 'checkpoints/best.pt')
    config = read(ROOT / 'config.json')
    config.update(
        case_workers=2,
        api_concurrency=12,
        fitting_enabled=True,
        styling_enabled=False,
        arrows_enabled=False,
        texts_enabled=False,
        image_export_enabled=False,
    )
    config['fitting'].update(
        max_revisions=1,
        workers=24,
        recover_clipped_partial=True,
        geometry_guard_enabled=True,
        sam_radius_refinement=True,
        conditional_geometry_critic=True,
        projected_edge_refinement=True,
        source_frame_refinement=True,
        source_span_checks=False,
    )
    config['styling'].update(
        maximum_stroke_width_pt=args.max_stroke_pt,
        minimum_stroke_width_px=0.0,
        workers=16,
        case_workers=2,
        pixel_workers=2,
        render_workers=2,
        color_roles_enabled=True,
        max_tokens=100000,
        conditional_pattern_critic=True,
        sam_visual_pattern=True,
    )
    for name in ('jobs', 'services/logs', 'delivery'):
        (run / name).mkdir(parents=True, exist_ok=True)
    snapshot = run / 'code'
    for directory in ('src', 'png2pptx', 'vendor', 'inputs', 'full_recovery'):
        shutil.copytree(
            ROOT / directory, snapshot / directory, symlinks=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc')
        )
    for relative in ('run_shapes.py', 'config.json', 'scripts/shape_worker.py', 'tests'):
        src = ROOT / relative
        dst = snapshot / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'tmp*', '.pytest_cache'))
        else:
            shutil.copy2(src, dst)
    for src in ROOT.glob('run*.py'):
        shutil.copy2(src, snapshot / src.name)
    for directory in ('shape_sam_guided', 'style_line_sam'):
        target = snapshot / 'experiment' / directory
        target.mkdir(parents=True, exist_ok=True)
        for src in (ROOT / 'experiment' / directory).glob('*.py'):
            shutil.copy2(src, target / src.name)
    shutil.copytree(
        ROOT / 'experiment/style_line_sam/service',
        snapshot / 'experiment/style_line_sam/service',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'),
    )
    # Regression controls import only these pure point/mask helpers. Their
    # optional API experiment imports stay inside main(), outside production.
    controls = snapshot / 'experiments/final_shape_critic_20261020'
    controls.mkdir(parents=True, exist_ok=True)
    for name in ('native_corner_probe.py', 'native_corner_mask_fit.py'):
        shutil.copy2(ROOT / 'experiments/final_shape_critic_20261020' / name, controls / name)
    files = {
        str(p.relative_to(snapshot)): sha(p) for p in sorted(snapshot.rglob('*')) if p.is_file() and not p.is_symlink()
    }
    save(run / 'source_manifest.json', {'dataset': str(dataset), 'images': items, 'reference_png_only': True})
    save(run / 'settings.json', settings)
    save(run / 'pipeline_config.json', config)
    save(run / 'code_sha256.json', files)
    save(run / 'status.json', {'phase': 'prepared', 'expected': len(items), 'at': time.time()})
    print(json.dumps({'run': str(run), 'samples': len(items), 'max_stroke_pt': args.max_stroke_pt}))
