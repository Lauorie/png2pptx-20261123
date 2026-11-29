"""Freeze three independent implementations and register the original PNGs."""

from typing import Any, Dict, Tuple
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace


from .json_files import read, save, sha  # noqa: F401  older modules import them from here
from .prepare_text import freeze_text  # noqa: F401  older modules import them from here


def configure_arrow_and_text_runs(
    *,
    args: Any,
    arrow_config: Any,
    arrow_reference: Any,
    items: Any,
    project: Any,
    run: Any,
    sam_backend: Any,
    text_config: Any,
    text_source: Any,
) -> Dict[str, Any]:
    """Create the arrow and text runs with their configs and return the settings of the shape run."""
    arrow_run = run / 'arrows'
    arrow_run.mkdir()
    arrow_config.update(
        base_url='http://127.0.0.1:10089/v1',
        model='GLM-5.3-Flash',
        input_run=str(arrow_run / 'inputs'),
        global_predictions_run=str(arrow_run / 'global_input'),
        model_cache_from=None,
        sam_cache_from=[],
        sam_url='http://127.0.0.1:18107',
    )
    for name in ('style_resume_from', 'coverage_resume_from'):
        arrow_config.pop(name, None)
    save(arrow_run / 'config.json', arrow_config)
    save(arrow_run / 'scope.json', {'cases': [i['id'] for i in items]})
    save(arrow_run / 'global_input/manifest.json', {'images': items})
    for item in items:
        path = arrow_run / 'inputs/cases' / item['id'] / 'clean.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(item['original'])
    settings = read(run / 'shape/settings.json')
    settings['sam_ports'] = settings['sam_ports'][:3]
    settings.update(
        worker_max_seconds=172800,
        namespace='ailab-llmshare',
        charged_group='llmshare_gpu',
        worker_cpu=64,
        glm_dp=1,
        colocated_glm=False,
        glm_profiles={
            'glm_a': {
                'glm_tp': 4,
                'glm_dp': 1,
                'glm_max_model_len': 262144,
                'glm_max_num_seqs': 24,
                'glm_gpu_memory_utilization': 0.9,
            },
            'glm_b': {
                'glm_tp': 4,
                'glm_dp': 1,
                'glm_max_model_len': 262144,
                'glm_max_num_seqs': 24,
                'glm_gpu_memory_utilization': 0.72,
            },
        },
        sam_devices=[4, 5, 6],
        arrow_sam_device=7,
        arrow_sam_port=18107,
        text_workers=2,
        text_api_limit_per_case=text_config['api_concurrency'],
        # PNG2PPTX_CPU_ENV relocates the CPU environment; the default is the cluster mount.
        text_ocr_python=os.environ.get('PNG2PPTX_CPU_ENV', '/opt/shape-cpu') + '/bin/python',
        # Category names come from the manifest frozen in this run, not the training dataset.
        dataset_root=str(sam_backend),
        text_models='/mnt/shared-storage-user/dongdaozhu/Anything2Fig/third_party/DrawAI/.local/drawai_runtime/models/paddlex/official_models',
        text_recognition_mode='staged',
        text_geometry_backend='glm',
        text_ocr_mode='geometry',
        text_ocr_template_validation='on',
        text_review_policy='reference_text_pipeline_high',
        text_crop_refine=True,
        text_ocr_max_side=1536,
        text_threshold=0.80,
        text_max_score_drop=0.05,
        arrow_reference=str(arrow_reference),
        arrow_delivery_method_reference=str(args.arrow_delivery.resolve()),
        text_source=str(text_source),
        source_project=str(project),
        maximum_stroke_width_pt=None,
    )
    save(run / 'shape/settings.json', settings)
    save(
        run / 'glm_profiles.json',
        {
            'shape': {
                'base_url': settings['glm_url'],
                'max_model_len': 262144,
                'max_tokens': settings['glm_max_tokens'],
                'reasoning_effort': 'high',
            },
            'arrow': {
                'base_url': arrow_config['base_url'],
                'max_tokens': arrow_config['max_tokens'],
                'thinking': arrow_config['thinking'],
                'reasoning_effort': arrow_config.get('reasoning_effort'),
                'reference_config': str(arrow_reference / 'config_point_geometry_mainline.json'),
            },
            'text': {
                'base_url': text_config['expected_boyue_base_url'],
                'global_max_tokens': text_config['global_max_tokens'],
                'reasoning_effort': text_config.get('reasoning_effort'),
                'stage_specific_effort': 'preserved, including local low overrides',
                'reference_config': str(text_source / 'config.json'),
            },
            'text_arrow_service_context_capacity': 262144,
        },
    )
    settings.update(
        workflow_scope='fresh_full',
        arrow_driver='frozen_point_geometry',
        fresh_arrow_root=str(arrow_run),
        requested=len(items),
        expected=len(items),
    )
    save(run / 'settings.json', settings)
    return settings


def configure_branch_runs(
    *,
    args: Any,
    arrow_config: Any,
    arrow_reference: Any,
    fresh_arrow_code: Any,
    items: Any,
    manifest: Any,
    project: Any,
    run: Any,
    sam_backend: Any,
    shape_only: Any,
    text_config: Any,
    text_source: Any,
) -> Tuple[Any, Dict[str, Any]]:
    """Set up the arrow, text and shape runs of a prepared job; return the external arrow run, if any, and the settings."""
    settings = configure_arrow_and_text_runs(
        args=args,
        arrow_config=arrow_config,
        arrow_reference=arrow_reference,
        items=items,
        project=project,
        run=run,
        sam_backend=sam_backend,
        text_config=text_config,
        text_source=text_source,
    )
    save(run / 'source_manifest.json', manifest)
    if not shape_only and fresh_arrow_code:
        # Only executable code/configuration is frozen from this reference.
        # Its localization, masks, geometry and PPT products are never inputs.
        from .fresh_arrow import prepare as prepare_fresh_arrow

        prepare_fresh_arrow(fresh_arrow_code, run / 'fresh_arrows', items)
        settings.update(
            workflow_scope='fresh_full',
            arrow_driver='frozen_geometry_first',
            fresh_arrow_root=str(run / 'fresh_arrows'),
            requested=len(items),
            expected=len(items),
        )
        save(run / 'settings.json', settings)
    external_arrows = getattr(args, 'arrow_products_run', None)
    if external_arrows:
        from .external_arrow_products import bind

        bound = bind(
            external_arrows,
            items,
            run / 'external_arrow_inputs.json',
            pending_ids=getattr(args, 'pending_arrow_ids', ()),
        )
        settings.update(
            arrow_driver='existing_products',
            fresh_arrow_root=bound['root'],
            external_arrow_inputs=str(run / 'external_arrow_inputs.json'),
            arrow_inference_enabled=False,
            expected=len(bound['records']),
        )
        save(run / 'settings.json', settings)
    return external_arrows, settings


def install_sam_backend(*, project: Any, run: Any, text_source: Any) -> Path:
    """Copy the arrow SAM backend into the run and return its folder."""
    sam_source = text_source.parent / 'arrow_sam_ckpt_20261015'
    sam_backend = run / 'backends/arrow_sam'
    sam_backend.mkdir()
    for name in ('server.py', 'engine.py', 'verify_assets.py'):
        shutil.copy2(sam_source / 'sam_service' / name, sam_backend / name)
    sam_config = read(sam_source / 'runs/full40_best_20261016_111338/config.json')
    sam_repo = project / 'deploy/sam/vendor/sam3'
    sam_config.update(
        training_run=str(project / 'deploy/sam'),
        sam_repository=str(sam_repo),
        dataset_manifest=str(project / 'deploy/sam/categories.json'),
        checkpoint_path=str(project / 'weights/sam3_best_epoch7/best.pt'),
    )
    for name, asset in sam_config['runtime_assets'].items():
        asset['path'] = str(sam_repo / name)
    for name in ('baseline_run', 'comparison_runs'):
        sam_config.pop(name, None)
    sam_config.update(host='127.0.0.1', port=18107)
    # The frozen model/runtime are input assets; no prior predictions or GLM
    # outputs are copied or consulted by any stage in this run.
    sam_manifest = sam_backend / 'dataset_manifest.json'
    shutil.copy2(sam_config['dataset_manifest'], sam_manifest)
    sam_config['dataset_manifest'] = str(sam_manifest)
    save(sam_backend / 'config.json', sam_config)
    return sam_backend


def prepare(project, args):
    if getattr(args, 'arrow_code_run', None) and getattr(args, 'arrow_products_run', None):
        raise ValueError('Fresh arrow code and existing arrow products are mutually exclusive')
    shape_only = getattr(args, 'shape_only', False)
    if shape_only and any(
        getattr(args, name, None) for name in ('arrow_code_run', 'arrow_products_run', 'arrow_implementation')
    ):
        raise ValueError('Shape-only preparation does not accept arrow inputs; compose them later.')
    implementation = getattr(args, 'arrow_implementation', None)
    bundled = project / 'third_party/arrow_geometry'
    if (
        not shape_only
        and not implementation
        and not getattr(args, 'arrow_code_run', None)
        and (bundled / 'source.json').is_file()
    ):
        implementation = bundled
    fresh_arrow_code = getattr(args, 'arrow_code_run', None)
    if not shape_only and implementation and not getattr(args, 'arrow_products_run', None) and not fresh_arrow_code:
        fresh_arrow_code = Path(implementation)
    run = args.run_dir.resolve()
    if run.exists():
        raise ValueError('Use a fresh integration run')
    import run_shapes

    run_shapes.prepare(
        SimpleNamespace(run_dir=run / 'shape', input_root=args.input_root, ids=args.ids, max_stroke_pt=None)
    )
    # The full compositor commits image representations after native recovery.
    # A registered crop is still a proposal during shape fitting and styling.
    shape_config = read(run / 'shape/pipeline_config.json')
    shape_config['image_ownership_stage'] = 'composition'
    save(run / 'shape/pipeline_config.json', shape_config)
    manifest = read(run / 'shape/source_manifest.json')
    items = manifest['images']
    text_source = args.text_source.resolve()
    arrow_reference = args.arrow_reference.resolve()
    code = run / 'code'
    code.mkdir()
    shutil.copy2(project / 'run_ppt.py', code / 'run_ppt.py')
    shutil.copytree(
        project / 'full_recovery', code / 'full_recovery', ignore=shutil.ignore_patterns('__pycache__', '*.pyc')
    )
    shutil.copy2(project / 'scripts/ppt_worker.py', code / 'ppt_worker.py')
    shutil.copy2(project / 'scripts/lo_guard.py', code / 'lo_guard.py')
    for name in (
        'test_full_composition.py',
        'test_full_api.py',
        'test_full_arrow_methods.py',
        'test_full_text_occlusion.py',
        'test_full_line_dedup.py',
        'test_full_text_product.py',
    ):
        shutil.copy2(project / 'tests' / name, code / name)
    shutil.copy2(project / 'tests/test_fresh_pipeline.py', code / 'test_full_fresh_pipeline.py')
    from .fonts import freeze

    freeze(project / '.runtime/text_font_bundle_20261021', run / 'backends/reference_fonts')
    text = run / 'backends/text'
    freeze_text(text_source, text)
    text_config = read(text / 'config.json')
    arrow = run / 'backends/arrow'
    arrow.mkdir(parents=True)
    from .arrow_backend import freeze as freeze_arrow

    arrow_config, frozen = freeze_arrow(project, arrow_reference, args.arrow_delivery.resolve(), arrow)
    sam_backend = install_sam_backend(project=project, run=run, text_source=text_source)
    external_arrows, settings = configure_branch_runs(
        args=args,
        arrow_config=arrow_config,
        arrow_reference=arrow_reference,
        fresh_arrow_code=fresh_arrow_code,
        items=items,
        manifest=manifest,
        project=project,
        run=run,
        sam_backend=sam_backend,
        shape_only=shape_only,
        text_config=text_config,
        text_source=text_source,
    )
    if not shape_only and implementation:
        from .arrow_implementation import freeze as freeze_implementation

        record = freeze_implementation(implementation, run / 'backends/arrow_implementation')
        settings['arrow_implementation_manifest'] = str(record)
        save(run / 'settings.json', settings)
    from .compose import COMPOSITION_PROTOCOL

    save(
        run / 'provenance.json',
        {
            'shape': 'latest integrated epoch18 + geometry guard + source-measured native styles',
            'text_source': str(text_source),
            'arrow_reference': str(arrow_reference),
            'arrow_method_source': read(arrow / 'METHOD_SOURCE.json'),
            'text_review_policy': settings['text_review_policy'],
            'composition_logic_changed': True,
            'composition_protocol': COMPOSITION_PROTOCOL,
            'text_background_policy': 'source_text_stroke_fill.3',
            'image_representation_ownership': 'composition_commit_after_native_style',
            'shape_text_contract': 'complete_supported_frames_then_source_grounded_text_fill',
            'native_cylinder_contract': 'shared_sample_top_face_and_bounded_can_with_source_safe_paint',
            'external_results_reused': bool(external_arrows),
            'arrow_reference_files': frozen,
            'only_reference_png_used': not bool(external_arrows),
            'shape_text_inference_from_original_png': True,
            'external_arrow_products': str(external_arrows) if external_arrows else None,
            'adaptation': 'Isolated processes; local GLM model/endpoint and thinking-template adapter; native OPC composition.',
            'scheduling': {
                'shape_cases': 2,
                'shape_requests': 12,
                'style_pixels': 2,
                'arrow_cases': arrow_config['case_workers'],
                'arrow_requests': arrow_config['api_concurrency'],
                'arrow_groups': arrow_config['task_workers'],
                'text_cases': 2,
                'text_requests_per_case': text_config['api_concurrency'],
                'native_renders_global': 2,
                'glm_replicas': 2,
                'glm_tp_per_replica': 4,
                'vllm_active_sequences_per_replica': 24,
            },
        },
    )
    identities = {}
    for directory in (code, run / 'backends'):
        for path in sorted(directory.rglob('*')):
            if path.is_file() and not path.is_symlink():
                identities[str(path.relative_to(run))] = sha(path)
    if (run / 'external_arrow_inputs.json').is_file():
        identities['external_arrow_inputs.json'] = sha(run / 'external_arrow_inputs.json')
    save(run / 'code_manifest.json', identities)
    for directory in ('jobs', 'services/logs', 'texts', 'cases', 'delivery', 'tests_tmp'):
        (run / directory).mkdir(parents=True, exist_ok=True)
    save(run / 'status.json', {'state': 'prepared', 'samples': len(items), 'local_glm': True})
    print(json.dumps({'run': str(run), 'samples': len(items), 'external_results_reused': bool(external_arrows)}))
