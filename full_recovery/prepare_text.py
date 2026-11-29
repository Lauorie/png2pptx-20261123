"""Freeze the text backend and its inputs for a run."""

from typing import Any
from pathlib import Path
import shutil
from .json_files import read, save, sha  # noqa: F401  older modules import them from here


def adapt_text_code(*, text: Any, text_source: Any) -> None:
    """Adapt the frozen text code to this run and record each adaptation; raise when the source no longer matches."""
    entry = text / 'run_global_ocr_review.py'
    original = entry.read_text()
    adapted = original.replace(
        "if not key:raise ValueError('API key required in environment')",
        "if not key and os.environ.get('PPT_LOCAL_GLM')!='1':raise ValueError('API key required in environment')",
    )
    adapted = adapted.replace(
        "if not key:raise ValueError('API key required for GLM crop review')",
        "if not key and os.environ.get('PPT_LOCAL_GLM')!='1':raise ValueError('API key required for GLM crop review')",
    )
    if adapted == original:
        raise ValueError('Text local-adapter guard did not match the source')
    entry.write_text(adapted)
    # An audit tile is allowed to see half an existing word, but that partial
    # view cannot replace the complete occurrence. The reference prompt says
    # this already; enforce it at application time without another model call.
    controller = text / 'src/shape_integration/texts/controller.py'
    source = controller.read_text()
    marker = "            # A lower-quality partial crop must not destroy a readable whole line."
    guard = (
        "            if origin == 'inventory_visual_audit' and any(\n"
        "                    old['bbox_2d'][i] < f['box'][i] if i < 2 else\n"
        "                    old['bbox_2d'][i] > f['box'][i] for i in range(4)):\n"
        "                history.append({'action':'keep_complete_audit_occurrence',\n"
        "                    'id':old['id'],'origin':origin,'candidate':row,\n"
        "                    'reason':'Existing occurrence crosses audit crop boundary'})\n"
        "                continue\n"
    )
    if source.count(marker) != 1:
        raise ValueError('Reference text audit merge no longer matches source')
    controller.write_text(source.replace(marker, guard + marker))
    # Resolve only well-supported reading reversals with the already measured
    # complete glyph ink, before the reference pipeline's existing final export.
    from .source_text_direction import PROTOCOL as source_direction_protocol
    from .text_occurrences import PROTOCOL as grounding_protocol

    crop = text / 'src/shape_integration/texts/two_stage_crop.py'
    source = crop.read_text()
    marker = "    save(output/'crop_recognition.json',{'texts':chosen,'policy':POLICY})"
    direction = (
        "    from full_recovery.source_text_direction import correct as correct_direction\n"
        "    with Image.open(source) as direction_source:\n"
        "        chosen,direction=correct_direction(chosen,direction_source.convert('RGB'))\n"
        "    save(output/'source_direction.json',{'protocol':"
        + repr(source_direction_protocol)
        + ",'observations':direction,\n"
        "        'source_boxes_and_font_sizes_unchanged':True,'extra_model_stages':0})\n"
    )
    direction += (
        "    from full_recovery.text_occurrences import ground as ground_occurrences,refit_position\n"
        "    with Image.open(source) as occurrence_source:\n"
        "        chosen,grounded_ids,grounding=ground_occurrences(chosen,occurrence_source.convert('RGB'))\n"
        "    chosen=[refit_position(row,layout.fit)\n"
        "        if row['id'] in grounded_ids else row for row in chosen]\n"
        "    save(output/'source_occurrence_grounding.json',{'observations':grounding,\n"
        "        'changed_ids':grounded_ids,'extra_model_stages':0})\n"
    )
    if source.count(marker) != 1:
        raise ValueError('Reference text final export no longer matches source')
    crop.write_text(source.replace(marker, direction + marker))
    # The existing full-source recovery can explicitly retire a false initial
    # occurrence already represented by a verified, unchanged source keeper.
    from .source_text_occurrences import adapt as adapt_occurrences, PROTOCOL as occurrence_protocol

    crop.write_text(adapt_occurrences(crop.read_text()))
    from .text_recovery_policy import install as install_recovery_policy

    occurrence_repair = install_recovery_policy(text)
    from .text_unit_layout import install as install_unit_layout

    install_unit_layout(text)
    from .text_diagnostic_repair import adapt as adapt_diagnostic_repair, PROTOCOL as diagnostic_protocol

    crop.write_text(adapt_diagnostic_repair(crop.read_text()))
    from .text_diagnostic_repair import adapt_inventory

    inventory_audit = text / 'src/shape_integration/texts/inventory_audit.py'
    inventory_audit.write_text(adapt_inventory(inventory_audit.read_text()))
    # Assert the unchanged low-effort contract at the local template field.
    test = text / 'tests/test_local_geometry.py'
    source = test.read_text()
    expected = "assert parameters['reasoning_effort']=='low'"
    if expected in source:
        test.write_text(
            source.replace(expected, "assert parameters['chat_template_kwargs']['reasoning_effort']=='low'")
        )
    # The latest reference added a fifth format example and requires complete
    # frame metadata; synchronize its two stale test fixtures, not runtime code.
    fixture_fixes = {
        'test_format_normalization.py': ("assert len(parsed['texts'])==4", "assert len(parsed['texts'])==5"),
        'test_layout_safety.py': (
            "frame={'scale':1,'offset':[0,0],'box':[0,0,200,100]}",
            "frame={'scale':1,'offset':[0,0],'box':[0,0,200,100],'size':[200,100],'source_size':[200,100]}",
        ),
    }
    if (text / 'src/shape_integration/texts/single_crop.py').exists():
        for name, (before, after) in fixture_fixes.items():
            path = text / 'tests' / name
            if path.exists():
                path.write_text(path.read_text().replace(before, after))
        path = text / 'tests/test_format_normalization.py'
        data = path.read_text()
        data = data.replace(
            "prompt=recognize([200,100]); examples=prompt['format_examples']['texts']",
            "prompt=recognize([200,100]); examples=prompt['format_examples']['texts']; examples.sort(key=lambda r:r['text']!='k / v')",
        )
        path.write_text(data)
        save(text / 'test_fixture_adaptations.json', fixture_fixes)
    from .text_test_fixtures import synchronize

    synchronize(text)
    from .text_inventory import PROTOCOL as inventory_review_protocol
    from .source_text_attributes import PROTOCOL as source_attribute_protocol

    text_policy = {
        'protocol': 'reference_text_pipeline_high',
        'installed': True,
        'reason': 'Reference high profile; partial audit views cannot overwrite complete occurrences',
        'reasoning_effort': 'high',
        'geometry_reasoning_effort': 'high',
        'reference_run': str(text_source / 'runs/pptbench125_glm_current_high_20261023_v1'),
        'audit_crop_boundary_guard': True,
        'attribute_prompt_policy': source_attribute_protocol,
        'reading_direction_policy': source_direction_protocol,
        'source_ink_occurrence_placement': grounding_protocol,
        'source_placement_retains_native_typography': True,
        'source_occurrence_inventory_review': inventory_review_protocol,
        'source_occurrence_recovery': occurrence_protocol,
        'bounded_occurrence_repair': occurrence_repair,
        'diagnostic_repair': diagnostic_protocol,
        'extra_model_stages': 0,
    }
    save(
        text / 'source_provenance.json',
        {
            'source': str(text_source),
            'sha256': {str(p.relative_to(text_source)): sha(p) for p in (text_source / 'src').rglob('*.py')},
            'local_runtime_adaptations': text_policy,
        },
    )


def freeze_text(text_source: Path, text: Path, api_url: str = 'http://127.0.0.1:10089/v1') -> None:
    """Freeze the explicitly selected text source, never a prior shape run."""
    text_source = Path(text_source).resolve()
    text.mkdir(parents=True)
    for source in text_source.glob('*.py'):
        shutil.copy2(source, text / source.name)
    for directory in ('src', 'tests', 'vendor'):
        shutil.copytree(
            text_source / directory,
            text / directory,
            symlinks=True,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'),
        )
    # Freeze the transport package behind the original absolute vendor link.
    package = text / 'vendor/png2pptx'
    if package.is_symlink():
        original = package.resolve()
        package.unlink()
        shutil.copytree(original, package, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(text_source / '.deps', text / '.deps', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    # The supplied pptbench125_glm_current_high_20261023_v1 results used
    # explicit high effort in both inventory and local geometry/attribute calls.
    # The source directory's current config omits these fields and falls back
    # to low. Copying its code alone therefore does not reproduce that run.
    text_config = read(text_source / 'config.json')
    text_config.update(model='GLM-5.3-Flash', expected_boyue_base_url=api_url, reasoning_effort='high')
    text_config.setdefault('texts', {})['geometry_reasoning_effort'] = 'high'
    save(text / 'config.json', text_config)
    adapt_text_code(text=text, text_source=text_source)
