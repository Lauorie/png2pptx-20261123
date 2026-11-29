"""Run the frozen staged text backend with local transport and native adapters.

Future backend freezes record the source occurrence recovery policy separately
in source_provenance.json; active and historical freezes stay unchanged.
"""

from typing import Any, Dict, List, Optional, Tuple

import argparse
import os
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from full_recovery.text_stage_paint import composition_rows, paint_text_on_base  # noqa: E402,F401  the path above must be set first
from full_recovery.text_stage_repairs import refit_formula_text, repair_text_occurrences  # noqa: E402


def load_backend(root):
    sys.path[:0] = [str(root / '.deps'), str(root / 'src'), str(root / 'vendor'), str(root)]
    from full_recovery.text_breaks import install

    install()
    from shape_integration import common
    from full_recovery.request_reuse import install as install_request_reuse

    install_request_reuse(common)
    original = common.ExperimentDetectorClient

    class LocalDetector(original):
        def request_parameters(self) -> Dict[str, Any]:
            parameters = super().request_parameters()
            parameters.pop('thinking', None)
            effort = os.environ.get('PPT_FORCE_REASONING_EFFORT') or parameters.pop('reasoning_effort', None)
            parameters.pop('reasoning_effort', None)
            parameters.setdefault('chat_template_kwargs', {})['clear_thinking'] = True
            if effort is not None:
                parameters['chat_template_kwargs']['reasoning_effort'] = effort
            return parameters

    common.ExperimentDetectorClient = LocalDetector
    # Keep the reference's original-source attribute prompt and validator.
    # Replacing them with an A/B/C orientation board made rotated words look
    # like stacked text, shrinking native type to fit a tall unrotated frame.
    from full_recovery.text_inventory import install as install_inventory_review

    install_inventory_review()
    # Some models drop the "text" key of a run; restore it instead of failing the image.
    from full_recovery.text_json_repair import install as install_json_repair

    install_json_repair()
    # The audit regions and crop groups do not depend on each other: ask them together.
    from full_recovery.text_parallel import install as install_parallel_requests

    install_parallel_requests()
    from full_recovery.source_text_attributes import install as install_source_attributes

    install_source_attributes()
    from full_recovery.text_spacing import install as install_text_spacing

    install_text_spacing()
    from full_recovery.text_angle_transport import install as install_angle_transport

    install_angle_transport()
    # Bold is judged against the rest of the figure; a magnified crop cannot overrule it.
    from full_recovery.text_weight import install as install_text_weight

    install_text_weight()
    from full_recovery.formula_text import install as install_formula_text

    install_formula_text()
    # LO's disposable DOCX preview interprets a literal <n> superscript as an
    # incomplete comparison. Quote these glyphs only in the preview tree; native
    # PowerPoint OMML remains unchanged, like the existing '='/'*' compatibility.
    from shape_integration.texts import equations
    import re

    word_math = equations.word_math

    def compatible_word_math(*args, **kwargs):
        tree = word_math(*args, **kwargs)
        for script in tree.findall('.//m:sup', equations.NS):
            value = ''.join(script.xpath('.//m:t/text()', namespaces=equations.NS)).strip()
            if re.fullmatch(r'<[^<>]+>', value):
                for run in script.findall('.//m:r', equations.NS):
                    t = run.find('m:t', equations.NS)
                    if t is not None and t.text in ('<', '>'):
                        prop = run.find('m:rPr', equations.NS)
                        if prop is None:
                            prop = equations.element(equations.OMML_NS, 'rPr')
                            run.insert(0, prop)
                        if prop.find('m:nor', equations.NS) is None:
                            prop.append(equations.element(equations.OMML_NS, 'nor'))
        return tree

    equations.word_math = compatible_word_math
    from shape_integration.texts import equation_recovery
    from full_recovery.math_alphabets import preview_row

    runs_preview = equation_recovery.runs_preview

    def portable_runs_preview(row, folder):
        preview, changes = preview_row(row)
        result = runs_preview(preview, folder)
        if changes:
            result['math_alphabet_fallback'] = changes
        return result

    equation_recovery.runs_preview = portable_runs_preview
    from shape_integration.texts import export
    from full_recovery.text_bounds import normalize_native_text_frames

    original_write = export.write

    def write_native_frames(
        rows: List[Any], size: List[Any], path: Path, base: Optional[Path] = None
    ) -> Dict[str, Any]:
        result = original_write(rows, size, path, base)
        result['native_frame_normalizations'] = normalize_native_text_frames(path, size, texts=rows)
        return result

    export.write = write_native_frames
    return common


def parse_arguments() -> Tuple[argparse.Namespace, argparse.ArgumentParser, List[str]]:
    """The command line of the text stage: the parsed options, the parser, and what is passed on to the backend."""
    p = argparse.ArgumentParser()
    p.add_argument('--backend', type=Path, required=True)
    p.add_argument('--render-pptx', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--paint-on-base', type=Path)
    p.add_argument('--text-scene', type=Path)
    p.add_argument('--source-image', type=Path)
    p.add_argument('--ownership-plan', type=Path)
    p.add_argument('--shape-scene', type=Path)
    p.add_argument('--shape-styles', type=Path)
    p.add_argument('--arrow-scene', type=Path)
    p.add_argument(
        '--reuse-output-root', type=Path, help='Run directory whose request folders mirror the reference runs'
    )
    p.add_argument(
        '--reuse-request-root',
        type=Path,
        action='append',
        default=[],
        help='Finished run whose identical requests are answered from its replies',
    )
    p.add_argument('--refit-formulas', action='store_true')
    p.add_argument('--repair-formula-text', action='store_true')
    p.add_argument('--repair-text-occurrences', action='store_true')
    p.add_argument('--size', nargs=2, type=int)
    p.add_argument('--test', action='store_true')
    args, rest = p.parse_known_args()
    return args, p, rest


def main() -> None:
    """Run the one step of the text stage the command line asks for."""
    args, p, rest = parse_arguments()
    root = args.backend.resolve()
    load_backend(root)
    if args.repair_text_occurrences:
        return repair_text_occurrences(args=args, p=p, root=root)
    if args.refit_formulas or args.repair_formula_text:
        return refit_formula_text(args=args, p=p, root=root)
    if args.test:
        import pytest

        raise SystemExit(
            pytest.main(
                [str(root / 'tests'), '-q', '--disable-warnings', '--basetemp', str(root.parents[1] / 'tests_tmp/text')]
            )
        )
    if args.render_pptx:
        from shape_integration.texts.equations import render_preview

        render_preview(args.render_pptx, args.output / 'render', args.size, 180)
        return
    if args.paint_on_base:
        return paint_text_on_base(args=args, p=p, root=root)
    os.environ['PPT_LOCAL_GLM'] = '1'
    # Non-secret sentinel for the reference CLI's API guards. Authentication
    # is disabled on the frozen local endpoint.
    os.environ.setdefault('OpenAI_API', 'local-glm-without-auth')
    # The copied CLI accepts an unauthenticated local endpoint explicitly.
    # Its recognition, geometry, equation and OCR code is otherwise unchanged.
    if args.output is None:
        p.error('--output is required for text recovery')
    sys.argv = [str(root / 'run_global_ocr_review.py'), *rest, '--output', str(args.output)]
    runpy.run_path(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
