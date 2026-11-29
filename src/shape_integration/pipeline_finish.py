"""Checkpoint a case and run its styling."""

from typing import Any, Dict
import threading
from pathlib import Path
from .pipeline_report import append_styling, audit, case_report, report  # noqa: F401  older modules import them from here


def finish_case(
    *,
    checkpoint: Any,
    config: Any,
    fit_pool: Any,
    folder: Path,
    item: Dict[str, Any],
    prepare_only: bool,
    runtime: Any,
    state: Any,
    style_pixel_slots: Any,
    style_render_slots: Any,
    workspace: Any,
) -> Any:
    """Checkpoint the case, run styling when it is enabled and return the summary."""
    scene, summary = checkpoint(state)
    if config.get('styling_enabled') and not prepare_only:
        summary = append_styling(
            workspace,
            folder,
            item,
            scene,
            summary,
            runtime,
            config,
            fit_pool,
            style_render_slots or threading.BoundedSemaphore(1),
            style_pixel_slots,
        )
    if config.get('arrows_enabled') and not prepare_only:
        from .arrows.runner import append

        summary = append(
            workspace,
            folder,
            item,
            summary,
            runtime,
            config,
            fit_pool,
            style_render_slots or threading.BoundedSemaphore(1),
        )
    if config.get('image_export_enabled') and not prepare_only:
        from .composition import append as append_images

        summary = append_images(
            workspace, folder, item, summary, config, style_render_slots or threading.BoundedSemaphore(1)
        )
    if config.get('texts_enabled') and not prepare_only:
        from .texts.runner import append as append_texts

        summary = append_texts(
            workspace,
            folder,
            item,
            summary,
            runtime,
            config,
            fit_pool,
            style_render_slots or threading.BoundedSemaphore(1),
        )
    return summary
