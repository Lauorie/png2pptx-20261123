"""Run or reuse the fit of one revision and enter what was observed in the history."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PIL import Image
from ..common import read, save
from .local import observe_and_fit


def observe_revision(
    *,
    evidence: Any,
    folder: Path,
    history: List[Dict[str, Any]],
    job: Dict[str, Any],
    namespace: str,
    observer: Any,
    options: Dict[str, Any],
    review_seed: bool,
    revision: int,
    seed: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], bool, Dict[str, Any]]:
    reused = revision == 0 and seed is not None and seed['fit_reused']
    status = (
        read(folder / 'status.json')
        if reused
        else observe_and_fit(
            job,
            folder,
            observer,
            namespace=namespace + f'/revision_{revision:02d}',
            max_tokens=options['max_tokens'],
        )
    )
    if reused and not review_seed and options.get('source_frame_refinement', True):
        from .frame_edges import refine
        from .adapter import transform_fit

        fitted = read(folder / 'fit_local.json')
        with Image.open(folder / 'clean.png') as clean:
            measured = refine(fitted, job, clean, evidence)
            from .rounded_corners import refine as refine_radius

            radii = refine_radius(fitted, job, clean.convert('RGB'), evidence)
        save(folder / 'frame_edge_refinement.json', measured)
        save(folder / 'radius_refinement.json', radii)
        if any(row['applied'] for row in measured + radii):
            save(folder / 'fit_local.json', fitted)
            save(folder / 'fit_original.json', transform_fit(fitted))
            status['source_refined_from_seed'] = True
            save(folder / 'status.json', status)
    entry = {'revision': revision, 'directory': folder.name, 'observation': status}
    if reused:
        entry['observation_reused_from'] = seed['path']
    history.append(entry)
    return entry, reused, status
