"""Bind the steps of the styling run to the state of one figure."""

import functools
from .controller_steps import apply_style, fit_style_key, observed_order, render_style  # noqa: F401  older modules import them from here
from .controller_batch import style_batch, style_floor  # noqa: F401  older modules import them from here
from .controller_request import style_lookup, style_request  # noqa: F401  older modules import them from here


def bind_stage_steps(
    *,
    assets,
    calls,
    elapsed,
    evidence,
    excluded,
    fitter,
    floor,
    folder,
    geoms,
    image,
    lookup,
    options,
    pixel_slots,
    pool,
    progress,
    records,
    relations,
    render_slots,
    runtime,
    scene,
    source,
    styles,
    supports,
    table,
):
    request = functools.partial(
        style_request,
        assets=assets,
        evidence=evidence,
        excluded=excluded,
        fitter=fitter,
        folder=folder,
        geoms=geoms,
        image=image,
        options=options,
        pixel_slots=pixel_slots,
        relations=relations,
        runtime=runtime,
        source=source,
        styles=styles,
        supports=supports,
        table=table,
    )

    batch = functools.partial(style_batch, calls=calls, pool=pool, progress=progress, records=records, request=request)

    confirmed_patterns = {}
    visual_pattern_feedback = {}
    source_patterns = {}

    fit_key = functools.partial(
        fit_style_key,
        confirmed_patterns=confirmed_patterns,
        evidence=evidence,
        excluded=excluded,
        fitter=fitter,
        lookup=lookup,
        pixel_slots=pixel_slots,
        source_patterns=source_patterns,
        styles=styles,
        visual_pattern_feedback=visual_pattern_feedback,
    )

    apply = functools.partial(
        apply_style,
        excluded=excluded,
        fit_key=fit_key,
        fitter=fitter,
        floor=floor,
        geoms=geoms,
        lookup=lookup,
        pixel_slots=pixel_slots,
        records=records,
        relations=relations,
        scene=scene,
        source_patterns=source_patterns,
        styles=styles,
        table=table,
    )

    snapshots = []

    render = functools.partial(
        render_style,
        elapsed=elapsed,
        folder=folder,
        geoms=geoms,
        image=image,
        options=options,
        records=records,
        relations=relations,
        render_slots=render_slots,
        scene=scene,
        snapshots=snapshots,
        source=source,
        styles=styles,
        table=table,
    )
    return apply, batch, confirmed_patterns, fit_key, render, snapshots, visual_pattern_feedback
