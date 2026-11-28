"""Style a figure from the semantic styles of an earlier run instead of asking again."""


def seeded_case(
    *,
    assets,
    folder,
    line_evidence,
    options,
    pixel_slots,
    pool,
    progress,
    render_slots,
    rules_only,
    runtime,
    scene,
    selected_objects,
    source,
):
    from .repair import run_case as repair_case

    return repair_case(
        scene,
        source,
        folder,
        runtime,
        options,
        pool,
        render_slots,
        assets=assets,
        selected_objects=selected_objects,
        rules_only=rules_only,
        pixel_slots=pixel_slots,
        progress=progress,
        line_evidence=line_evidence,
    )
