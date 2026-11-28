"""Send the units of one stage to the model together and file the replies in the records."""

from concurrent.futures import as_completed


def style_batch(units, mode, revision, snapshot=None, feedback=None, *, calls, pool, progress, records, request):
    futures = {pool.submit(request, u, mode, revision, snapshot, feedback): u for u in units}
    calls[mode] += len(futures)
    done = 0
    results = {}
    for future in as_completed(futures):
        unit = futures[future]
        try:
            results[unit['id']] = future.result()
        except Exception as exc:
            results[unit['id']] = {k: {'value': None, 'error': str(exc)} for k in unit['keys']}
        for key, result in results[unit['id']].items():
            records[key]['history'].append({'stage': mode, 'revision': revision, **result})
        done += 1
        progress(mode + '_' + revision, done, len(futures))
    return results


def style_floor(keys, stage, *, options, records, styles):
    minimum = options['minimum_stroke_width_px']
    applied = {}
    for key in keys:
        style = styles[key]
        if style['stroke'] is not None and style['width_px'] < minimum:
            styles[key] = {**style, 'width_px': minimum}
            applied[key] = {'before_width_px': style['width_px'], 'after_width_px': minimum}
            records[key]['history'].append({'stage': 'minimum_stroke_width', 'revision': stage, **applied[key]})
    return applied
