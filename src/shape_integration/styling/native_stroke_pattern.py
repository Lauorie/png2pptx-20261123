"""Tell a solid stroke from a dashed or dotted one along its length."""

import numpy as np
from . import lines
from .native_stroke_profiles import fit_profiles, profile_alpha, sample, side_backgrounds  # noqa: F401  older modules import them from here


def classify_pattern(rgb, offsets, stroke, rows, centre=0.0, width=2.0, mask=None, known=None):
    alpha, valid, _ = profile_alpha(rgb, offsets, stroke)
    # Real CLEAN gaps determine the pattern. A missing SAM component is not a gap.
    # Sample the observed band, not a fixed corridor around a biased fitted
    # contour. Geometry stays fixed; only the measurement coordinates move.
    band = (np.abs(offsets) <= 3.0) | (np.abs(offsets - centre) <= max(0.5, min(1.5, width / 2)))
    if not band.any():
        band[np.argmin(abs(offsets - centre))] = True
    signal = alpha[:, band].max(axis=1)
    # As in the reference stroke-to-mask fitter, compare the source ink with
    # the associated thin mask band. A filled silhouette is not a stroke band;
    # absent masks cannot manufacture empty gaps. Contradictory ink is unknown.
    localized = np.zeros(len(signal), bool)
    conflict = np.zeros(len(signal), bool)
    mask_on = np.zeros(len(signal), bool)
    mask_usable = np.zeros(len(signal), bool)
    if mask is not None and known is not None:
        mask_usable = known[:, band].any(1) & ~(np.asarray(mask)[:, band] > 0.5).any(1)
        for i, m in enumerate(np.asarray(mask) > 0.5):
            spans = [
                (a, b)
                for a, b in lines.runs(m & known[i])
                if a > 0
                and b < len(offsets)
                and (offsets[b - 1] - offsets[a]) <= max(3.0, 2.5 * width)
                and abs((offsets[a] + offsets[b - 1]) / 2 - centre) <= max(1.5, width)
            ]
            if not spans:
                continue
            a, b = min(spans, key=lambda ab: abs((offsets[ab[0]] + offsets[ab[1] - 1]) / 2 - centre))
            own = (offsets >= offsets[a] - 0.75) & (offsets <= offsets[b - 1] + 0.75) & band
            if not own.any():
                continue
            mask_on[i] = True
            mask_usable[i] = True
            matched = float(alpha[i, own].max())
            localized[i] = matched >= 0.08
            conflict[i] = signal[i] >= 0.08 and matched < 0.25 * signal[i]
            if not conflict[i]:
                signal[i] = matched
    level = float(np.quantile(signal, 0.9)) if len(signal) else 0.0
    if level < 0.08:
        return {'dash': 'solid', 'dash_reliable': False, 'dash_reason': 'weak_colour_signal'}
    on_all, gaps_all, painted, total = [], [], 0, 0
    # A different colour beside the shaft is not an occluder of its centre.
    # Testing the whole corridor erased real gaps near coloured annotations.
    core = abs(offsets - centre) <= max(0.5, min(1.5, width / 2))
    if not core.any():
        core[np.argmin(abs(offsets - centre))] = True
    foreign = ((~valid[:, core]).mean(axis=1) > 0.5) & (signal < 0.5 * level) | conflict
    for row in rows:
        ids = row['indices']
        usable = ~row['corner'] & ~foreign[ids]
        on = signal[ids] >= 0.5 * level
        step = row['step']
        for a, b in lines.runs(usable):
            marks, gaps = lines.pattern(on[a:b], step)
            on_all.extend(marks)
            gaps_all.extend(gaps)
            painted += int(on[a:b].sum())
            total += b - a
    result = {
        'on_lengths': on_all,
        'gap_lengths': gaps_all,
        'coverage': painted / max(total, 1),
        'signal_peak': round(level, 3),
        'pattern_sam_matched_samples': int(localized.sum()),
        'pattern_sam_rgb_conflicts': int(conflict.sum()),
        'pattern_foreign_samples': int(foreign.sum()),
    }
    # A mask can propose a periodic template when RGB run boundaries were
    # split by unrelated side colours. Match that template against CLEAN:
    # both its painted marks AND its empty gaps need independent RGB support.
    # Mask holes in a continuous source stroke therefore cannot create dashes.
    if localized.sum() >= 12:
        marks = []
        gaps = []
        valid_ids = []
        painted = total = 0
        for row in rows:
            ids = row['indices']
            usable = ~row['corner'] & mask_usable[ids] & ~conflict[ids]
            for a, b in lines.runs(usable):
                selected = ids[a:b]
                o, g = lines.pattern(mask_on[selected], row['step'])
                marks += o
                gaps += g
                painted += int(mask_on[selected].sum())
                total += b - a
                valid_ids.extend(selected.tolist())
        coverage = painted / max(1, total)
        proposed = lines.classify(marks, gaps, coverage, coverage, width)
        ids = np.asarray(valid_ids, int)
        matched = ids[mask_on[ids]]
        empty = ids[~mask_on[ids] & (valid[ids][:, core].mean(1) >= 0.5)]
        if proposed.get('dash_reliable') and proposed['dash'] != 'solid' and len(empty) >= 12 and len(matched) >= 12:
            on_agreement = float(np.mean(signal[matched] >= 0.5 * level))
            gap_agreement = float(np.mean(signal[empty] < 0.5 * level))
            result['sam_template_rgb_agreement'] = {'marks': round(on_agreement, 4), 'gaps': round(gap_agreement, 4)}
            if min(on_agreement, gap_agreement) >= 0.8:
                result['sam_pattern_candidate'] = proposed
    return result
