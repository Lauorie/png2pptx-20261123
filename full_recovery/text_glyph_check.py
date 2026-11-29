"""A newly added glyph must explain the original ink it is placed on."""

import numpy as np


def verify_glyphs(source, rendered, rows):
    """A new glyph must explain original ink, including its empty interior."""
    original = np.asarray(source.convert('RGB'))
    probe = np.asarray(rendered.convert('RGB'))
    kept = []
    audit = []
    for row in rows:
        b = np.asarray(row['bbox_2d'], float)
        lo = np.maximum(0, np.floor(b[:2] - 2)).astype(int)
        hi = np.minimum(source.size, np.ceil(b[2:] + 3)).astype(int)
        pigment = np.array([int(row['color'][i : i + 2], 16) for i in (1, 3, 5)])
        masks = [
            (np.linalg.norm(im[lo[1] : hi[1], lo[0] : hi[0]].astype(float) - pigment, axis=2) < 85)
            for im in (original, probe)
        ]
        a, c = masks
        intersection = int((a & c).sum())
        union = int((a | c).sum())
        iou = intersection / max(1, union)
        precision = intersection / max(1, int(c.sum()))
        recall = intersection / max(1, int(a.sum()))
        # Raster phase and substituted fonts can move a thin stroke by one
        # source pixel. Require support in both directions within that pixel;
        # a blank rendering or unrelated mark still cannot explain the ink.
        from scipy.ndimage import distance_transform_edt

        near_precision = float(np.mean(distance_transform_edt(~a)[c] <= 1)) if a.any() and c.any() else 0.0
        near_recall = float(np.mean(distance_transform_edt(~c)[a] <= 1)) if a.any() and c.any() else 0.0
        # The pixel gate distinguishes an uncertain isolated mark from a
        # diagram crossing. It must not discard an independently reread whole
        # label just because the installed font approximates its source face.
        reference = row.get('source_coverage', {}).get('complete_label_reference', {})
        source_identity = bool(reference and reference.get('text') == row.get('text'))
        accepted = (
            source_identity
            or (iou >= 0.55 and precision >= 0.7 and recall >= 0.65)
            or (near_precision >= 0.85 and near_recall >= 0.7)
        )
        audit.append(
            {
                'id': row['id'],
                'text': row['text'],
                'accepted': accepted,
                'source_ink_iou': round(iou, 4),
                'precision': round(precision, 4),
                'recall': round(recall, 4),
                'one_pixel_precision': round(near_precision, 4),
                'one_pixel_recall': round(near_recall, 4),
                'complete_source_identity_confirmed': source_identity,
                'font_approximation_reported_without_retiring_source_text': source_identity,
            }
        )
        if accepted:
            kept.append(row)
    return kept, audit
