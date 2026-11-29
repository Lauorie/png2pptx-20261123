"""Nominate complete labels that repeat elsewhere in the figure but were read only once."""

from typing import Any, List, Optional

import cv2
import numpy as np


def repeated_labels(rgb: np.ndarray, rows: List[Any], known: np.ndarray, rendered: Optional[np.ndarray]) -> List[Any]:
    """Nominate complete repeated labels, including ink touching a node frame."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    seen = set()
    result = []
    for row in rows:
        text = row.get('text', '').strip()
        if (
            not 2 <= len(text) <= 8
            or not text.isalnum()
            or row.get('kind', 'text') != 'text'
            or any(r.get('script', 'normal') != 'normal' for r in row.get('runs', []))
        ):
            continue
        identity = (text, row.get('rotation_deg', 0), row.get('font'), row.get('bold'), row.get('italic'))
        if identity in seen:
            continue
        seen.add(identity)
        bounds = np.asarray(row['bbox_2d'], float)
        lo = np.maximum(0, np.floor(bounds[:2])).astype(int)
        hi = np.minimum([width, height], np.ceil(bounds[2:] + 1)).astype(int)
        kernel = rgb[lo[1] : hi[1], lo[0] : hi[0]]
        h, w = kernel.shape[:2]
        if min(h, w) < 3 or h >= height or w >= width:
            continue
        border = np.concatenate([kernel[0], kernel[-1], kernel[:, 0], kernel[:, -1]])
        background = np.median(border, axis=0)
        contrast = np.linalg.norm(kernel.astype(float) - background, axis=2)
        if contrast.max() < 8:
            continue
        foreground = contrast > 0.5 * contrast.max()
        if foreground.sum() < 5:
            continue
        score = cv2.matchTemplate(gray, cv2.cvtColor(kernel, cv2.COLOR_RGB2GRAY), cv2.TM_CCOEFF_NORMED)
        ys, xs = np.nonzero((score >= 0.90) & (score >= cv2.dilate(score, np.ones((3, 3), 'uint8'))))
        peaks = sorted(zip(ys, xs), key=lambda p: -float(score[p]))
        for y, x in peaks:
            if np.mean(known[y : y + h, x : x + w][foreground]) > 0.25:
                continue
            b = [int(x), int(y), int(x + w - 1), int(y + h - 1)]
            if any(
                max(0, min(b[2], r['bbox_2d'][2]) - max(b[0], r['bbox_2d'][0]) + 1)
                * max(0, min(b[3], r['bbox_2d'][3]) - max(b[1], r['bbox_2d'][1]) + 1)
                > 0.5 * w * h
                for r in result
            ):
                continue
            pigment = np.median(rgb[y : y + h, x : x + w][foreground], axis=0)
            coverage = 0.0
            if rendered is not None:
                x0, y0 = max(0, x - 2), max(0, y - 2)
                x1, y1 = min(width, x + w + 2), min(height, y + h + 2)
                match = (np.linalg.norm(rendered[y0:y1, x0:x1].astype(float) - pigment, axis=2) < 45).astype('uint8')
                covered = cv2.dilate(match, np.ones((5, 5), 'uint8')) > 0
                coverage = float(np.mean(covered[y - y0 : y - y0 + h, x - x0 : x - x0 + w][foreground]))
                if coverage >= 0.65:
                    continue
            result.append(
                {
                    'bbox_2d': b,
                    'ink_pixels': int(foreground.sum()),
                    'native_coverage': coverage,
                    'color': '#' + ''.join('%02X' % round(v) for v in pigment),
                    'complete_label_reference': {
                        'source_text_id': row['id'],
                        'text': text,
                        'source_bbox_2d': row['bbox_2d'],
                        'rotation_deg': row.get('rotation_deg', 0),
                        'source_pattern_similarity': round(float(score[y, x]), 4),
                    },
                }
            )
    result.sort(key=lambda r: (-r['complete_label_reference']['source_pattern_similarity'], r['bbox_2d']))
    return result
