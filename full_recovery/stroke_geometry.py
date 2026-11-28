"""Path commands as polylines, and how far points lie from them.

Shared by every module that compares recovered strokes; it depends only on numpy.
"""

from typing import Any, Dict, List, Sequence

import numpy as np


def strokes(commands: Sequence[Sequence[Any]], samples: int = 24) -> List[np.ndarray]:
    """Turn path commands into polylines, one per subpath.

    Args:
        commands: Rows of ``['M', x, y]``, ``['L', x, y]``, ``['C', x1, y1, x2, y2, x, y]`` and ``['Z']``.
        samples: Points taken along each curve, counting its start.

    Returns:
        One array of points per subpath that has at least two points.
    """
    out = []
    current = []
    position = None
    start = None
    for c in commands:
        if c[0] == 'M':
            if len(current) > 1:
                out.append(np.asarray(current, float))
            position = np.asarray(c[1:3], float)
            start = position.copy()
            current = [position]
        elif c[0] == 'L':
            position = np.asarray(c[1:3], float)
            current.append(position)
        elif c[0] == 'C' and position is not None:
            p = np.array([position, c[1:3], c[3:5], c[5:7]], float)
            for t in np.linspace(0, 1, samples)[1:]:
                current.append(
                    (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t * t * p[2] + t**3 * p[3]
                )
            position = p[-1]
        elif c[0] == 'Z' and start is not None:
            current.append(start)
    if len(current) > 1:
        out.append(np.asarray(current, float))
    return out


def distances(points: np.ndarray, lines: Sequence[np.ndarray]) -> np.ndarray:
    """Distance from each point to the nearest point on any of the polylines.

    Returns:
        One distance per point; infinity when there is no segment at all.
    """
    segments = [(p[:-1], p[1:]) for p in lines if len(p) > 1]
    if not segments:
        return np.full(len(points), np.inf)
    a = np.concatenate([v[0] for v in segments])
    b = np.concatenate([v[1] for v in segments])
    v = b - a
    delta = points[:, None] - a
    den = np.maximum((v * v).sum(1), 1e-12)
    t = np.clip((delta * v).sum(2) / den, 0, 1)
    return np.linalg.norm(delta - t[..., None] * v, axis=2).min(1)


def resample(lines: List[Any], count: int = 80) -> np.ndarray:
    out = []
    for p in lines:
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        keep = np.r_[True, np.diff(length) > 1e-8]
        p, length = p[keep], length[keep]
        if len(p) < 2:
            continue
        t = np.linspace(0, length[-1], count)
        out.append(np.c_[np.interp(t, length, p[:, 0]), np.interp(t, length, p[:, 1])])
    return np.concatenate(out) if out else np.empty((0, 2))


def arrow_strokes(row: Dict[str, Any]) -> List[Any]:
    if row.get('beziers'):
        commands = [['M', *row['beziers'][0][0]]]
        commands.extend(['C', *np.asarray(c[1:]).reshape(-1)] for c in row['beziers'])
        return strokes(commands)
    return [np.array([row['start'], *row.get('via', []), row['end']], float)]
