import numpy as np
from scipy.spatial import cKDTree


INDUSTRIAL_MARK_COLORS_RGB255 = np.array(
    [
        [255, 255, 255],
        [255, 255, 0],
        [0, 0, 255],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 0],
    ],
    dtype=np.float32,
)


def _local_background_rgb(xyz, rgb01, labels, radius):
    trace_mask = labels == 1
    bg_mask = labels == 0
    if not np.any(trace_mask) or not np.any(bg_mask):
        return np.array([0.5, 0.5, 0.5], dtype=np.float32)

    trace_xyz = xyz[trace_mask]
    bg_xyz = xyz[bg_mask]
    bg_rgb = rgb01[bg_mask]
    tree_bg = cKDTree(bg_xyz)
    neighbors = tree_bg.query_ball_point(trace_xyz, r=float(radius))
    if len(neighbors) == 0:
        return np.median(bg_rgb, axis=0).astype(np.float32)

    local = [np.asarray(n, dtype=np.int64) for n in neighbors if len(n) > 0]
    if not local:
        return np.median(bg_rgb, axis=0).astype(np.float32)

    local_idx = np.unique(np.concatenate(local))
    if local_idx.size == 0:
        return np.median(bg_rgb, axis=0).astype(np.float32)
    return np.median(bg_rgb[local_idx], axis=0).astype(np.float32)


def apply(data, rng, radius=3.0, alpha_range=(0.85, 1.0), jitter_std=0.02):
    """Apply a visible manual processing-boundary mark.

    This augmentation only recolors Label1==1 points. It is shared by all
    synthetic variants so boundary observability is not introduced only by the
    final appearance-generalization branch.
    """
    if data is None or len(data) == 0 or data.shape[1] < 7:
        return data

    out = data.astype(np.float32, copy=True)
    xyz = out[:, :3].astype(np.float32, copy=False)
    rgb01 = np.clip(out[:, 3:6].astype(np.float32, copy=False) / 255.0, 0.0, 1.0)
    labels = np.clip(out[:, 6].astype(np.int32, copy=False), 0, 1)
    trace_mask = labels == 1
    if not np.any(trace_mask):
        return out

    local_bg = _local_background_rgb(xyz, rgb01, labels, radius)
    mark_colors01 = INDUSTRIAL_MARK_COLORS_RGB255 / 255.0
    best_idx = int(np.argmax(np.linalg.norm(mark_colors01 - local_bg.reshape(1, 3), axis=1)))
    base_color = mark_colors01[best_idx]

    trace_count = int(np.sum(trace_mask))
    alpha = float(rng.uniform(float(alpha_range[0]), float(alpha_range[1])))
    color_jitter = rng.normal(0.0, float(jitter_std), size=(trace_count, 3)).astype(np.float32)
    ink_rgb = np.clip(base_color.reshape(1, 3) + color_jitter, 0.0, 1.0)
    rgb01[trace_mask] = ink_rgb * alpha + rgb01[trace_mask] * (1.0 - alpha)
    out[:, 3:6] = np.clip(rgb01 * 255.0, 0.0, 255.0)
    return out
