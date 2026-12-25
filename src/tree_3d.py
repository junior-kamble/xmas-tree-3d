from dataclasses import dataclass
import numpy as np


@dataclass
class SceneData:
    points: np.ndarray   # (N, 3) float32
    colors: np.ndarray   # (N, 3) float32 RGB
    kinds: np.ndarray    # (N,) str: tree | light | floor | gift | ribbon | star
    phases: np.ndarray   # (N,) float32
    sizes: np.ndarray    # (N,) float32


def _box_points(rng, center, size, color, n_pts=320, ribbon_color=(255, 215, 90)):
    cx, cy, cz = center
    sx, sy, sz = size
    pts = rng.uniform(-0.5, 0.5, (n_pts, 3)).astype(np.float32)
    pts[:, 0] = pts[:, 0] * sx + cx
    pts[:, 1] = pts[:, 1] * sy + cy
    pts[:, 2] = pts[:, 2] * sz + cz

    n_rib = 90
    rib = rng.uniform(-0.5, 0.5, (n_rib, 3)).astype(np.float32)
    mask = rng.random(n_rib) < 0.5
    rib[mask, 0] *= sx * 0.16
    rib[mask, 2] *= sz * 1.04
    rib[~mask, 0] *= sx * 1.04
    rib[~mask, 2] *= sz * 0.16
    rib[:, 1] = rib[:, 1] * sy * 1.04 + cy
    rib[:, 0] += cx
    rib[:, 2] += cz

    all_pts = np.vstack([pts, rib])
    cols = np.vstack([
        np.tile(np.array(color, dtype=np.float32), (n_pts, 1)),
        np.tile(np.array(ribbon_color, dtype=np.float32), (n_rib, 1)),
    ])
    kinds = np.array(["gift"] * n_pts + ["ribbon"] * n_rib)
    return all_pts, cols, kinds


def _star_3d_points(rng, center=(0.0, 2.22, 0.0), outer_r=0.34, inner_r=0.14, n_pts=260):
    cx, cy, cz = center
    angles = np.linspace(0, 2 * np.pi, 10, endpoint=False) + np.pi / 2
    radii = np.where(np.arange(10) % 2 == 0, outer_r, inner_r)
    poly = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])

    edge_idx = rng.integers(0, 10, n_pts)
    t = rng.random(n_pts)[:, None]
    p0 = poly[edge_idx]
    p1 = poly[(edge_idx + 1) % 10]
    xy = p0 * (1 - t) + p1 * t
    z = rng.normal(0.0, 0.045, n_pts)

    pts = np.column_stack([xy[:, 0] + cx, xy[:, 1] + cy, z + cz]).astype(np.float32)
    cols = np.tile(np.array([255, 228, 125], dtype=np.float32), (n_pts, 1))
    return pts, cols


def build_scene(seed: int = 42) -> SceneData:
    rng = np.random.default_rng(seed)

    # 1. Layered pine boughs
    n_tree = 7500
    u = rng.uniform(0.0, 1.0, n_tree) ** 0.82
    tiers = 0.12 * np.sin(u * np.pi * 14.0) * (1.0 - u)
    radius = np.clip((1.0 - u) * 1.52 + tiers, 0.02, 1.7) * np.sqrt(rng.uniform(0.25, 1.0, n_tree))
    theta = rng.uniform(0.0, 2.0 * np.pi, n_tree)
    tx = radius * np.cos(theta)
    ty = u * 3.45 - 1.35
    tz = radius * np.sin(theta)

    foliage = np.array(
        [[18, 96, 48], [28, 138, 66], [46, 172, 86], [22, 112, 58]],
        dtype=np.float32,
    )
    t_cols = foliage[rng.integers(0, len(foliage), size=n_tree)]
    t_sizes = rng.uniform(2.0, 3.8, n_tree).astype(np.float32)

    # 2. Spiral garland lights
    n_lights = 540
    t_l = np.linspace(0.04, 0.97, n_lights)
    turns = 8.5
    ang = t_l * 2.0 * np.pi * turns
    rad = (1.0 - t_l) * 1.56 + 0.06
    lx = rad * np.cos(ang)
    ly = t_l * 3.38 - 1.33
    lz = rad * np.sin(ang)

    palette = np.array(
        [
            [255, 72, 72],
            [255, 212, 82],
            [95, 205, 255],
            [255, 135, 210],
            [255, 248, 220],
        ],
        dtype=np.float32,
    )
    l_cols = palette[rng.integers(0, len(palette), size=n_lights)]
    l_sizes = rng.uniform(4.0, 7.0, n_lights).astype(np.float32)

    # 3. Snow mound floor
    n_floor = 1600
    sr = np.sqrt(rng.uniform(0.0, 1.0, n_floor)) * 2.5
    sa = rng.uniform(0.0, 2.0 * np.pi, n_floor)
    fx = sr * np.cos(sa)
    fy = -1.38 - 0.18 * (sr / 2.5) ** 2
    fz = sr * np.sin(sa)
    f_cols = np.tile(np.array([195, 215, 240], dtype=np.float32), (n_floor, 1))
    f_sizes = rng.uniform(2.0, 3.4, n_floor).astype(np.float32)

    # 4. Ribboned gift boxes
    gift_specs = [
        ((-0.78, -1.14, 0.48), (0.46, 0.44, 0.46), (215, 48, 62)),
        ((0.72, -1.18, 0.56), (0.40, 0.38, 0.44), (52, 128, 235)),
        ((0.06, -1.20, -0.82), (0.44, 0.36, 0.40), (48, 182, 108)),
    ]
    g_pts, g_cols, g_kinds = [], [], []
    for c, s, col in gift_specs:
        p, co, k = _box_points(rng, c, s, col)
        g_pts.append(p)
        g_cols.append(co)
        g_kinds.append(k)

    # 5. 3D Star
    st_pts, st_cols = _star_3d_points(rng)
    st_kinds = np.array(["star"] * len(st_pts))

    points = np.vstack([
        np.column_stack([tx, ty, tz]),
        np.column_stack([lx, ly, lz]),
        np.column_stack([fx, fy, fz]),
        *g_pts,
        st_pts,
    ]).astype(np.float32)

    colors = np.vstack([t_cols, l_cols, f_cols, *g_cols, st_cols]).astype(np.float32)
    kinds = np.concatenate([
        np.array(["tree"] * n_tree),
        np.array(["light"] * n_lights),
        np.array(["floor"] * n_floor),
        *g_kinds,
        st_kinds,
    ])
    sizes = np.concatenate([
        t_sizes,
        l_sizes,
        f_sizes,
        np.full(sum(len(x) for x in g_pts), 3.0, dtype=np.float32),
        np.full(len(st_pts), 4.5, dtype=np.float32),
    ])
    phases = rng.uniform(0.0, 2.0 * np.pi, len(points)).astype(np.float32)
    return SceneData(points=points, colors=colors, kinds=kinds, phases=phases, sizes=sizes)


def build_language_bubbles(n_bubbles: int) -> np.ndarray:
    """Returns (N, 3) bubble anchors distributed across lower, mid, upper, left, and right boughs."""
    anchors = []
    for i in range(n_bubbles):
        u = 0.14 + 0.78 * (i / max(1, n_bubbles - 1))
        y = u * 3.15 - 1.18 + 0.14 * np.sin(i * 2.4)
        radius = (1.0 - u) * 1.42 + 0.18
        theta = i * 2.3999632  # golden angle for 3D spread
        x = radius * np.cos(theta)
        z = radius * np.sin(theta)
        anchors.append([x, y, z])
    return np.array(anchors, dtype=np.float32)


def rotate_camera_space(points: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    return (points @ rot_y.T) @ rot_x.T