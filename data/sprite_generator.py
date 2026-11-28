"""
Procedural game-item sprite generator.

Why procedural?  The project studies the VAE *prior-hole* problem, which only
appears when the aggregated posterior q(z) = (1/N) sum_n q(z|x_n) is strongly
*multimodal*.  Natural single-mode datasets (e.g. a single face set) hide the
effect.  By drawing several visually distinct item families (gem, potion, coin,
key, shield, heart) with their own palettes and silhouettes, we guarantee a
multimodal data distribution.  A standard N(0, I) prior is then forced to place
mass *between* the posterior modes -> prior samples fall into "holes" and decode
to mushy, between-class blobs.  This is exactly the failure a VampPrior fixes.

The generator is fully deterministic given a seed (no downloads), so the whole
project is reproducible on any machine with no internet access.

Output: RGB images in [0, 1], shape (3, H, W), plus an integer class label.
"""

from __future__ import annotations
import numpy as np

# ---- 6 item families; each is a mode of the data distribution ---------------
ITEM_TYPES = ["gem", "potion", "coin", "key", "shield", "heart"]
NUM_CLASSES = len(ITEM_TYPES)

# A small palette per family (base colour is jittered at draw time).
PALETTES = {
    "gem":    [(60, 200, 230), (90, 120, 240), (150, 80, 230)],
    "potion": [(230, 70, 90),  (70, 200, 120), (240, 180, 60)],
    "coin":   [(240, 205, 70), (235, 170, 50), (250, 230, 120)],
    "key":    [(220, 220, 220), (235, 200, 120), (180, 180, 190)],
    "shield": [(90, 150, 240),  (210, 90, 90),  (120, 200, 130)],
    "heart":  [(235, 70, 110),  (240, 110, 140), (210, 60, 90)],
}

DARK = np.array([30, 30, 40], dtype=np.float32)  # outline colour


def _rng(seed):
    return np.random.default_rng(seed)


def _jitter(colour, rng, amount=25):
    c = np.array(colour, dtype=np.float32) + rng.uniform(-amount, amount, 3)
    return np.clip(c, 0, 255)


def _mirror(mask):
    """Make a mask left-right symmetric (sprites usually are)."""
    H, W = mask.shape
    half = mask[:, : W // 2]
    mask[:, W - W // 2:] = half[:, ::-1]
    return mask


def _draw_gem(size, rng):
    H = W = size
    m = np.zeros((H, W), bool)
    cx = W / 2
    top, bot = int(H * 0.18), int(H * 0.85)
    waist = int(H * 0.40)
    for y in range(top, bot):
        if y < waist:
            w = (y - top) / max(1, (waist - top)) * (W * 0.40)
        else:
            w = (bot - y) / max(1, (bot - waist)) * (W * 0.40)
        x0, x1 = int(cx - w), int(cx + w)
        m[y, x0:x1] = True
    return _mirror(m)


def _draw_potion(size, rng):
    H = W = size
    m = np.zeros((H, W), bool)
    cx = W / 2
    # round body
    r = W * 0.28
    cy = H * 0.62
    yy, xx = np.mgrid[0:H, 0:W]
    m |= ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2
    # neck
    nx = int(W * 0.10)
    m[int(H * 0.22):int(cy), int(cx - nx):int(cx + nx)] = True
    # cork
    m[int(H * 0.15):int(H * 0.24), int(cx - nx - 1):int(cx + nx + 1)] = True
    return _mirror(m)


def _draw_coin(size, rng):
    H = W = size
    yy, xx = np.mgrid[0:H, 0:W]
    cx = cy = W / 2
    r = W * 0.36
    return ((xx - cx) ** 2 + (yy - cy) ** 2) < r ** 2


def _draw_key(size, rng):
    H = W = size
    m = np.zeros((H, W), bool)
    cx = W / 2
    yy, xx = np.mgrid[0:H, 0:W]
    # ring (annulus) at top
    cy = H * 0.30
    ro, ri = W * 0.20, W * 0.10
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    m |= (d2 < ro ** 2) & (d2 > ri ** 2)
    # shaft
    sx = int(W * 0.05)
    m[int(cy):int(H * 0.85), int(cx - sx):int(cx + sx)] = True
    # teeth
    m[int(H * 0.72):int(H * 0.80), int(cx):int(cx + W * 0.18)] = True
    m[int(H * 0.80):int(H * 0.86), int(cx):int(cx + W * 0.12)] = True
    return m


def _draw_shield(size, rng):
    H = W = size
    m = np.zeros((H, W), bool)
    cx = W / 2
    top, bot = int(H * 0.16), int(H * 0.88)
    for y in range(top, bot):
        t = (y - top) / (bot - top)
        if t < 0.65:
            w = W * 0.38
        else:
            w = W * 0.38 * (1 - (t - 0.65) / 0.35)
        x0, x1 = int(cx - w), int(cx + w)
        m[y, x0:x1] = True
    return _mirror(m)


def _draw_heart(size, rng):
    H = W = size
    m = np.zeros((H, W), bool)
    cx = W / 2
    yy, xx = np.mgrid[0:H, 0:W]
    # two top lobes
    r = W * 0.18
    for off in (-r * 0.9, r * 0.9):
        m |= ((xx - (cx + off)) ** 2 + (yy - H * 0.38) ** 2) < r ** 2
    # bottom triangle
    for y in range(int(H * 0.38), int(H * 0.82)):
        t = (y - H * 0.38) / (H * 0.44)
        w = W * 0.34 * (1 - t)
        m[y, int(cx - w):int(cx + w)] = True
    return _mirror(m)


_DRAWERS = {
    "gem": _draw_gem, "potion": _draw_potion, "coin": _draw_coin,
    "key": _draw_key, "shield": _draw_shield, "heart": _draw_heart,
}


def make_sprite(cls_idx: int, size: int, rng) -> np.ndarray:
    """Return an RGB float array (H, W, 3) in [0, 1] for one sprite."""
    name = ITEM_TYPES[cls_idx]
    mask = _DRAWERS[name](size, rng)

    # eroded interior for a 1px dark outline
    from scipy.ndimage import binary_erosion
    interior = binary_erosion(mask, iterations=1)
    outline = mask & ~interior

    base = _jitter(PALETTES[name][rng.integers(len(PALETTES[name]))], rng)
    img = np.zeros((size, size, 3), dtype=np.float32)

    # simple vertical shading so there is within-class variation
    shade = np.linspace(1.12, 0.78, size).reshape(size, 1, 1)
    fill = np.clip(base.reshape(1, 1, 3) * shade, 0, 255)
    fill = np.broadcast_to(fill, (size, size, 3))

    img[interior] = fill[interior]
    img[outline] = DARK
    # a small specular highlight for gems/coins/potions
    if name in ("gem", "coin", "potion"):
        hy, hx = int(size * 0.32), int(size * 0.38)
        img[hy:hy + 2, hx:hx + 2] = np.clip(base + 70, 0, 255)

    return img / 255.0


def build_dataset(n_per_class: int = 1500, size: int = 32, seed: int = 0):
    """
    Build the full labelled dataset.

    Returns
    -------
    X : float32 array (N, 3, size, size) in [0, 1]
    y : int64 array (N,)
    """
    rng = _rng(seed)
    X, y = [], []
    for c in range(NUM_CLASSES):
        for _ in range(n_per_class):
            img = make_sprite(c, size, rng)
            X.append(img.transpose(2, 0, 1))  # HWC -> CHW
            y.append(c)
    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int64)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


if __name__ == "__main__":
    X, y = build_dataset(n_per_class=4, size=32, seed=1)
    print("dataset:", X.shape, X.dtype, "range", X.min(), X.max())
    print("classes:", np.bincount(y), ITEM_TYPES)
