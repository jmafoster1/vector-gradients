"""Step 2: ink drops -> gradient.

Every colour point is a drop of ink. Ink is carried by the flow, diffuses into
the paper, and dries at a constant rate. The amount c(x, y) of one ink that
ends up at each place solves the steady equation

    c  +  div(velocity * c)  -  div(spread^2 * grad c)  =  drop

The final colour at a pixel is the average of the ink colours, weighted by how
much of each ink arrived. Because the equation is linear we factorise it once
per flow field; adding or moving a drop is then only a quick back-substitution,
and changing a colour needs no solving at all.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import make_interp_spline
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

CELLS = 24_000      # simulation grid size: more = finer detail but slower
MAX_PECLET = 4.0    # adds a little diffusion where flow is too fast for the grid

_pool = ThreadPoolExecutor(4)   # renders strips of the image in parallel
# numpy's own multithreading fights with that pool and makes it ~5x slower.
threadpool_limits(1, user_api="blas")


@dataclass
class Drop:
    x: float
    y: float
    color: str = "#3366cc"
    amount: float = 1.0


class InkSolver:
    """The ink equation, factorised for one flow field."""

    def __init__(self, flow, aspect, run=0.5, spread=0.12, cells=CELLS):
        self.ny = ny = max(8, round(np.sqrt(cells / aspect)))
        self.nx = nx = max(8, round(ny * aspect))
        self.aspect = aspect
        hx, hy = aspect / nx, 1 / ny
        self.xc = (np.arange(nx) + 0.5) * hx
        self.yc = (np.arange(ny) + 0.5) * hy
        self._cache = {}

        index = np.arange(nx * ny).reshape(ny, nx)
        diagonal = np.ones(nx * ny)
        rows, cols, vals = [], [], []

        def faces(vel, left, right, h):
            """Exchange of ink across the faces between neighbouring cells."""
            d = np.maximum(spread**2, np.abs(vel) * h / MAX_PECLET)
            pe = vel * h / d
            back = _bernoulli(pe) * d / h**2       # right -> left
            forward = back + vel / h               # left -> right
            np.add.at(diagonal, left.ravel(), forward.ravel())
            np.add.at(diagonal, right.ravel(), back.ravel())
            rows.extend([right.ravel(), left.ravel()])
            cols.extend([left.ravel(), right.ravel()])
            vals.extend([-forward.ravel(), -back.ravel()])

        # Velocities on vertical faces (including the paper's edges).
        gx, gy = np.meshgrid(np.arange(nx + 1) * hx, self.yc)
        u = run * flow.velocity(gx, gy, ("u", nx, ny, aspect))[0]
        faces(u[:, 1:-1], index[:, :-1], index[:, 1:], hx)
        # ... and on horizontal faces.
        gx, gy = np.meshgrid(self.xc, np.arange(ny + 1) * hy)
        v = run * flow.velocity(gx, gy, ("v", nx, ny, aspect))[1]
        faces(v[1:-1], index[:-1], index[1:], hy)

        # Ink that reaches an edge runs off the paper.
        diagonal[index[:, 0]] += np.maximum(-u[:, 0], 0) / hx
        diagonal[index[:, -1]] += np.maximum(u[:, -1], 0) / hx
        diagonal[index[0]] += np.maximum(-v[0], 0) / hy
        diagonal[index[-1]] += np.maximum(v[-1], 0) / hy

        rows.append(index.ravel())
        cols.append(index.ravel())
        vals.append(diagonal)
        matrix = sp.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
        # The matrix is diagonally dominant by columns, so no pivoting is
        # needed, and without pivoting even tiny ink amounts stay accurate.
        self._lu = splu(matrix, permc_spec="MMD_AT_PLUS_A",
                        diag_pivot_thresh=0.0, options={"SymmetricMode": True})

    def log_ink(self, x, y):
        """log(amount of ink) on the simulation grid, for a drop at (x, y)."""
        key = (round(x, 5), round(y, 5))
        if key not in self._cache:
            if len(self._cache) > 200:
                self._cache.clear()
            r = 1.2 / self.ny           # drop radius: just over one cell
            gx = np.exp(-((self.xc - x) / r) ** 2 / 2)
            gy = np.exp(-((self.yc - y) / r) ** 2 / 2)
            source = np.outer(gy / gy.sum(), gx / gx.sum()) * self.nx * self.ny
            c = self._lu.solve(source.ravel()).reshape(self.ny, self.nx)
            self._cache[key] = np.log(np.maximum(c / self.aspect, 1e-300))
        return self._cache[key]


def _bernoulli(z):
    """z / (exp(z) - 1), safe at z = 0."""
    small = np.abs(z) < 1e-5
    z = np.where(small, 1.0, z)
    return np.where(small, 1.0, z / np.expm1(z))


def render(solver, drops, width, height, *, blend=0.7, mix="OKLab",
           paper=0.0, paper_color="#ffffff", grain=0.0):
    """Render to a (height, width, 3) uint8 array. Row 0 is the TOP."""
    to_mix, from_mix = MIXERS[mix]
    logs = [solver.log_ink(d.x, d.y) + np.log(max(d.amount, 1e-6)) for d in drops]
    colors = [d.color for d in drops]
    if paper > 0 or not drops:
        # Bare paper acts like a constant, everywhere-present thin ink.
        logs.append(np.full((solver.ny, solver.nx), -7 + 9 * paper))
        colors.append(paper_color)
    palette = to_mix(srgb_to_linear(np.array([hex_to_rgb(c) for c in colors])))
    palette = palette.astype(np.float32)

    # Smoothly enlarge the log-amounts, then turn them into colour weights.
    ax = _enlarge(solver.nx, width)
    ay = np.ascontiguousarray(_enlarge(solver.ny, height)[::-1])
    halves = [np.asarray(l / max(blend, 0.02), np.float32) @ ax.T for l in logs]
    out = np.empty((height, width, 3), np.uint8)

    def strip(top):
        rows = slice(top, min(top + 64, height))
        rng = np.random.default_rng(top)
        w = [ay[rows] @ h for h in halves]
        biggest = np.maximum.reduce(w)
        w = [np.exp(a - biggest) for a in w]
        w = np.stack([a / sum(w) for a in w], axis=-1)
        rgb = linear_to_srgb(from_mix(w @ palette)) * 255
        if grain:
            rgb += 40 * grain * rng.standard_normal(rgb.shape[:2] + (1,), np.float32)
        # Random rounding (dither) hides 8-bit banding in slow gradients.
        rgb += rng.random(rgb.shape, np.float32)
        out[rows] = np.clip(rgb, 0, 255)

    list(_pool.map(strip, range(0, height, 64)))
    return out


def _enlarge(n, size):
    """Matrix that cubic-interpolates n cell values to `size` pixels."""
    at = np.clip((np.arange(size) + 0.5) / size * n - 0.5, 0, n - 1)
    m = make_interp_spline(np.arange(n), np.eye(n), k=3)(at)
    m[np.abs(m) < 1e-9] = 0     # vanishingly small floats are very slow to multiply
    return m.astype(np.float32)


# --- colour ---------------------------------------------------------------

def hex_to_rgb(h):
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c,
                    1.055 * np.maximum(c, 1e-8) ** (1 / 2.4) - 0.055)


_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                 [0.2119034982, 0.6806995451, 0.1073969566],
                 [0.0883024619, 0.2817188376, 0.6299787005]])
_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                 [1.9779984951, -2.4285922050, 0.4505937099],
                 [0.0259040371, 0.7827717662, -0.8086757660]])
_LMS_INV = np.linalg.inv(_LMS).astype(np.float32)
_LAB_INV = np.linalg.inv(_LAB).astype(np.float32)


def linear_to_oklab(c):
    return np.cbrt(c @ _LMS.T) @ _LAB.T


def oklab_to_linear(c):
    return (c @ _LAB_INV.T) ** 3 @ _LMS_INV.T


# Colour spaces to average in: name -> (from linear RGB, to linear RGB).
MIXERS = {
    "OKLab": (linear_to_oklab, oklab_to_linear),                    # perceptual
    "Light": (lambda c: c, lambda c: c),                            # like lamps
    "Pigment": (lambda c: np.log(np.maximum(c, 0.004)), np.exp),    # like paint
    "sRGB": (linear_to_srgb, srgb_to_linear),                       # like CSS
}
