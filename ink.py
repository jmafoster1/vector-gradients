"""Step 2: ink drops -> gradient.

Every colour point is a drop of ink. Ink is carried by the flow, diffuses into
the paper, and dries at a constant rate. The amount c(x, y) of one ink that
ends up at each place solves the steady equation

    c  +  div(velocity * c)  -  div(D * grad c)  =  drop

D is the diffusion: spread^2 in every direction on still paper, but smaller
across the flow than along it where ink is moving (see `follow`).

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
THINNEST = 0.1      # at follow = 1, soaking across a strong flow shrinks to this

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

    def __init__(self, flow, aspect, run=1.0, spread=0.12, follow=0.7,
                 cells=CELLS):
        self.ny = ny = max(8, round(np.sqrt(cells / aspect)))
        self.nx = nx = max(8, round(ny * aspect))
        self.aspect = aspect
        hx, hy = aspect / nx, 1 / ny
        self.xc = (np.arange(nx) + 0.5) * hx
        self.yc = (np.arange(ny) + 0.5) * hy
        self._cache = {}

        gx, gy = np.meshgrid(self.xc, self.yc)
        u, v = flow.velocity(gx, gy, ("cells", nx, ny, aspect))
        speed = np.hypot(u, v)
        tx, ty = u / np.maximum(speed, 1e-9), v / np.maximum(speed, 1e-9)

        # Diffusion along and across the flow. Where the paper is still the
        # two are equal, i.e. ink soaks outwards in circles.
        grip = follow * np.tanh(2 * speed) * (run > 0)
        across = (spread * (1 - (1 - THINNEST) * grip)) ** 2
        along = np.maximum(spread**2, run * speed * hy)
        dxx = across + (along - across) * tx * tx
        dxy = (along - across) * tx * ty
        dyy = across + (along - across) * ty * ty

        # Each cell exchanges ink with neighbours in three directions, chosen
        # to suit the local flow, so that ink isn't smeared by the grid.
        ex, ey, rate = _directions(dxx / hx**2, dxy / (hx * hy), dyy / hy**2)
        # Drift towards a neighbour, as an exponent: (D^-1 velocity) . step
        push = run * speed / along * (tx * ex * hx + ty * ey * hy)
        row, col = np.mgrid[:ny, :nx]
        here = row * nx + col
        diagonal = np.ones(nx * ny)
        rows, cols, vals = [], [], []
        for sign in (1, -1):
            to_row, to_col = row + sign * ey, col + sign * ex
            back = rate / 2 * _bernoulli(sign * push)
            forward = rate / 2 * _bernoulli(-sign * push)
            inside = ((to_row >= 0) & (to_row < ny) & (to_col >= 0) & (to_col < nx))
            p = np.broadcast_to(here, inside.shape)[inside]
            q = (to_row * nx + to_col)[inside]
            f, b = forward[inside], back[inside]
            diagonal += np.bincount(p, f, nx * ny) + np.bincount(q, b, nx * ny)
            rows += [q, p]
            cols += [p, q]
            vals += [-f, -b]
            # Ink carried past an edge runs off the paper.
            lost = np.where(inside, 0, np.maximum(forward - back, 0)).sum(axis=0)
            diagonal += lost.ravel()

        rows.append(here.ravel())
        cols.append(here.ravel())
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


def _directions(a, b, c):
    """Split diffusion tensors [[a, b], [b, c]] into three grid directions.

    Returns integer steps ex, ey and rates >= 0 (each with a leading axis of
    3) such that  tensor = sum(rate * step * step^T).  This is Selling's
    decomposition; it keeps ink amounts positive for any flow direction.
    """
    one, zero = np.ones(a.shape, int), np.zeros(a.shape, int)
    x = np.stack([one, zero, -one])     # three vectors that sum to zero
    y = np.stack([zero, one, -one])

    def dot(i, j):
        return a * x[i] * x[j] + b * (x[i] * y[j] + y[i] * x[j]) + c * y[i] * y[j]

    for _ in range(100):
        changed = False
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            m = dot(i, j) > 1e-9 * (a + c)
            if m.any():
                changed = True
                for e in (x, y):
                    ei, ej = e[i][m], e[j][m]
                    e[i][m], e[j][m], e[k][m] = -ei, ej, ei - ej
        if not changed:
            break
    rate = np.stack([np.maximum(-dot(i, j), 0) for i, j in ((1, 2), (2, 0), (0, 1))])
    return -y, x, rate


def _bernoulli(z):
    """z / (exp(z) - 1), safe at z = 0."""
    small = np.abs(z) < 1e-5
    z = np.where(small, 1.0, z)
    return np.where(small, 1.0, z / np.expm1(z))


def render(solver, drops, width, height, *, blend=0.7, mix="OKLab",
           paper=0.0, paper_color="#ffffff"):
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
