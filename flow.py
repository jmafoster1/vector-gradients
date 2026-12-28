"""Step 1: the vector field.

A field is a sum of simple parts, each one a function (x, y) -> (u, v):

* Stroke  - a hand-drawn current; the field follows the direction of the line
* Swirl   - a vortex (positive strength = anticlockwise)
* Burst   - pushes ink outwards (positive) or gathers it inwards (negative)
* drift and turbulence - whole-canvas background motion

Coordinates: y runs 0..1 from bottom to top, x runs 0..aspect, left to right.

To add a new kind of part, write a dataclass with `kind`, `strength`, `radius`,
`handle`, `move_to`, `scale_x` and `velocity`, and add it to PARTS. The app
draws a handle for it; to create it from the canvas, also add it to the tool
list in app.py.
"""
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np


@dataclass
class Stroke:
    points: list            # [[x, y], ...]
    radius: float = 0.15    # how far the current reaches either side
    strength: float = 1.0
    kind: ClassVar[str] = "stroke"

    @property
    def handle(self):
        return self.points[0]

    def move_to(self, x, y):
        dx, dy = x - self.points[0][0], y - self.points[0][1]
        self.points = [[px + dx, py + dy] for px, py in self.points]

    def scale_x(self, s):
        self.points = [[px * s, py] for px, py in self.points]

    def velocity(self, x, y):
        p, tangent = _resample(np.asarray(self.points, float))
        d2 = (x[..., None] - p[:, 0]) ** 2 + (y[..., None] - p[:, 1]) ** 2
        nearest = d2.min(axis=-1)
        # Direction: average of the line's tangents, weighted towards the
        # nearest bit of line. Speed: fades with distance from the line.
        w = np.exp(-(d2 - nearest[..., None]) / (2 * (0.5 * self.radius) ** 2))
        w /= w.sum(axis=-1, keepdims=True)
        speed = self.strength * np.exp(-nearest / (2 * self.radius ** 2))
        return speed * (w @ tangent[:, 0]), speed * (w @ tangent[:, 1])


@dataclass
class Swirl:
    x: float
    y: float
    radius: float = 0.2     # distance from the centre where it spins fastest
    strength: float = 1.0
    kind: ClassVar[str] = "swirl"

    @property
    def handle(self):
        return [self.x, self.y]

    def move_to(self, x, y):
        self.x, self.y = x, y

    def scale_x(self, s):
        self.x *= s

    def _profile(self, x, y):
        dx, dy = (x - self.x) / self.radius, (y - self.y) / self.radius
        return dx, dy, self.strength * np.exp(0.5 * (1 - dx**2 - dy**2))

    def velocity(self, x, y):
        dx, dy, s = self._profile(x, y)
        return -dy * s, dx * s


@dataclass
class Burst(Swirl):
    kind: ClassVar[str] = "burst"

    def velocity(self, x, y):
        dx, dy, s = self._profile(x, y)
        return dx * s, dy * s


_cache = {}     # see Flow.velocity
PARTS = {c.kind: c for c in (Stroke, Swirl, Burst)}


@dataclass
class Flow:
    parts: list = field(default_factory=list)
    drift: float = 0.0          # uniform current
    drift_angle: float = 0.0    # degrees, anticlockwise from "right"
    turbulence: float = 0.0
    turbulence_scale: float = 0.6
    seed: int = 1

    def velocity(self, x, y, grid=None):
        """Velocity (u, v) at arrays of positions x, y.

        If the same positions are used repeatedly, pass a hashable name for
        them as `grid`: then only parts that changed are recalculated.
        """
        a = np.deg2rad(self.drift_angle)
        u = np.full(x.shape, self.drift * np.cos(a))
        v = np.full(x.shape, self.drift * np.sin(a))
        if self.turbulence:
            tu, tv = curl_noise(x, y, self.turbulence_scale, self.seed)
            u += self.turbulence * tu
            v += self.turbulence * tv
        for part in self.parts:
            key = (grid, repr(part))
            if grid is None:
                pu, pv = part.velocity(x, y)
            elif key in _cache:
                pu, pv = _cache[key]
            else:
                if len(_cache) >= 100:
                    _cache.clear()
                pu, pv = _cache[key] = part.velocity(x, y)
            u += pu
            v += pv
        return u, v


def _resample(p, step=0.03):
    """Evenly spaced points along a polyline, with unit tangents."""
    seg = np.hypot(*np.diff(p, axis=0).T)
    p = p[np.r_[True, seg > 1e-9]]
    if len(p) < 2:
        return p[:1], np.zeros((1, 2))
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, s[-1], max(3, int(s[-1] / step) + 1))
    q = np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]
    tangent = np.gradient(q, axis=0)
    return q, tangent / np.maximum(np.hypot(*tangent.T)[:, None], 1e-9)


def curl_noise(x, y, scale, seed, modes=24):
    """Smooth random swirling motion with no sources or sinks (RMS speed 1)."""
    rng = np.random.default_rng(int(seed))
    angle = rng.uniform(0, 2 * np.pi, modes)
    phase = rng.uniform(0, 2 * np.pi, modes)
    k = 2 * np.pi / scale * rng.uniform(0.5, 1.5, modes)
    c, s = np.cos(angle), np.sin(angle)
    wave = np.sqrt(2 / modes) * np.cos(
        x[..., None] * (k * c) + y[..., None] * (k * s) + phase)
    return wave @ s, -(wave @ c)


def streamlets(flow, aspect, spacing=0.055, steps=6):
    """Short curved flow lines for display.

    Returns (xs, ys, angles): lists of line coordinates plus the heading at
    the tip of each line. Line length is proportional to local speed.
    """
    nx, ny = max(2, round(aspect / spacing)), round(1 / spacing)
    x, y = np.meshgrid((np.arange(nx) + 0.5) * aspect / nx,
                       (np.arange(ny) + 0.5) / ny)
    # Offset alternate rows so the lines don't form visible columns.
    x[1::2] += 0.25 * aspect / nx
    x[::2] -= 0.25 * aspect / nx
    x, y = x.ravel(), y.ravel()
    u, v = flow.velocity(x, y)
    speed = np.hypot(u, v)
    keep = speed > 0.03
    x, y, speed = x[keep], y[keep], speed[keep]
    if not len(x):
        return [], [], []
    ds = spacing * 1.5 * np.minimum(speed, 1.2) / steps
    path = [(x, y)]
    for _ in range(steps):
        u, v = flow.velocity(x, y)
        n = np.maximum(np.hypot(u, v), 1e-9)
        u, v = flow.velocity(x + 0.5 * ds * u / n, y + 0.5 * ds * v / n)
        n = np.maximum(np.hypot(u, v), 1e-9)
        x, y = x + ds * u / n, y + ds * v / n
        path.append((x, y))
    path = np.array(path)       # (steps + 1, 2, lines)
    tip = path[-1] - path[-2]
    return (list(path[:, 0].T), list(path[:, 1].T),
            list(np.arctan2(tip[1], tip[0])))
