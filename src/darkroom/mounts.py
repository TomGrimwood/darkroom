"""Poses over time as a tree of frames: what rides rigidly on what, and how what moves moves.

    from darkroom import mounts
    tree = mounts.tree(
        {"pole": pole, "lidar": lidar, "drone": drone},  # a Track each
        parents={"lidar": "pole", "drone": "pole"},      # what may carry each
    )
    tree.fixed["lidar"]   # Fixed("pole", position, rotation, spread): where it sits on the pole
    tree.moving["pole"]   # a Track: the pole at every instant it or the lidar was sampled
    tree.moving["drone"]  # its own Track: its pose on the pole was not the same throughout

A frame is fixed on the one that may carry it when its pose in the carrier's frame is the same,
within `NEAR` metres and `TURNED` radians, at every instant both were sampled (`SAME`
seconds apart at most); where they share fewer than two, at its own instants within the
carrier's, the carrier's poses a straight line between, within `LOOSER` times those. Where it
sits is the mean of what was measured. Every frame not fixed moves on its own, from the world.

A moving frame with frames fixed on it moves at every instant any of them was sampled, its own
first: a rider's pose at an instant says where its carrier was then. So each frame composed
back through the tree is where its own samples say, at its own instants, to within its
`spread`; between instants a track is a straight line (`Track.at`), as a tf buffer's is.

Plain numpy: positions in metres, quaternions w x y z, seconds ascending. Imports nothing else of darkroom.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "LOOSER",
    "NEAR",
    "SAME",
    "TURNED",
    "Fixed",
    "Track",
    "Tree",
    "compose",
    "fixed_on",
    "invert",
    "multiply",
    "rotate",
    "tree",
]

#: How far (m) and how far turned (radians) a frame's pose on its carrier may stray and it still
#: be fixed there: 0.1 mm, 0.001°.
NEAR, TURNED = 1e-4, np.radians(0.001)
#: Instants this close (s) are the same instant.
SAME = 1e-6
#: How much more a frame's pose may stray when it is compared at instants its carrier was not
#: sampled at (the carrier's poses a straight line between).
LOOSER = 10.0


def multiply(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Quaternions `a` then `b` (w x y z, ... x 4): the turn `b` made in `a`'s frame."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def conjugate(q: ArrayLike) -> np.ndarray:
    return np.asarray(q, float) * np.array([1.0, -1.0, -1.0, -1.0])


def rotate(q: ArrayLike, v: ArrayLike) -> np.ndarray:
    """Vectors `v` (... x 3) turned by unit quaternions `q` (... x 4, w x y z)."""
    q, v = np.asarray(q, float), np.asarray(v, float)
    w, u = q[..., :1], q[..., 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def compose(
    p1: ArrayLike, q1: ArrayLike, p2: ArrayLike, q2: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Pose 2 (in pose 1's frame) in pose 1's parent's: position and rotation."""
    return np.asarray(p1, float) + rotate(q1, p2), multiply(q1, q2)


def invert(p: ArrayLike, q: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """The parent's frame in the pose's: the pose undone."""
    back = conjugate(q)
    return -rotate(back, p), back


def _unflipped(q: np.ndarray) -> np.ndarray:
    """Quaternions each the sign nearer the one before, so neighbours blend the short way."""
    q = np.asarray(q, float)
    if len(q) < 2:
        return q
    flips = np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1.0, 1.0)
    return q * np.concatenate([[1.0], np.cumprod(flips)])[:, None]


def _mean(q: np.ndarray) -> np.ndarray:
    """The mean of quaternions near each other (each on the first one's side), made unit."""
    q = np.asarray(q, float)
    q = q * np.where(q @ q[0] < 0, -1.0, 1.0)[:, None]
    m = q.mean(axis=0)
    return m / np.linalg.norm(m)


def _apart(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """How far (radians) unit quaternions `q` are turned from `r`."""
    return 2 * np.arccos(np.clip(np.abs(np.sum(q * r, axis=-1)), 0.0, 1.0))


@dataclass(frozen=True)
class Track:
    """Where a frame is over time: `seconds` (N, ascending), `positions` (N x 3, m) and
    `rotations` (N x 4, w x y z, unit)."""

    seconds: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray

    def at(self, seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Positions and rotations at `seconds`, each a straight line between the samples either
        side (held at the ends)."""
        seconds = np.asarray(seconds, float)
        rotation = _unflipped(self.rotations)
        position = np.stack(
            [np.interp(seconds, self.seconds, self.positions[:, i]) for i in range(3)], -1
        )
        turned = np.stack([np.interp(seconds, self.seconds, rotation[:, i]) for i in range(4)], -1)
        return position, turned / np.linalg.norm(turned, axis=-1, keepdims=True)

    def moved(self, position: np.ndarray, rotation: np.ndarray) -> Track:
        """The frame at `position`, turned by `rotation`, in this one's frame, over the same
        instants."""
        p, q = compose(self.positions, self.rotations, position, rotation)
        return Track(self.seconds, p, q)

    def twist(self) -> tuple[np.ndarray, np.ndarray]:
        """Its velocity (m/s) and angular velocity (rad/s) at each sample, both in its own
        frame, from its neighbours either side (one side at the ends)."""
        if len(self.seconds) < 2:
            zero = np.zeros((len(self.seconds), 3))
            return zero, zero
        velocity = np.gradient(np.asarray(self.positions, float), self.seconds, axis=0)
        q = _unflipped(self.rotations)
        turning = np.gradient(q, self.seconds, axis=0)
        angular = 2 * multiply(conjugate(q), turning)[:, 1:]
        return rotate(conjugate(q), velocity), angular


@dataclass(frozen=True)
class Fixed:
    """Where a frame sits on the one that carries it, for good: `parent`, its `position` (3, m)
    and `rotation` (4, w x y z) in the parent's frame, and `spread`, the most it was measured
    away from that (metres, radians)."""

    parent: str
    position: np.ndarray
    rotation: np.ndarray
    spread: tuple[float, float] = (0.0, 0.0)


@dataclass
class Tree:
    """Frames fixed on others (`fixed`, by name) and frames moving on their own in the world
    (`moving`, by name): every frame is one or the other."""

    moving: dict[str, Track] = field(default_factory=dict)
    fixed: dict[str, Fixed] = field(default_factory=dict)

    def root(self, name: str) -> str:
        """The moving frame `name` rides on (itself when it moves on its own)."""
        while name in self.fixed:
            name = self.fixed[name].parent
        return name

    def on_root(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Where `name` sits on its root: position and rotation, composed down the tree."""
        p, q = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        while name in self.fixed:
            f = self.fixed[name]
            p, q = compose(f.position, f.rotation, p, q)
            name = f.parent
        return p, q

    def children(self, name: str) -> list[str]:
        """The frames fixed straight on `name`, in the order they were given."""
        return [n for n, f in self.fixed.items() if f.parent == name]

    def world(self, name: str, seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where `name` is at `seconds`: its root's track there, composed with where it sits."""
        p, q = self.moving[self.root(name)].at(seconds)
        return compose(p, q, *self.on_root(name))


def _shared(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices into `a` and `b` (seconds, ascending) of the instants both have."""
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    after = np.searchsorted(b, a).clip(0, len(b) - 1)
    before = (after - 1).clip(0)
    nearer = np.where(np.abs(b[before] - a) < np.abs(b[after] - a), before, after)
    same = np.abs(b[nearer] - a) <= SAME
    return np.flatnonzero(same), nearer[same]


def fixed_on(
    name: str, parent: Track, child: Track, near: float = NEAR, turned: float = TURNED
) -> Fixed | None:
    """Where `child` sits on `parent` (named `name`) when it sits there for good (the module
    says how that is judged), else None."""
    i, j = _shared(child.seconds, parent.seconds)
    if len(i) >= 2:
        p, q = parent.positions[j], parent.rotations[j]
        cp, cq, scale = child.positions[i], child.rotations[i], 1.0
    else:
        within = (child.seconds >= parent.seconds[0]) & (child.seconds <= parent.seconds[-1])
        if within.sum() < 2:
            return None
        p, q = parent.at(child.seconds[within])
        cp, cq, scale = child.positions[within], child.rotations[within], LOOSER
    back = conjugate(q)
    position = rotate(back, np.asarray(cp, float) - p)
    rotation = multiply(back, cq)
    mean_p, mean_q = position.mean(axis=0), _mean(rotation)
    off = float(np.linalg.norm(position - mean_p, axis=1).max())
    off_turned = float(_apart(rotation, mean_q).max())
    if off > near * scale or off_turned > turned * scale:
        return None
    return Fixed(name, mean_p, mean_q, (off, off_turned))


def _ridden(name: str, tree: Tree, tracks: Mapping[str, Track]) -> Track:
    """Moving frame `name` at every instant it or any frame riding on it was sampled: its own
    sample at an instant first, else the first rider's (in `tracks`' order), undone."""
    riders = [n for n in tracks if n != name and n in tree.fixed and tree.root(n) == name]
    sources = [tracks[name]] if name in tracks else []
    for rider in riders:
        sources.append(tracks[rider].moved(*invert(*tree.on_root(rider))))
    seconds = np.concatenate([s.seconds for s in sources])
    order = np.argsort(seconds, kind="stable")  # an instant's first source first
    seconds = seconds[order]
    keep = np.concatenate([[True], np.diff(seconds) > SAME])
    positions = np.concatenate([s.positions for s in sources])[order][keep]
    rotations = np.concatenate([s.rotations for s in sources])[order][keep]
    return Track(seconds[keep], positions, rotations)


def tree(
    tracks: Mapping[str, Track],
    parents: Mapping[str, str | None],
    near: float = NEAR,
    turned: float = TURNED,
) -> Tree:
    """`tracks` (by name) as a tree: each frame fixed on the one `parents` says may carry it,
    where it sits there for good (within `near` m and `turned` radians), else moving on its own;
    each moving frame at every instant any frame riding on it was sampled."""
    out = Tree()
    for name, parent in parents.items():
        if parent is None or parent == name or name not in tracks or parent not in tracks:
            continue
        on = parent
        while on in out.fixed and on != name:  # none fixed on what is fixed on it
            on = out.fixed[on].parent
        if on == name:
            continue
        if (got := fixed_on(parent, tracks[parent], tracks[name], near, turned)) is not None:
            out.fixed[name] = got
    for name in tracks:
        if name not in out.fixed:
            out.moving[name] = _ridden(name, out, tracks)
    return out
