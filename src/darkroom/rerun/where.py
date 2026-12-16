"""Where things are in a recording: a pose over time (`Pose`), or fixed on a body that carries
them (`Mounted`), as Rerun's transforms; and how what goes on over time is sent (`_pieces`,
`_times`).

A pose over time is one transform from its parent entity's frame at each of its instants, Rerun
holding each until the next. Something mounted on a body is one static transform from the body's
frame (`parent_frame`, the body entity's own: `tf#/world/bodies/<body>`), wherever its entity
is: it moves with the body, never a step behind it, as a fixed joint does in a tf tree.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import rerun as rr

TIMELINE = "time"
#: Rerun draws axes on whatever has a transform unless told not to: a pole of sensors would be
#: a thicket of them.
NO_AXES = rr.TransformAxes3D(0.0)


@dataclass(frozen=True)
class Pose:
    """Where something is over time: `seconds` (N), `positions` (N x 3) and its turn as
    quaternions (N x 4, w x y z)."""

    seconds: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray


@dataclass(frozen=True)
class Mounted:
    """Where something sits on a body that carries it (`Recording.body`), for good: `on`, the
    body's name, and its `position` (3) and `quaternion` (4, w x y z) in the body's frame."""

    on: str
    position: np.ndarray
    quaternion: np.ndarray


#: Where something is: over time, or fixed on a body.
Where = Pose | Mounted


def _part(name: str) -> str:
    """`name` as one part of an entity path: anything but letters, digits, `-` and `_` as `_`."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(name)) or "_"


def body_entity(name: str) -> str:
    """The entity of the body `name` (`Recording.body`)."""
    return f"world/bodies/{_part(name)}"


#: Seconds of data a chunk holds: a viewer streaming a recording from a catalog waits for a
#: whole chunk before it shows any of it. Video in pieces this long, each from a keyframe.
SLICE, VIDEO_PIECE = 10.0, 2.0


def _pieces(seconds, every: float, starts=None) -> list[slice]:
    """`seconds` (ascending) in slices each at least `every` s long (the last as long as is left),
    each starting only where `starts` (booleans, one each) says it may: a video's keyframes."""
    seconds = np.asarray(seconds, float)
    if not len(seconds):
        return []
    cuts = [0]
    allowed = (
        np.flatnonzero(np.asarray(starts, bool)) if starts is not None else range(len(seconds))
    )
    for i in allowed:
        if i > cuts[-1] and seconds[i] - seconds[cuts[-1]] >= every:
            cuts.append(int(i))
    cuts.append(len(seconds))
    return [slice(a, b) for a, b in itertools.pairwise(cuts)]


def _utc(start: datetime) -> np.datetime64:
    """`start` in UTC, to the nanosecond: one with a time zone turned to UTC, one without
    taken to be UTC already (as `datetime.timestamp` would not: it takes local time)."""
    if start.tzinfo is not None:
        start = start.astimezone(UTC).replace(tzinfo=None)
    return np.datetime64(start, "ns")


def _stamps(start_utc: datetime, seconds) -> np.ndarray:
    """`seconds` after `start_utc` as UTC instants, each to the nearest nanosecond."""
    ns = np.round(np.asarray(seconds, float) * 1e9).astype(np.int64)
    return _utc(start_utc) + ns.astype("timedelta64[ns]")


def _times(seconds: np.ndarray, start_utc: datetime | None) -> list[rr.TimeColumn]:
    seconds = np.asarray(seconds, float)
    if start_utc is None:
        return [rr.TimeColumn(TIMELINE, duration=seconds)]
    return [rr.TimeColumn(TIMELINE, timestamp=_stamps(start_utc, seconds))]


def _xyzw(wxyz: np.ndarray) -> np.ndarray:
    wxyz = np.asarray(wxyz, float)
    return np.concatenate([wxyz[..., 1:], wxyz[..., :1]], axis=-1)


def on_body(
    stream: rr.RecordingStream,
    entity: str,
    where: Where,
    start_utc: datetime | None,
    axes: float = 0.0,
) -> None:
    """`entity` placed where `where` says: its axes drawn `axes` m long (0: none); a pose's
    transforms in slices of `SLICE` s; a mount's one static transform from its body's frame."""
    stream.log(entity, rr.TransformAxes3D(axes) if axes else NO_AXES, static=True)
    if isinstance(where, Mounted):
        stream.log(
            entity,
            rr.Transform3D(
                translation=np.asarray(where.position, float),
                quaternion=rr.Quaternion(xyzw=_xyzw(where.quaternion)),
                parent_frame=f"tf#/{body_entity(where.on)}",
            ),
            static=True,
        )
        return
    seconds = np.asarray(where.seconds, float)
    at, turned = np.asarray(where.positions, float), _xyzw(where.quaternions)
    for part in _pieces(seconds, SLICE):
        stream.send_columns(
            entity,
            indexes=_times(seconds[part], start_utc),
            columns=rr.Transform3D.columns(translation=at[part], quaternion=turned[part]),
        )
