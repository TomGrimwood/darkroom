"""Sensor data as one Rerun recording, laid out to be looked at: a map building up in 3D beside the
cameras, the map and plots below, and lanes of what was going on.

    from darkroom.rerun import record
    rec = record.Recording(app_id="survey")
    rec.carrier("pole", record.Pose(seconds, positions, quaternions))
    rec.camera("front", seconds, jpgs, record.Lens(fx, fy, cx, cy, width, height), pose=...)
    rec.lidar("mlxs", scan_seconds, load_scan, shown=True)
    rec.imu("imu", seconds, accel, gyro)
    rec.gnss("rtk", seconds, sigma=..., quality=...)
    rec.states("action", [(0.0, 60.0, "calibrating"), (60.0, 75.0, "walking")])
    rec.write("survey.rrd")

Plain data in (numpy arrays, file paths, callables that load a scan): nothing here knows where
the data came from. Everything is optional: a recording has what was added to it and its
layout shows only that (no cameras: no camera views; no GNSS: no map; no states: no lanes).
Adding is cheap; `write` reads the frames and scans as it writes them.

What a recording holds (time is `time`, seconds from the start, unless `start_utc` is given):

- `world/<carrier>`: what carries the sensors (its truth antenna), a labelled point, and its
  path (`world/paths/<carrier>`); points carried with it (a pole's tip) the same, in their colour.
- `world/bodies/<name>`: what carries the sensors (a pole), riding where it is, as a mesh when
  it has one.
- `world/sensors/<name>`: each sensor where it is; no axes drawn on any of them. Where it is is
  a `Pose` over time, or where it is `Mounted` on a body, for good: one static transform from
  the body's frame, so it moves with the body at the body's rate, never a step behind it
  (`where`). A carrier, a camera, a lidar, an IMU or an antenna may be mounted so.
- A camera at `world/sensors/<name>/image`: its pinhole and its frames as AV1 video
  (`video`), encoded once and kept beside the frames; segmented, each frame's classes over it
  (`…/image/segments`), by the recording's one table of classes (`world`'s annotation context).
- A lidar, one tree to show or hide as one: its map at `world/scans/<name>`, every
  so-manyth point (`MAP_POINTS` in all) put where it was fired, coloured by height (or by the
  class of what it hit), shown from the
  start to the time cursor, so it builds up (or, `lidars="live"`, its last scan at the cursor,
  every point); the lidar itself where it is under it
  (`world/scans/<name>/sensor`), and what one that does not spin sees (`…/sensor/fov`).
- `imu/<name>/accel`, `imu/<name>/gyro`: x, y, z each; for an IMU with errors, how far off its
  truth they are too (`accel_error` in mg, `gyro_error` in deg/h).
- `gnss/<name>/sky_percent`: how much of its antenna's view was open sky, percent, as a plot;
  the sky its antenna saw at each fix (`gnss/<name>/sky`: white open sky, grey leaves, black
  blocked).
- Everything over time is sent in slices of `SLICE` s, video in pieces of `VIDEO_PIECE` s from
  a keyframe: a viewer streaming it from a catalog shows each as it comes.
- `states/<lane>`: a lane each (`rr.StateChange`), shown in one state timeline.
- `world/scenery/<name>`: meshes of the place, in one colour each.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from . import layout, video
from .layout import Holds
from .where import (
    NO_AXES,
    SLICE,
    TIMELINE,
    VIDEO_PIECE,
    Mounted,
    Pose,
    Where,
    _part,
    _pieces,
    _stamps,
    _times,
    _xyzw,
    body_entity,
    on_body,
)

#: Told how far a recording's `write` has got: (step, share of it done, 0 to 1, or None).
Progress = video.Progress
__all__ = [
    "LIDARS",
    "MAP_POINTS",
    "Lens",
    "Mounted",
    "Pose",
    "Progress",
    "Recording",
    "Where",
    "video",
]

#: The most points of a lidar's that its map is made of: every so-manyth, so that a long recording's worth
#: of scans (tens of millions of points) still draws at once.
MAP_POINTS = 1_000_000
#: How a recording's lidars are shown (`Recording`'s `lidars`).
LIDARS = ("map", "live")
#: Scans sent at once; how big a point is drawn (negative: on screen, in UI points).
CHUNK, RADIUS = 32, -1.5
#: Heights a lidar's colours run between: these percentiles of its map's.
HEIGHTS = (2.0, 98.0)
POINT = 0.03
#: The truth antenna's colour, a pole tip's, and a carried pole's.
APC, TIP, POLE = (255, 170, 0), (0, 200, 255), (200, 200, 210, 110)
#: How far out a field of view's outline is drawn (m).
REACH = 2.0
#: Colours for lanes' states and series, in turn.
PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
    (140, 86, 75), (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207),
]  # fmt: skip
#: A GNSS fix quality's colour where it is one of these (else the palette's).
QUALITY_COLOURS = {
    "RTK fixed": (44, 160, 44),
    "RTK float": (255, 187, 0),
    "single": (255, 127, 14),
    "DGPS": (23, 190, 207),
    "none": (150, 150, 150),
}


@dataclass(frozen=True)
class Lens:
    """A pinhole: focal lengths and principal point in pixels, the picture's size. `axes`: how
    the camera looks (`rr.ViewCoordinates`'s names): RUB for a USD camera, RDF for OpenCV's.
    `extra`: what else to keep with it (a distortion the pinhole does not draw, say)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    axes: str = "RUB"
    extra: Mapping[str, Any] = field(default_factory=dict)


#: A mg in m/s², a deg/h in rad/s: an IMU's errors are plotted in them.
MG_DEG_H = (9.80665e-3, np.pi / 180 / 3600)


def _mesh(
    vertices: np.ndarray, triangles: np.ndarray, normals: np.ndarray | None, colour: Sequence[int]
) -> rr.Mesh3D:
    """Triangles in one colour (RGB, or RGBA)."""
    rgba = [c / 255 for c in colour][:4]
    return rr.Mesh3D(
        vertex_positions=np.asarray(vertices, np.float32),
        triangle_indices=np.asarray(triangles, np.uint32),
        vertex_normals=None if normals is None else np.asarray(normals, np.float32),
        albedo_factor=rgba + [1.0] * (4 - len(rgba)),
    )


def _height_colours(z: np.ndarray, low: float, high: float) -> np.ndarray:
    """Heights as colours: blue low through green to red high (Turbo-like), uint8 RGB."""
    t = np.clip((z - low) / max(high - low, 1e-6), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * t - 1), 0, 1)
    return (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)


def _outline(seen: tuple[float, float, float, float], reach: float = REACH) -> list[np.ndarray]:
    """A field of view (degrees: least and greatest azimuth, elevation) as lines out to `reach` m in
    the sensor's axes (+X ahead, +Z up): its four corners from the sensor and the arcs between."""
    left, right, low, high = np.radians(seen)

    def out(azimuth, elevation):
        level = np.cos(elevation)
        return reach * np.stack(
            [level * np.cos(azimuth), level * np.sin(azimuth), np.sin(elevation)], -1
        )

    sweep = np.linspace(0, 1, 25)
    across, up = left + (right - left) * sweep, low + (high - low) * sweep
    corners = [out(np.array(a), np.array(e)) for a in (left, right) for e in (low, high)]
    return [
        *(np.array([[0.0, 0.0, 0.0], c]) for c in corners),
        *(out(across, np.full_like(across, e)) for e in (low, high)),
        *(out(np.full_like(up, e), up) for e in (left, right)),
    ]


def _colours(labels: Sequence[str], given: Mapping[str, Sequence[int]] | None) -> list[tuple]:
    out = []
    for i, label in enumerate(labels):
        if given and label in given:
            out.append(tuple(given[label]))
        elif label in QUALITY_COLOURS:
            out.append(QUALITY_COLOURS[label])
        else:
            out.append(PALETTE[i % len(PALETTE)])
    return out


class Recording:
    """A recording being put together: add what there is, then `write` it."""

    def __init__(
        self,
        app_id: str = "sensors",
        start_utc: datetime | None = None,
        up: str = "Z",
        name: str | None = None,
        properties: Mapping[str, Any] | None = None,
        video_codec: str = "av1",
        lidars: str = "map",
    ):
        """`app_id`: recordings sharing one share a saved layout. `name`: the recording's, as
        a catalog lists it; `properties`: what a catalog's table shows of it (plain values).
        `video_codec`: the cameras' ("av1", decoded in the viewer; "h264", by FFmpeg).
        `lidars`: how lidars are shown: "map", a map building up from the start to the time
        cursor, every so-manyth point; "live", each lidar's last scan at the cursor, whole."""
        if video_codec not in video.KEPT_AS:
            raise ValueError(
                f"video_codec is one of {', '.join(video.KEPT_AS)}, not {video_codec!r}."
            )
        if lidars not in LIDARS:
            raise ValueError(f"lidars is one of {', '.join(LIDARS)}, not {lidars!r}.")
        self.lidars = lidars
        self.video_codec = video_codec
        self.app_id, self.start_utc, self.up = app_id, start_utc, up.upper()
        self.name, self.properties = name, dict(properties or {})
        self._items: list[Callable[[rr.RecordingStream], None]] = []
        #: Those of `_items` that take a while (a camera's video, a lidar's map): each an
        #: equal share of how far `write` has got.
        self._slow: list[Callable[[rr.RecordingStream], None]] = []
        self.holds = Holds()
        self.said: list[str] = []
        #: What segmented pictures and points are of (`classes`): class k is `labels[k]`.
        self.labels: list[str] = []
        #: Told how far the item `write` is at has got: (step, share of it done).
        self._tell: video.Progress = lambda step, done: None

    def _at(self, stream: rr.RecordingStream, seconds: float) -> None:
        """Log what follows at `seconds` from the start."""
        if self.start_utc is None:
            stream.set_time(TIMELINE, duration=seconds)
        else:
            stream.set_time(TIMELINE, timestamp=_stamps(self.start_utc, [seconds])[0])

    # What there is ------------------------------------------------------------------------

    def _pose(self, entity: str, where: Where, axes: float = 0.0) -> None:
        self._items.append(lambda stream: on_body(stream, entity, where, self.start_utc, axes))

    def carrier(
        self,
        name: str,
        pose: Pose,
        colour: Sequence[int] = (255, 255, 255),
        mounted: Mounted | None = None,
    ) -> None:
        """What carries the sensors (a pole's truth antenna, a vehicle), or a point carried with it
        (the pole's tip): where it is, a point, and its path (`pose`'s), in `colour`. `mounted`:
        where it sits on a body, for good, which places it rather than `pose`."""
        name = _part(name)
        self.holds.carriers.append(name)
        self._pose(f"world/{name}", mounted or pose)

        def log(stream: rr.RecordingStream) -> None:
            stream.log(
                f"world/{name}/point",
                rr.Points3D(
                    [[0, 0, 0]], radii=POINT, colors=tuple(colour)
                ),  # no name tag in the view
                static=True,
            )
            stream.log(
                f"world/paths/{name}",
                rr.LineStrips3D([np.asarray(pose.positions, float)], colors=tuple(colour)),
                static=True,
            )

        self._items.append(log)

    def body(
        self,
        name: str,
        pose: Where,
        vertices: np.ndarray | None = None,
        triangles: np.ndarray | None = None,
        normals: np.ndarray | None = None,
        colour: Sequence[int] = POLE,
        axes: float = 0.0,
    ) -> None:
        """A body (a pole that carries sensors, a machine's part), riding where it is
        (`world/bodies/<name>`), what is `Mounted` on it with it; as a mesh in its own frame,
        when it has one, in `colour` (RGBA); its axes drawn `axes` m long (0: none)."""
        self._pose(body_entity(name), pose, axes)
        if vertices is None or triangles is None or not len(vertices) or not len(triangles):
            return

        def log(stream: rr.RecordingStream) -> None:
            stream.log(
                f"{body_entity(name)}/model",
                _mesh(vertices, triangles, normals, colour),
                static=True,
            )

        self._items.append(log)

    def classes(
        self, labels: Sequence[str], colours: Mapping[str, Sequence[int]] | None = None
    ) -> None:
        """What a camera's `segments` and a lidar's `classes` are of, one table for all of them
        (`world`'s annotation context): class k is `labels[k]`, in its colour in `colours`
        (RGB), else the palette's. Class 0 is nothing labelled: clear in a picture, unseen."""
        self.labels = list(labels)
        tints = _colours(self.labels, colours)
        infos = [
            rr.AnnotationInfo(
                id=k, label=label or "unlabelled", color=(0, 0, 0, 0) if k == 0 else tint
            )
            for k, (label, tint) in enumerate(zip(self.labels, tints, strict=True))
        ]
        self._items.append(
            lambda stream: stream.log("world", rr.AnnotationContext(infos), static=True)
        )

    def sensor(self, name: str, pose: Where) -> None:
        """A sensor where it is (`world/sensors/<name>`), over time or mounted on a body: no
        axes, no path."""
        name = _part(name)
        self._pose(f"world/sensors/{name}", pose)

    def camera(
        self,
        name: str,
        seconds: np.ndarray,
        frames: Sequence[str | Path],
        lens: Lens,
        pose: Where | None = None,
        keep: Path | None = None,
        order: int = 2,
        keep_in: Path | None = None,
        segments: Callable[[int], np.ndarray | None] | None = None,
    ) -> None:
        """A camera's `frames` (image files, one at each of `seconds`) as AV1 video under its
        pinhole, encoded once (kept in `keep`; else in folder `keep_in` by what it was made
        from, so a camera two recordings share is encoded once; else beside the frames;
        `video.video`). Frames missing on disk
        are left out; with none, nothing is added. `order`: where its picture goes, lowest first
        (as 0 for one looking up, 1 for one looking on, 2 the rest). `segments`: frame `i`'s
        class a pixel (H x W, `classes`'), or None, drawn over its picture (`…/image/segments`)."""
        name = _part(name)
        seconds = np.asarray(seconds, float)
        found = [(t, Path(p)) for t, p in zip(seconds, frames, strict=True) if Path(p).is_file()]
        if not found:
            return
        if pose is not None:
            self.sensor(name, pose)
        self.holds.cameras.append(name)
        self.holds.order[name] = order
        entity = f"world/sensors/{name}/image"

        def log(stream: rr.RecordingStream) -> None:
            stream.log(
                entity,
                rr.Pinhole(
                    focal_length=[lens.fx, lens.fy],
                    principal_point=[lens.cx, lens.cy],
                    resolution=[lens.width, lens.height],
                    camera_xyz=getattr(rr.ViewCoordinates, lens.axes),
                    image_plane_distance=0.5,
                ),
                *([rr.AnyValues(**dict(lens.extra))] if lens.extra else []),
                static=True,
            )
            times = np.array([t for t, _ in found])
            rate = 1.0 / float(np.median(np.diff(times))) if len(times) > 1 else 15.0
            self._tell(f"encoding {name}'s video", 0.0)
            samples, keys = video.video(
                [p for _, p in found],
                rate,
                keep,
                self.video_codec,
                keep_in,
                lambda done: self._tell(f"encoding {name}'s video", done),
            )
            which = rr.VideoCodec.H264 if self.video_codec == "h264" else rr.VideoCodec.AV1
            stream.log(entity, rr.VideoStream(codec=which), static=True)
            # In pieces, each from a keyframe: a viewer streaming it shows a piece as it comes.
            shown = times[: len(samples)]
            for part in _pieces(shown, VIDEO_PIECE, starts=keys):
                stream.send_columns(
                    entity,
                    indexes=_times(shown[part], self.start_utc),
                    columns=rr.VideoStream.columns(sample=samples[part], is_keyframe=keys[part]),
                )
            self.said.append(
                f"{name}: {len(samples)} frames as {self.video_codec} ({video.codec(self.video_codec)})"
            )
            if segments is None:
                return
            made = 0
            for i, t in enumerate(seconds):
                if i % 50 == 0:
                    self._tell(f"segmenting {name}'s frames", i / len(seconds))
                if (ids := segments(i)) is None:
                    continue
                self._at(stream, float(t))
                stream.log(f"{entity}/segments", rr.SegmentationImage(ids, opacity=0.5))
                made += 1
            self.said.append(f"{name}: {made} frames segmented")

        self._items.append(log)
        self._slow.append(log)

    def lidar(
        self,
        name: str,
        seconds: np.ndarray,
        load: Callable[[int, int], np.ndarray | None],
        pose: Where | None = None,
        shown: bool = True,
        map_points: int = MAP_POINTS,
        up: int = 2,
        fov: tuple[float, float, float, float] | None = None,
        classes: Callable[[int, int], np.ndarray | None] | None = None,
        counts: Sequence[int] | None = None,
        frames: Callable[[int], tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        """A lidar's scans: scan `i`, shown from `seconds[i]`, is `load(i, every)`, its every
        so-manyth point (M x 3), or None where there is none; asked for in order.

        As a map (`lidars="map"`), its points are the world's, put where they were fired, kept
        from the start to the time cursor: every so-manyth, `map_points` at most in all (judged
        from `counts`, each scan's points, else from a sample of the scans). Live, every point of
        the scan at the cursor; with `frames`, in the frame it was measured in, as a lidar's
        driver gives it: scan `i`'s `frames(i)` (position, quaternion w x y z: that frame in the
        world's, the lidar's pose at the scan's stamp, `…/scan`), as a tf lookup at a cloud's
        stamp places it.

        Coloured by height along axis `up` (the first scans' spread), or with `classes` (scan `i`'s
        class a point, `classes`', as `load` gives them) by what each point hit. `shown`: whether
        the lidar is on when the recording opens. With its `pose`, the lidar itself (`…/sensor`),
        and with `fov` (degrees: least and greatest azimuth, elevation, for one that does not
        spin) what it sees, outlined out to `REACH` m (`…/sensor/fov`): shown or hidden as one."""
        name = _part(name)
        seconds = np.asarray(seconds, float)
        if not len(seconds):
            return
        if pose is not None:
            self._pose(f"world/scans/{name}/sensor", pose)
            if fov is not None:
                outline = _outline(fov)
                self._items.append(
                    lambda stream: stream.log(
                        f"world/scans/{name}/sensor/fov", rr.LineStrips3D(outline), static=True
                    )
                )
        self.holds.lidars[name] = shown
        live = self.lidars == "live"
        posed = frames if live else None  # live, each scan in the lidar's frame where it was
        framed = posed is not None
        entity = f"world/scans/{name}/scan" if framed else f"world/scans/{name}"

        def log(stream: rr.RecordingStream) -> None:
            if live:
                every = 1
            else:
                if counts is not None:
                    total = float(np.sum(counts))
                else:  # a sample of the scans: how many points there are
                    picks = np.linspace(0, len(seconds) - 1, min(40, len(seconds))).astype(int)
                    sample = [load(int(i), 1) for i in np.unique(picks)]
                    sizes = [len(s) for s in sample if s is not None]
                    total = float(np.mean(sizes)) * len(seconds) if sizes else 0.0
                every = max(1, int(np.ceil(total / map_points)))
            stream.log(entity, rr.Points3D.from_fields(radii=RADIUS), static=True)
            if framed:
                stream.log(entity, NO_AXES, static=True)
            low = high = None
            kept = 0
            for begin in range(0, len(seconds), CHUNK):
                self._tell(f"mapping {name}'s scans", begin / len(seconds))
                times, points, sizes, kinds, at, turned = [], [], [], [], [], []
                for i in range(begin, min(begin + CHUNK, len(seconds))):
                    scan = load(i, every)
                    if scan is None:
                        continue
                    some = np.asarray(scan, np.float32).reshape(-1, 3)
                    times.append(seconds[i])
                    points.append(some)
                    sizes.append(len(some))
                    if classes is not None:
                        got = classes(i, every)
                        kinds.append(np.zeros(len(some), np.uint16) if got is None else got)
                    if posed is not None:
                        position, quaternion = posed(i)
                        at.append(position)
                        turned.append(quaternion)
                if not times:
                    continue
                index = _times(np.array(times), self.start_utc)
                if framed:  # each scan's frame, at the same time as its points
                    stream.send_columns(
                        entity,
                        indexes=index,
                        columns=rr.Transform3D.columns(
                            translation=np.asarray(at, float), quaternion=_xyzw(np.asarray(turned))
                        ),
                    )
                cloud = np.concatenate(points)
                if classes is not None:
                    columns = rr.Points3D.columns(positions=cloud, class_ids=np.concatenate(kinds))
                else:
                    if low is None and len(cloud):  # the first scans' heights
                        low, high = np.percentile(cloud[:, up], HEIGHTS)
                    tint = _height_colours(cloud[:, up], low or 0.0, high or 1.0)
                    columns = rr.Points3D.columns(positions=cloud, colors=tint)
                stream.send_columns(entity, indexes=index, columns=columns.partition(sizes))
                kept += len(cloud)
            self.said.append(
                f"{name}: {kept / 1e6:.2f} M points, a scan at a time"
                + (" in its own frame" if framed else "")
                if live
                else f"{name}: a map of {kept / 1e6:.2f} M points (every {every})"
            )

        self._items.append(log)
        self._slow.append(log)

    def imu(
        self,
        name: str,
        seconds: np.ndarray,
        accel: np.ndarray | None = None,
        gyro: np.ndarray | None = None,
        pose: Where | None = None,
        truth: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """An IMU's specific force (m/s^2) and angular rate (rad/s), N x 3 each, either; with
        `truth` (its true accel and gyro), how far off it they are too, in mg and deg/h."""
        name = _part(name)
        if accel is None and gyro is None:
            return
        if pose is not None:
            self.sensor(name, pose)
        self.holds.imus.append(name)
        parts = [("accel", accel), ("gyro", gyro)]
        if truth is not None:
            self.holds.imu_errors.append(name)
            for part, got, true, unit in zip(
                ("accel", "gyro"), (accel, gyro), truth, MG_DEG_H, strict=True
            ):
                if got is not None:
                    parts.append((f"{part}_error", (np.asarray(got) - true) / unit))

        def log(stream: rr.RecordingStream) -> None:
            for part, values in parts:
                if values is None:
                    continue
                entity = f"imu/{name}/{part}"
                stream.log(
                    entity,
                    rr.SeriesLines(
                        names=["x", "y", "z"], colors=PALETTE[3:4] + PALETTE[2:3] + PALETTE[0:1]
                    ),
                    static=True,
                )
                values = np.asarray(values, float)
                for part in _pieces(seconds, SLICE):
                    stream.send_columns(
                        entity,
                        indexes=_times(seconds[part], self.start_utc),
                        columns=rr.Scalars.columns(scalars=values[part]),
                    )

        self._items.append(log)

    def gnss(
        self,
        name: str,
        seconds: np.ndarray,
        pose: Where | None = None,
        sky: Sequence[str | Path] | None = None,
        open_sky: np.ndarray | None = None,
    ) -> None:
        """A GNSS antenna: how much of its view was open sky at each fix (`open_sky`, 0 to 1),
        as a plot in percent; `sky`, the sky its antenna saw at each fix (image files, one a
        fix; missing ones left out). Its fixes themselves are not drawn: the recording draws
        the truth's path."""
        name = _part(name)
        seconds = np.asarray(seconds, float)
        if not len(seconds):
            return
        if pose is not None:
            self.sensor(name, pose)
        self.holds.gnsss[name] = {"sky": open_sky is not None}

        shots = [
            (t, Path(p)) for t, p in zip(seconds, sky or [], strict=False) if Path(p).is_file()
        ]
        if shots:
            self.holds.skies.append(name)

        def log(stream: rr.RecordingStream) -> None:
            if shots:
                entity = f"gnss/{name}/sky"
                when = np.array([t for t, _ in shots])
                blobs = [p.read_bytes() for _, p in shots]
                for part in _pieces(when, SLICE):
                    stream.send_columns(
                        entity,
                        indexes=_times(when[part], self.start_utc),
                        columns=rr.EncodedImage.columns(
                            blob=blobs[part.start : part.stop],
                            media_type=["image/png"] * len(blobs[part]),
                        ),
                    )
            if open_sky is not None:
                entity = f"gnss/{name}/sky_percent"
                stream.log(
                    entity, rr.SeriesLines(names=["open sky"], colors=PALETTE[0:1]), static=True
                )
                values = np.asarray(open_sky, float) * 100.0
                for part in _pieces(seconds, SLICE):
                    stream.send_columns(
                        entity,
                        indexes=_times(seconds[part], self.start_utc),
                        columns=rr.Scalars.columns(scalars=values[part]),
                    )

        self._items.append(log)

    def states(
        self,
        lane: str,
        spans: Sequence[tuple[float, float, str]],
        colours: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        """A lane of states: each (start, end, label) in seconds; between spans, none. With no
        spans, nothing is added."""
        spans = sorted((float(a), float(b), str(s)) for a, b, s in spans if b > a)
        if not spans:
            return
        self.holds.lanes.append(lane)
        entity = f"states/{_part(lane)}"

        def log(stream: rr.RecordingStream) -> None:
            labels = list(dict.fromkeys(s for _, _, s in spans))
            stream.log(
                entity,
                rr.StateConfiguration(
                    values=labels, labels=labels, colors=_colours(labels, colours)
                ),
                static=True,
            )
            times, states = [], []
            for i, (a, b, s) in enumerate(spans):
                times.append(a)
                states.append(s)
                following = spans[i + 1][0] if i + 1 < len(spans) else None
                if following is None or following > b + 1e-6:
                    times.append(b)
                    states.append(None)
            for t, s in zip(times, states, strict=True):
                self._at(stream, t)
                # A cleared state is none: a gap in the lane.
                stream.log(
                    entity,
                    rr.StateChange(state=s)
                    if s is not None
                    else rr.StateChange.from_fields(clear_unset=True),
                )

        self._items.append(log)

    def mesh(
        self,
        name: str,
        vertices: np.ndarray,
        triangles: np.ndarray,
        colour: Sequence[int] = (150, 150, 150),
        normals: np.ndarray | None = None,
    ) -> None:
        """A mesh of the place (`world/scenery/<name>`), in one colour, for good."""
        name = _part(name)
        if not len(vertices) or not len(triangles):
            return
        self.holds.meshes.append(name)

        def log(stream: rr.RecordingStream) -> None:
            stream.log(
                f"world/scenery/{name}", _mesh(vertices, triangles, normals, colour), static=True
            )

        self._items.append(log)

    # Writing ------------------------------------------------------------------------------

    def blueprint(self) -> rrb.Blueprint:
        """The layout, of what was added (`layout.blueprint`)."""
        return layout.blueprint(self.holds, self.lidars)

    def write(
        self, out: str | Path, overwrite: bool = False, on_progress: video.Progress | None = None
    ) -> Path:
        """Write everything added as the recording `out`. Returns it. `on_progress` is told
        each step as it goes, with how much of the whole recording is written: (step, share),
        its slow parts (a camera's video, a lidar's map) each an equal share, the rest none."""
        out = Path(out)
        if out.exists() and not overwrite:
            raise FileExistsError(f"{out} exists: not written over.")
        stream = rr.RecordingStream(self.app_id)
        stream.save(str(out), default_blueprint=self.blueprint())
        self.send(stream, on_progress)
        stream.flush()
        stream.disconnect()
        return out

    def send(self, stream: rr.RecordingStream, on_progress: video.Progress | None = None) -> None:
        """Everything added, sent to `stream`: its name, its properties, its items in turn."""
        told = on_progress or (lambda step, done: None)
        parts = sum(item in self._slow for item in self._items) or 1
        if self.name:
            stream.send_recording_name(self.name)
        if self.properties:
            stream.send_property(
                "info", rr.AnyValues(**{k: v for k, v in self.properties.items() if v is not None})
            )
        stream.log(
            "world",
            rr.ViewCoordinates.RIGHT_HAND_Z_UP
            if self.up == "Z"
            else rr.ViewCoordinates.RIGHT_HAND_Y_UP,
            static=True,
        )
        for item in self._items:
            if item not in self._slow:
                item(stream)
        # The slow parts at once, a thread each (a time set is the thread's own): their work
        # is decoding scans, placing points and encoding, done outside the GIL. Each tells
        # its own share done.
        shares = [0.0] * len(self._slow)
        lock, here = threading.Lock(), threading.local()

        def tell(step: str, done: float | None) -> None:
            with lock:
                shares[here.k] = done or 0.0
                told(step, sum(shares) / parts)

        def run(k: int, item: Callable[[rr.RecordingStream], None]) -> None:
            here.k = k
            item(stream)
            tell("written", 1.0)

        self._tell = tell
        with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
            for done in [pool.submit(run, k, item) for k, item in enumerate(self._slow)]:
                done.result()
