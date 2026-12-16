"""A capture folder as one Rerun recording, laid out by `record`.

    darkroom.rerun.write("<capture>", "<capture>/capture.rrd")

What it hands `record`, from `darkroom.format` and nothing else:

- its frames as one tree (`tree`, `darkroom.mounts`): what carries the sensors (`Meta.bodies`: the
  pole) riding where it is at every instant it or anything rigid on it was sampled (a lidar's
  120 Hz among them), and each sensor and the pole's tip whose pose on it is the same throughout
  (0.1 mm, 0.001°; only on a body the capture says carries it: its prim under the body's)
  `Mounted` on it, one static transform, moving with it, never a step behind it; anything else
  (a drone's camera) where its own poses say;
- the carrier: the first GNSS antenna (`carrier_of`), else the first sensor, labelled
  "truth APC", and its path; what carries the sensors: its mesh, and its tip, labelled and with
  its path;
- the place near where the sensors went (`scenery.npz`), grey;
- every sensor where it is; a camera's frames (as AV1, kept beside them in `frames/`), its
  lens's model and distortion beside its pinhole (Rerun's draws none);
- a lidar's scans, its LAZ read straight through once (`_Scans`). As a map (`lidars="map"`),
  every so-manyth point put where the lidar was when it fired it: its scan's pose's time plus
  the point's `offset`, the lidar's pose then from its poses 120 times a second
  (`format.read_motion`). A capture made before those has its poses a scan apart, a straight line
  between them (said): a walker swaying and turning within a scan then has its points smeared
  where its renderer traced it more finely, 5 mm more (p90 12 mm) on a trajectory.
  `darkroom.add_lidar_motion` gives it the poses it was traced from.
  Live (`lidars="live"`), each scan whole as the lidar measured it, in its own frame, not
  deskewed, as its driver would publish it: under the lidar's pose at the scan's stamp, when
  its first point was fired (`_frames`), as a viewer's tf lookup at a cloud's stamp places it.
  A scan is shown at the time its last point was fired (`_ended`), not its pose's, which its
  points come 67 to 140 ms after. `shown` (default `mlxs`, else the first; a pattern, `*` every
  one, `os1_*` those it matches) on when it opens, the others a click away; with it, the lidar
  where it is (on its pole, or on its own fine poses), and what one that does not spin sees
  (its settings' `fov`); its points coloured by the class of what they hit where the capture names it;
- an IMU's specific force and angular rate; its readings with each error model's errors
  (`format.imu_errors`, "hpc1", say) as another IMU, with how far off its truth they are;
- how much of a GNSS antenna's view was open sky, as a plot in percent, and the sky it saw at
  each fix;
- the capture's lanes of what was going on (`states.json`), whichever there are;
- its time in UTC when the capture knows it (`Meta.start_utc`), else seconds from its start.

Any of it may be missing: what is not in the capture is not in the recording.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import numpy as np

from darkroom import format, mounts

from . import record
from .onto import held_cameras, hold_camera, onto

APP_ID = "darkroom"
#: The lidar shown when the recording opens, where there is one of this name.
SHOWN = "mlxs"
#: The class of a lidar's point whose prim has none.
OTHER = "other"
#: How long a body's axes are drawn when it has no mesh to show, metres.
AXES = 0.3


def _pose(poses: format.Poses) -> record.Pose:
    return record.Pose(poses.seconds, poses.position, poses.rotation)


def _held(meta: format.Meta, name: str) -> str | None:
    """The body whose prim is nearest above `name`'s (a sensor's or a body's), None if none is."""
    prim = meta.sensors[name].prim if name in meta.sensors else meta.bodies[name]
    above = [(len(p), b) for b, p in meta.bodies.items() if prim.startswith(p.rstrip("/") + "/")]
    return max(above)[1] if above else None


def tree(folder: str | Path, meta: format.Meta) -> mounts.Tree:
    """The capture's bodies and sensors as one tree (`darkroom.mounts`): each fixed on the body that
    carries it where its pose there is the same throughout; a lidar on its fine poses."""
    folder, tracks = Path(folder), {}
    for name in [*meta.bodies, *meta.sensors]:
        if (folder / name / format.POSES).is_file():
            lidar = name in meta.sensors and meta.sensors[name].kind == "lidar"
            got = (format.read_motion if lidar else format.read_poses)(folder, name)
            tracks[name] = mounts.Track(got.seconds, got.position, got.rotation)
    return mounts.tree(tracks, {n: _held(meta, n) for n in tracks})


def mounted_on(found: mounts.Tree, meta: format.Meta) -> dict[str, record.Mounted]:
    """Each body and sensor fixed on a body, as mounted on the moving body it rides on."""
    out = {}
    for name in found.fixed:
        if (body := found.root(name)) in meta.bodies:
            out[name] = record.Mounted(body, *found.on_root(name))
    return out


def carrier_of(meta: format.Meta) -> str | None:
    """What carries the sensors, to draw the one path of: the first GNSS antenna, else the first
    sensor (None with no sensors)."""
    names = list(meta.sensors)
    gnss = [n for n in names if meta.sensors[n].kind == "gnss"]
    return (gnss or names or [None])[0]


def recording(
    capture: str | Path,
    shown: str = SHOWN,
    name: str | None = None,
    properties: Mapping[str, Any] | None = None,
    video_codec: str = "av1",
    made: str | Path | None = None,
    lidars: str = "map",
    by_class: bool = True,
    colours: Mapping[str, Sequence[int]] | None = None,
    which: str = "*",
) -> record.Recording:
    """The capture folder `capture` as a `record.Recording`, ready to `write`; its cameras
    as `video_codec` ("av1", "h264"), its lidars as `lidars` ("map", "live": `record`'s),
    those `which` matches (a pattern: one capture of many lidars, a recording each of some).
    A segmented camera's classes drawn over its pictures; `by_class`, a lidar's points coloured
    by the class of what they hit where the capture names it (`format.HIT_LABELS`), else by
    height; each class in its colour in `colours` (RGB), else the palette's. `shown`: the
    lidars on when it opens, a pattern ("*" every one). `made`: its recording made already, to
    lay out anew (a camera whose frames are gone, being in its MCAP, laid out as that recording
    holds it)."""
    folder = Path(capture)
    held = held_cameras(made) if made is not None and Path(made).is_file() else []
    if not format.finished(folder):
        raise RuntimeError(f"{folder} is not a finished capture.")
    meta = format.read_meta(folder)
    kept = {n: s for n, s in meta.sensors.items() if s.kind != "lidar" or fnmatch(n, which)}
    meta = dataclasses.replace(meta, sensors=kept)
    rec = record.Recording(
        app_id=APP_ID,
        name=name or folder.name,
        properties=properties,
        video_codec=video_codec,
        start_utc=datetime.fromisoformat(meta.start_utc) if meta.start_utc else None,
        lidars=lidars,
    )
    labels, class_of = _classes(folder, meta, by_class)
    if len(labels) > 1:
        rec.classes(labels, colours)
    poses = {
        n: format.read_poses(folder, n)
        for n in meta.sensors
        if (folder / n / format.POSES).is_file()
    }
    found = tree(folder, meta)
    mounted = mounted_on(found, meta)
    carrier = carrier_of(meta)
    if carrier in poses:
        rec.carrier(carrier, _pose(poses[carrier]), colour=record.APC, mounted=mounted.get(carrier))
    for body in meta.bodies:  # the pole riding where it is; its tip, a point with its path
        if not (folder / body / format.POSES).is_file():
            continue
        if body.endswith("_tip"):
            at = _pose(format.read_poses(folder, body))
            rec.carrier(body, at, colour=record.TIP, mounted=mounted.get(body))
            continue
        if body in mounted:
            where: record.Where = mounted[body]
        else:  # at every instant it or anything on it was sampled
            moving = found.moving[body]
            where = record.Pose(moving.seconds, moving.positions, moving.rotations)
        model = format.read_mesh(folder / body / format.MODEL)
        if model is None:
            rec.body(body, where, axes=AXES)  # a machine's part, say: its axes
        else:
            rec.body(body, where, model.points, model.triangles, model.normals)
    if (place := format.read_mesh(folder / format.SCENERY)) is not None:
        rec.mesh("place", place.points, place.triangles, normals=place.normals)
    scanning = [n for n, s in meta.sensors.items() if s.kind == "lidar"]
    on = {n for n in scanning if fnmatch(n, shown)} or set(scanning[:1])
    for n, sensor in meta.sensors.items():
        pose = mounted.get(n) or (_pose(poses[n]) if n in poses else None)
        if sensor.kind == "camera" and n in poses:
            s = sensor.settings
            lens = record.Lens(
                s["fx"], s["fy"], s["cx"], s["cy"], int(s["width"]), int(s["height"]),
                axes="RUB",  # a USD camera's
                extra={
                    "lens_model": s.get("model", "opencvPinhole"),
                    "distortion": [f"{k}={v:g}" for k, v in s.get("distortion", {}).items()],
                },
            )  # fmt: skip
            frames = [format.frame_path(folder, n, i) for i in range(len(poses[n].seconds))]
            if n in held and not any(f.is_file() for f in frames):
                rec.sensor(n, mounted.get(n) or _pose(poses[n]))  # on its pole, as the rest
                hold_camera(rec, n, order=_order(n))
                continue
            # Rigs rendered together: their encodings kept in the one render's folder, by what
            # each was made from, so a camera they share is encoded once.
            together = folder.parent / format.RENDER
            rec.camera(
                n,
                poses[n].seconds,
                frames,
                lens,
                pose=pose,
                order=_order(n),
                keep_in=together / "videos" if together.is_dir() else None,
                segments=_segments(folder, n, class_of[n]) if n in class_of else None,
            )
        elif sensor.kind == "lidar" and n in poses:
            if not format.has_motion(folder, n):
                rec.said.append(
                    f"{n}: placed by its poses a scan apart (no {format.MOTION}; "
                    "darkroom.add_lidar_motion gives a capture them)"
                )
            read = _Scans(folder, n)
            live = rec.lidars == "live"
            rec.lidar(
                n,
                _ended(folder, n, poses[n]),
                _measured(read) if live else _placed(folder, n, poses[n], read),
                # The lidar on its pole, or riding its fine poses: never a scan behind it.
                pose=mounted.get(n) or _pose(format.read_motion(folder, n)),
                shown=n in on,
                fov=tuple(sensor.settings["fov"]) if "fov" in sensor.settings else None,
                classes=_hit_classes(read, class_of[n]) if n in class_of else None,
                counts=[read.counts.get(i, 0) for i in range(len(poses[n].seconds))],
                frames=_frames(folder, n, poses[n], read) if live else None,
            )
        elif sensor.kind == "imu" and (folder / n / format.IMU).is_file():
            got = format.read_arrays(folder, n, format.IMU)
            rec.imu(n, got["seconds"], got.get("accel"), got.get("gyro"), pose=pose)
            _noisy_imus(rec, folder, n, got)
        elif sensor.kind == "gnss" and (folder / n / format.GNSS).is_file():
            _gnss(rec, folder, n, pose)
        elif pose is not None:
            rec.sensor(n, pose)
    for lane, spans in format.read_states(folder).items():
        rec.states(lane, spans)
    return rec


def _noisy_imus(
    rec: record.Recording, folder: Path, name: str, truth: dict[str, np.ndarray]
) -> None:
    """IMU `name`'s readings with each noise model's noise (`format.imu_errors`) as another IMU
    ("hpc1"), with how far off its truth they are."""
    for noise in format.imu_errors(folder, name):
        got = format.read_arrays(folder, name, format.imu_with(noise))
        rec.imu(
            f"{name} {noise.upper()}",
            got["seconds"],
            got["accel"],
            got["gyro"],
            truth=(truth["accel"], truth["gyro"]),
        )


def add_imu_noise(capture: str | Path, rrd: str | Path | None = None, shown: str = SHOWN) -> Path:
    """Capture `capture`'s recording (`rrd`, else its `capture.rrd`) given its IMUs' readings
    with noise (`format.imu_errors`) and laid out as `recording` lays the capture out now. Its
    data are kept as they are (`onto`): made again, it would need the capture's
    frames, gone once in its MCAP. Done again, its noisy IMUs are written anew. Returns it."""
    folder = Path(capture)
    rrd = Path(rrd) if rrd is not None else folder / "capture.rrd"
    whole = recording(folder, shown, made=rrd)
    extra = record.Recording(app_id=APP_ID, start_utc=whole.start_utc)
    for name, sensor in format.read_meta(folder).sensors.items():
        if sensor.kind == "imu" and (folder / name / format.IMU).is_file():
            _noisy_imus(extra, folder, name, format.read_arrays(folder, name, format.IMU))
    return onto(
        rrd,
        extra,
        blueprint=whole.blueprint(),
        replace=[f"imu/{n}" for n in extra.holds.imus],
    )


class _Scans:
    """Lidar `name`'s scan `i` (`format.Scan`), or None where it has none, asked for in order
    (`Recording.lidar` asks so): its LAZ read straight through once (`format.iter_scans`, its
    decompressor given many scans at once: 25 ms a VLS-128's, where one read on its own is 88),
    the last one kept, as its points and their classes are asked for in turn. One asked for
    after it was passed is read on its own."""

    def __init__(self, folder: Path, name: str) -> None:
        self.folder, self.name = folder, name
        self.counts = format.scan_counts(folder, name)
        self._through = format.iter_scans(folder, name)
        self._next: tuple[int, format.Scan] | None = None
        self._started = False
        self._last: tuple[int, format.Scan | None] = (-1, None)

    def __call__(self, i: int) -> format.Scan | None:
        if self._last[0] != i:
            self._last = (i, self._read(i))
        return self._last[1]

    def _read(self, i: int) -> format.Scan | None:
        if i not in self.counts:
            return None
        if not self._started:
            self._started, self._next = True, next(self._through, None)
        while self._next is not None and self._next[0] < i:
            self._next = next(self._through, None)
        if self._next is not None and self._next[0] == i:
            return self._next[1]
        return format.read_scan(self.folder, self.name, i)  # passed already


def _placed(folder: Path, name: str, poses: format.Poses, read: Callable[[int], Any] | None = None):
    """Scan `i`'s every so-manyth point (`load(i, every)`) of lidar `name` (by `read`, else
    `_Scans`), each put in the world where the lidar was when it fired it: `offset` after its
    scan's pose (`poses`), by its fine poses (`format.read_motion`). Only the points kept are
    placed."""
    motion = format.read_motion(folder, name)
    read = read or _Scans(folder, name)

    def load(i: int, every: int = 1) -> np.ndarray | None:
        if (scan := read(i)) is None:
            return None
        fired = poses.seconds[i] + scan.offset[::every].astype(float)
        return motion.place(fired, scan.points[::every].astype(float))

    return load


def _measured(read: Callable[[int], Any]):
    """Scan `i`'s every so-manyth point as the lidar measured it (`load(i, every)`): in its own
    frame, as its driver gives it."""

    def load(i: int, every: int = 1) -> np.ndarray | None:
        scan = read(i)
        return None if scan is None else scan.points[::every]

    return load


def _frames(folder: Path, name: str, poses: format.Poses, read: Callable[[int], Any]):
    """Scan `i`'s frame in the world (position, quaternion w x y z; `frames(i)`): lidar
    `name`'s pose at the scan's stamp, as a tf lookup at a cloud's stamp gives it. Stamped when
    its first point was fired (its pose's time plus that point's `offset`), as a lidar's driver
    stamps a scan and `capture2mcap` stamps its `PointCloud2`."""
    motion = format.read_motion(folder, name)

    def frame(i: int) -> tuple[np.ndarray, np.ndarray]:
        scan = read(i)
        first = float(scan.offset.min()) if scan is not None and len(scan.offset) else 0.0
        position, rotation = motion.at(np.array([poses.seconds[i] + first]))
        return position[0], rotation[0]

    return frame


def _hit_classes(read: Callable[[int], Any], of: np.ndarray):
    """Scan `i`'s every so-manyth point's class (`classes(i, every)`): `of[k]` for one that
    hit the lidar's `k`th prim (`format.read_hits`), `of`'s last for one RTX did not name;
    None for a scan whose hits were not recorded."""
    table = np.asarray(of, np.uint16)

    def classes(i: int, every: int = 1) -> np.ndarray | None:
        scan = read(i)
        if scan is None or len(scan.hit) != len(scan.points):
            return None
        return table[np.minimum(scan.hit[::every], len(table) - 1)]

    return classes


def _segments(folder: Path, name: str, of: np.ndarray) -> Callable[[int], np.ndarray | None]:
    """Camera `name`'s frame `i` segmented, a pixel's label made its class `of[label]`."""
    from PIL import Image

    def segments(i: int) -> np.ndarray | None:
        file = format.segment_path(folder, name, i)
        if not file.is_file():
            return None
        return of[np.asarray(Image.open(file))]

    return segments


def _classes(
    folder: Path, meta: format.Meta, lidars: bool
) -> tuple[list[str], dict[str, np.ndarray]]:
    """The capture's classes ("" first, nothing labelled), from its cameras' segments' labels
    and, with `lidars`, the labels of the prims its lidars hit (`format.read_hit_labels`); and
    for each such sensor its labels' (or hit prims') classes in that list."""
    named: dict[str, list[str]] = {}
    for n, sensor in meta.sensors.items():
        file = folder / n / format.SEGMENTS / format.SEGMENT_LABELS
        if sensor.kind == "camera" and file.is_file():
            named[n] = json.loads(file.read_text(encoding="utf-8"))
        elif sensor.kind == "lidar" and lidars and (said := format.read_hit_labels(folder, n)):
            # A last one for the points that hit a prim RTX did not name.
            named[n] = [label or OTHER for label in said] + [OTHER]
    labels = ["", *sorted({c for got in named.values() for c in got if c})]
    number = {label: k for k, label in enumerate(labels)}
    return labels, {n: np.array([number[c] for c in got], np.uint16) for n, got in named.items()}


#: How many of a lidar's scans `_ended` reads to know how long after its pose a scan ends.
ENDS_FROM = 5


def _ended(folder: Path, name: str, poses: format.Poses) -> np.ndarray:
    """When each of lidar `name`'s scans ended: its pose's time plus its last point's `offset`,
    the time a scan is shown at, so none is seen before the lidar has fired it. A scan's points
    are fired well after its pose (RTX's clock runs ahead of the timeline; a firing pattern
    may start late in its period): 67 to 140 ms on a Reaper. The offset is the same scan to
    scan, so it is read from a few (the most of them); with none to read, the pose's time."""
    numbers = np.flatnonzero([format.has_scan(folder, name, i) for i in range(len(poses.seconds))])
    lasts = [
        float(scan.offset.max())
        for i in numbers[np.linspace(0, len(numbers) - 1, min(ENDS_FROM, len(numbers))).astype(int)]
        if len((scan := format.read_scan(folder, name, int(i))).offset)
    ]
    return poses.seconds + (max(lasts) if lasts else 0.0)


def _gnss(rec: record.Recording, folder: Path, name: str, pose: record.Where | None) -> None:
    got = format.read_arrays(folder, name, format.GNSS)
    rec.gnss(
        name,
        got["seconds"],
        pose=pose,
        sky=[format.sky_path(folder, name, i) for i in range(len(got["seconds"]))],
        open_sky=got.get("sky"),
    )


#: Cameras that look on at what carries the sensors (a drone, a follow camera), by name: their pictures come after
#: those looking up (a sky camera) and before the rest.
ONLOOKERS = ("drone", "follow")


def _order(camera: str) -> int:
    """Where a camera's picture goes: one looking up first, then one looking on, then the rest."""
    return 0 if "sky" in camera else 1 if any(o in camera for o in ONLOOKERS) else 2


def write(
    capture: str | Path,
    out: str | Path,
    shown: str = SHOWN,
    name: str | None = None,
    properties: Mapping[str, Any] | None = None,
    video_codec: str = "av1",
    on_progress: record.Progress | None = None,
    lidars: str = "map",
    by_class: bool = True,
    colours: Mapping[str, Sequence[int]] | None = None,
    which: str = "*",
) -> Path:
    """Write the capture folder `capture` as the recording `out` (not over one there). Returns it.
    `properties`: what a catalog's table shows of it; `video_codec`: its cameras' ("av1",
    "h264"); `on_progress`: told each step as it goes, (step, share of it done or None);
    `lidars`: "map" (building up) or "live" (each lidar's last scan); `shown`: the lidars on
    when it opens, a pattern ("*" every one); `which`: the lidars in it, a pattern;
    `by_class`, `colours`: lidar points coloured by class, and in what (`recording`'s)."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists: not written over.")
    made = recording(
        capture,
        shown,
        name,
        properties,
        video_codec,
        lidars=lidars,
        by_class=by_class,
        colours=colours,
        which=which,
    )
    return made.write(out, on_progress=on_progress)
