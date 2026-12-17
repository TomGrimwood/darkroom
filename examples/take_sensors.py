#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.12.*"
# dependencies = ["darkroom[rerun]", "usdsensors", "ovrtx"]
# [tool.uv.sources]
# darkroom = { git = "https://github.com/TomGrimwood/darkroom", branch = "main" }
# usdsensors = { git = "https://github.com/TomGrimwood/usdsensors", tag = "v0.1.0" }
# ovrtx = { index = "nvidia" }
# [[tool.uv.index]]
# name = "nvidia"
# url = "https://pypi.nvidia.com"
# explicit = true
# ///
"""An Ouster OS1-128 and a camera on a machine's roof in an earth-sim USD take, rendered by darkroom.

    uv run https://raw.githubusercontent.com/TomGrimwood/darkroom/main/examples/take_sensors.py \
        <take>/take.usd [--machine D71] [--window 20 25]

Needs only uv, git and the take's folder, on Linux or Windows with an RTX card: Python, darkroom,
ovrtx and the lidar come from the web, with no login and no other file of this machine.

They stand on the machine's `mount_lidar` and `mount_camera`, the sites `mount.lidar` and
`mount.camera` of its MuJoCo model: X the way each looks, Z its top. In a take with neither they
stand on a bracket half a metre ahead of the roof's front edge and over it, to see past the bonnet
and down in front of a blade: the lidar tipped 30 deg down, the camera (1440 x 1440 at 15 Hz),
under it, 25 deg. The lidar is Isaac Sim's own asset, fetched from NVIDIA. Writes
`<take>/sensors/<machine>_<time>/`: `run.usda` (the take with
the sensors on, to open in Isaac Sim) and `capture/`: the camera's frames, the lidar's scans and
`capture.rrd`, all of it and the machine moving as one Rerun recording
(`uvx --from rerun-sdk==0.46.1 rerun capture.rrd`).
"""

import argparse
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np
import usdsensors as us
from pxr import Gf, Sdf, Usd, UsdGeom
from rich.console import Console

import darkroom
import darkroom.rerun
from darkroom import events
from darkroom.board import Board, SensorRow
from darkroom.terminal import TerminalBoard

OUSTER = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/Sensors/Ouster/OS1/OS1_REV7_128ch10hz1024res.usda"

ap = argparse.ArgumentParser()
ap.add_argument("take", type=Path, help="a take folder or its take.usd")
ap.add_argument(
    "--machine", default="", help="part of its name (Ewr170, D71, m1); the first if none"
)
ap.add_argument(
    "--window", nargs=2, type=float, metavar=("START", "END"), help="seconds of the take"
)
args = ap.parse_args()
take = args.take / "take.usd" if args.take.is_dir() else args.take

stage = Usd.Stage.Open(str(take))
machines = [
    m for m in stage.GetPrimAtPath("/World/Machines").GetChildren() if m.GetChild("chassis_tilt")
]
machine = next(m for m in machines if args.machine.lower() in m.GetName().lower())
cab = machine.GetChild("slew") or machine.GetChild("chassis_tilt")


def roof(body: Usd.Prim) -> tuple[float, float, float, float, float]:
    """The roof in `body`'s frame (x0, y0, x1, y1, top): the highest upward-facing surface drawn
    of at least half a square metre, so not a beacon's top, an exhaust's or a cable."""
    t = stage.GetStartTimeCode()
    to_body = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(t).GetInverse()
    triangles = []
    for prim in Usd.PrimRange(body):
        mesh = UsdGeom.Mesh(prim)
        drawn = mesh and mesh.ComputeVisibility(t) != "invisible"  # not a collision box
        if (
            not drawn
            or mesh.ComputePurpose() != "default"
            or not (points := mesh.GetPointsAttr().Get(t))
        ):
            continue
        to = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(t) * to_body)
        p = (np.c_[np.array(points), np.ones(len(points))] @ to)[:, :3]
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        index = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        for k in range(1, counts.max() - 1):  # each face as a fan of triangles
            s = starts[counts > k + 1]
            triangles.append(p[np.stack([index[s], index[s + k], index[s + k + 1]], 1)])
    tri = np.concatenate(triangles)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    up = normal[:, 2] > 0.9 * 2 * area
    tri, area, z = tri[up], area[up], tri[up][:, :, 2].mean(1)
    for height in np.sort(z)[::-1]:
        near = (z <= height + 0.05) & (z >= height - 0.15)  # a crowned roof whole
        if area[near].sum() >= 0.5:
            lo, hi = tri[near].reshape(-1, 3).min(0), tri[near].reshape(-1, 3).max(0)
            return lo[0], lo[1], hi[0], hi[1], hi[2]
    raise SystemExit(f"{body.GetPath()}: no roof found")


def mount(name: str) -> Usd.Prim | None:
    """The machine's mount of that name, whichever of its bodies it is on."""
    return next((p for p in Usd.PrimRange(machine) if p.GetName() == name), None)


# Where the sensors stand: the end of a bracket off the roof's front edge, m. A lidar that sees
# 22.5 deg down, level on the middle of a D71's roof, had no ground in its first 8 m ahead of the
# blade; from here, tipped down, it has nearly all of it from 1 m ahead.
AHEAD, OVER = 0.5, 0.5


def stand(name: str, under: float, down: float) -> tuple[Sdf.Path, us.Pose]:
    """What a sensor rides on, and where its mount (X ahead, Z up) is on that: the machine's own,
    else the bracket's end, `under` it and tipped `down`."""
    if on := mount(name):
        return on.GetPath(), us.Pose()
    _, y0, x1, y1, top = roof(cab)
    return cab.GetPath(), us.Pose((x1 + AHEAD, (y0 + y1) / 2, top + OVER - under), (0, down, 0))


lidar_on, lidar_at = stand("mount_lidar", 0.0, 30.0)
camera_on, camera_at = stand("mount_camera", 0.15, 25.0)

out = take.parent / "sensors" / f"{machine.GetName()}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
out.mkdir(parents=True)
console = Console()
console.print(
    f"[bold]{machine.GetName()}[/] in {take}: lidar on {lidar_on.name}, {stage.GetEndTimeCode() / stage.GetTimeCodesPerSecond():.1f} s"
)
with console.status("Ouster OS1-128 from NVIDIA's Isaac assets"):
    ouster = out / Path(OUSTER).name
    urllib.request.urlretrieve(OUSTER, ouster)
lidar = us.new_rig(out / "lidar.usda")
us.add(lidar, "os1_128", us.make_sensor(out / "os1_128.usda", "lidar", ouster), lidar_at)


def camera(file: Path, size: int = 1440, hz: float = 15.0, focal: float = 12.0) -> Path:
    """A camera `size` pixels square at `hz`, 82 deg across: an OpenCV pinhole with no
    distortion, which is how a camera says its size in pixels."""
    stage = Usd.Stage.Open(str(us.make_sensor(file, "camera")))
    prim, aperture = stage.GetDefaultPrim(), 20.955
    lens = UsdGeom.Camera(prim)
    lens.GetFocalLengthAttr().Set(focal)
    lens.GetHorizontalApertureAttr().Set(aperture)
    lens.GetVerticalApertureAttr().Set(aperture)
    prim.GetAttribute("omni:sensor:tickRate").Set(hz)
    prim.AddAppliedSchema("OmniLensDistortionOpenCvPinholeAPI")
    prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token).Set("opencvPinhole")
    at = "omni:lensdistortion:opencvPinhole:"
    prim.CreateAttribute(at + "imageSize", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(size, size))
    f = focal * size / aperture
    none = dict.fromkeys(
        ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2", "s1", "s2", "s3", "s4"), 0
    )
    for name, value in ({"fx": f, "fy": f, "cx": size / 2, "cy": size / 2} | none).items():
        prim.CreateAttribute(at + name, Sdf.ValueTypeNames.Float).Set(value)
    stage.Save()
    return file


# A camera looks down its own -Z, +Y up: turned to look along its mount's X, Z up. Its tip down
# about the mount's Y comes off the first of the turns.
front = us.new_rig(out / "camera.usda")
tipped = camera_at.rotate[1]
us.add(
    front, "front", camera(out / "front.usda"), us.Pose(camera_at.translate, (90 - tipped, 0, -90))
)

run = Sdf.Layer.CreateNew(str(out / "run.usda"))
run.subLayerPaths.append(f"../../{take.name}")
run.pseudoRoot.SetInfo("upAxis", "Z"), run.pseudoRoot.SetInfo("metersPerUnit", 1.0)
run.timeCodesPerSecond, run.startTimeCode, run.endTimeCode = (
    stage.GetTimeCodesPerSecond(),
    stage.GetStartTimeCode(),
    stage.GetEndTimeCode(),
)
us.attach(run, lidar, lidar_on, "lidar")
us.attach(run, front, camera_on, "camera")
run.Save()


class Status:  # what darkroom's terminal board is drawn from, as strider's jobs give it
    kind, step, state = "capture", "starting", "running"
    board = Board()
    sensors: tuple[SensorRow, ...] = ()
    sharing: tuple[int, int] | None = None


status, screen, started = Status(), TerminalBoard(), time.perf_counter()
waiting = console.status("starting the renderer")


def shown(progress: darkroom.Progress) -> None:
    status.board.take(progress)
    status.sensors, status.sharing = status.board.rows(), status.board.sharing
    status.step = progress.step
    if not status.sensors:
        waiting.update(progress.step), waiting.start()
        return
    waiting.stop()
    screen.show(machine.GetName(), status, started)


def rrd(doing: str, done: float | None, said: str = "") -> None:
    step = events.Step("capture.rrd", "rrd", done=done, doing=doing, finished=bool(said), said=said)
    shown(darkroom.Progress("rrd", done, events.extra(step)))


try:
    capture = darkroom.capture(
        out / "run.usda",
        out / "capture",
        darkroom.Options(window=args.window, skies=False, bodies=[f"{machine.GetPath()}/*"]),
        on_progress=shown,
    )
    recording = darkroom.rerun.write(
        capture, capture / "capture.rrd", on_progress=lambda doing, done: rrd(doing, done)
    )
    rrd("", 1.0, said=f"{recording.stat().st_size / 1e6:.0f} MB")
    status.state = "done"
except BaseException:
    status.state = "failed"
    raise
finally:
    waiting.stop()
    screen.close(machine.GetName(), status, started)
console.print(f"[green]✓[/] {capture}\n  view: uvx --from rerun-sdk==0.46.1 rerun {recording}")
