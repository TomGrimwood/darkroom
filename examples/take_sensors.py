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

Needs only uv, on Linux or Windows: darkroom, ovrtx and the lidar come from the web.

The roof is the top of the cab's body (`slew` on an excavator, else `chassis_tilt`): the lidar
on its middle, the camera at its front edge looking ahead, 15 deg down. The lidar is Isaac Sim's
own asset, fetched from NVIDIA. Writes `<take>/sensors/<machine>_<time>/`: `run.usda` (the take with
the sensors on, to open in Isaac Sim) and `capture/`: the camera's frames, the lidar's scans and
`capture.rrd`, all of it and the machine moving as one Rerun recording
(`uvx --from rerun-sdk==0.46.1 rerun capture.rrd`).
"""

import argparse
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import usdsensors as us
from pxr import Sdf, Usd, UsdGeom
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
box = (
    UsdGeom.BBoxCache(stage.GetStartTimeCode(), ["default", "render"])
    .ComputeRelativeBound(cab, cab)
    .ComputeAlignedRange()
)
(x0, y0, _), (x1, y1, top) = box.GetMin(), box.GetMax()

out = take.parent / "sensors" / f"{machine.GetName()}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
out.mkdir(parents=True)
console = Console()
console.print(
    f"[bold]{machine.GetName()}[/] in {take}: roof at {top:.2f} m, {stage.GetEndTimeCode() / stage.GetTimeCodesPerSecond():.1f} s"
)
with console.status("Ouster OS1-128 from NVIDIA's Isaac assets"):
    ouster = out / Path(OUSTER).name
    urllib.request.urlretrieve(OUSTER, ouster)
rig = us.new_rig(out / "roof.usda")
us.add(
    rig,
    "os1_128",
    us.make_sensor(out / "os1_128.usda", "lidar", ouster),
    us.Pose(((x0 + x1) / 2, (y0 + y1) / 2, top + 0.1)),
)
us.add(
    rig,
    "front",
    us.make_sensor(out / "front.usda", "camera"),
    us.Pose((x1, (y0 + y1) / 2, top), (75, 0, -90)),
)
for name, value in (
    ("focalLength", 12.0),
    ("horizontalAperture", 20.955),
    ("verticalAperture", 11.787),
):
    us.change(rig, "front", name, value)

run = Sdf.Layer.CreateNew(str(out / "run.usda"))
run.subLayerPaths.append(take.resolve().as_posix())
run.pseudoRoot.SetInfo("upAxis", "Z"), run.pseudoRoot.SetInfo("metersPerUnit", 1.0)
run.timeCodesPerSecond, run.startTimeCode, run.endTimeCode = (
    stage.GetTimeCodesPerSecond(),
    stage.GetStartTimeCode(),
    stage.GetEndTimeCode(),
)
us.attach(run, rig, cab.GetPath(), "roof")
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
