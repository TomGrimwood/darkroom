"""A recording's layout, of what it holds (`Holds`): the 3D scene and the plots on the left,
the pictures on the right, the lanes along the bottom (`blueprint`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import rerun.blueprint as rrb

from .where import TIMELINE


@dataclass
class Holds:
    """What a recording holds, by entity name, for its layout: what carries sensors, cameras
    (and where each one's picture goes, `Recording.camera`'s `order`), lidars (whether each
    builds a map), IMUs, GNSS receivers (and what each logged), state lanes, meshes, and the
    GNSS receivers with sky views."""

    carriers: list[str] = field(default_factory=list)
    cameras: list[str] = field(default_factory=list)
    order: dict[str, float] = field(default_factory=dict)
    lidars: dict[str, bool] = field(default_factory=dict)
    imus: list[str] = field(default_factory=list)
    imu_errors: list[str] = field(default_factory=list)
    gnsss: dict[str, dict[str, bool]] = field(default_factory=dict)
    lanes: list[str] = field(default_factory=list)
    meshes: list[str] = field(default_factory=list)
    skies: list[str] = field(default_factory=list)


def blueprint(holds: Holds, lidars: str = "map") -> rrb.Blueprint:
    """The layout of what a recording `holds`: on the left the 3D scene, big (the lidars' maps,
    the carrier and its paths, the cameras, the place), and the plots in tabs under it (GNSS
    open sky, IMU angular rate, specific force, and for an IMU with errors theirs; the last
    open); on the right the pictures (`pictures`: the rig's own cameras big, the drone and the
    antennas' skies under them); the lanes along the bottom. Lidars added as not `shown` start
    hidden; `lidars` is how they are shown ("map", from the start to the time cursor; "live",
    the last scan at it)."""
    hidden: dict[Any, Any] = {
        f"world/scans/{n}": rrb.EntityBehavior(visible=False)
        for n, shown in holds.lidars.items()
        if not shown
    }
    left: Any = rrb.Spatial3DView(
        origin="world",
        name="Lidar map" if holds.lidars else "World",
        overrides=hidden or None,
        # A map shows everything up to the cursor; live, only what is latest at it.
        time_ranges=None
        if lidars == "live"
        else rrb.VisibleTimeRange(
            TIMELINE,
            start=rrb.TimeRangeBoundary.infinite(),
            end=rrb.TimeRangeBoundary.cursor_relative(),
        ),
    )
    plots: list[Any] = []
    for name, has in holds.gnsss.items():
        if has["sky"]:
            plots.append(
                rrb.TimeSeriesView(origin=f"gnss/{name}/sky_percent", name=f"{name}: open sky (%)")
            )
    for name in holds.imus:
        tabs = [("gyro", "angular rate (rad/s)"), ("accel", "specific force (m/s²)")]
        if name in holds.imu_errors:
            tabs += [
                ("gyro_error", "angular rate error (°/h)"),
                ("accel_error", "specific force error (mg)"),
            ]
        for part, says in tabs:
            plots.append(rrb.TimeSeriesView(origin=f"imu/{name}/{part}", name=f"{name}: {says}"))

    if plots:
        left = rrb.Vertical(left, rrb.Tabs(*plots, active_tab=len(plots) - 1), row_shares=[4, 1])
    top: Any = left
    if (right := pictures(holds)) is not None:
        top = rrb.Horizontal(left, right, column_shares=[1, 1.2])
    if holds.lanes:
        root = rrb.Vertical(
            top, rrb.StateTimelineView(origin="states", name="States"), row_shares=[5, 1]
        )
    else:
        root = top
    return rrb.Blueprint(
        root,
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )


def pictures(holds: Holds) -> Any:
    """The pictures, as many cameras as a rig has: its own cameras big (one alone, else two
    by two, those looking up first), the helpers (cameras looking on at the walker, the
    antennas' skies) in a row under them; with none of its own, all two by two. None
    without pictures."""
    own = sorted(
        (c for c in holds.cameras if holds.order[c] != 1),
        key=lambda c: holds.order[c],
    )
    helpers = [
        *(
            rrb.Spatial2DView(origin=f"world/sensors/{c}/image", name=c)
            for c in holds.cameras
            if holds.order[c] == 1
        ),
        *(rrb.Spatial2DView(origin=f"gnss/{g}/sky", name=f"{g}: sky") for g in holds.skies),
    ]
    mains = [rrb.Spatial2DView(origin=f"world/sensors/{c}/image", name=c) for c in own]
    if not mains and not helpers:
        return None
    if not mains:
        return rrb.Grid(*helpers, grid_columns=2)
    main: Any = mains[0] if len(mains) == 1 else rrb.Grid(*mains, grid_columns=2)
    if not helpers:
        return main
    rows = -(-len(mains) // 2)
    return rrb.Vertical(main, rrb.Horizontal(*helpers), row_shares=[2 * rows, 1])
