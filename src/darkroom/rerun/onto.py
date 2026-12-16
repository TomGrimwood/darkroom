"""A recording added to one already written: its data kept as it is, laid out anew.

    from darkroom.rerun.onto import onto
    onto("capture.rrd", extra, blueprint=whole.blueprint())

What a recording was made from may be gone (a capture's frames, once in its MCAP), so it is not
made again: its chunks are copied as they are (video and all), what `extra` adds is sent after
them, and `blueprint` is its one layout. Written beside it, then put in its place. A layout of
it anew shows the cameras it holds (`held_cameras`, laid out with `hold_camera`), their
frames gone or not.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rc

from .record import Recording, _part


def onto(
    old: str | Path,
    extra: Recording,
    blueprint: rrb.Blueprint | None = None,
    out: str | Path | None = None,
    replace: Sequence[str] = (),
) -> Path:
    """Recording `old` with what `extra` adds, as `out` (else in `old`'s place), laid out by
    `blueprint` (else `extra`'s). The same recording (its application and recording id), so a
    catalog or a viewer holding it takes it as that one; `extra` made without a name or
    properties keeps the old one's. Entities under `replace` ("imu/a", say) are left out of the
    old one's: `extra` writes them anew. Returns where it is."""
    old = Path(old)
    out = Path(out) if out is not None else old
    reader = rc.RrdReader(str(old))
    stores = reader.recordings()
    if not stores:
        raise ValueError(f"{old} holds no recording.")
    store = stores[0]
    making = out.with_name(f".{out.name}.making")
    stream = rr.RecordingStream(
        store.application_id, recording_id=store.recording_id, send_properties=False
    )
    stream.save(str(making), default_blueprint=blueprint or extra.blueprint())
    dropped = tuple("/" + p.strip("/") for p in replace)
    stream.send_chunks(
        c
        for c in reader.stream(store=store)
        if not any(c.entity_path == p or c.entity_path.startswith(p + "/") for p in dropped)
    )
    extra.send(stream)
    stream.flush()
    stream.disconnect()
    del reader, stores, store  # the old file let go of: Windows does not replace an open file
    os.replace(making, out)
    return out


def held_cameras(rrd: str | Path) -> list[str]:
    """The cameras recording `rrd` holds (its `world/sensors/<name>/image`), read from its
    manifest: what a layout of it anew shows, its cameras' frames gone or not."""
    reader = rc.RrdReader(str(rrd))
    stores = reader.recordings()
    if not stores:
        return []
    paths = reader.store(store=stores[0]).schema().entity_paths()
    found = [str(p).strip("/").split("/") for p in paths]
    return [
        p[2] for p in found if len(p) == 4 and p[:2] == ["world", "sensors"] and p[3] == "image"
    ]


def hold_camera(rec: Recording, name: str, order: int = 2) -> None:
    """`rec` laid out with camera `name`, which the recording it is to go onto holds already:
    its picture shown (`order` as `Recording.camera` has it), nothing of it added."""
    name = _part(name)
    if name not in rec.holds.cameras:
        rec.holds.cameras.append(name)
        rec.holds.order[name] = order
