"""Sensor data as one recording: what is in it, what it shows, and what it leaves out."""

from collections import Counter
from datetime import UTC

import numpy as np
import pytest
import rerun.blueprint as rrb
import rerun.chunk as rc
from PIL import Image

from darkroom.rerun import layout, record, video


def _pose(n: int = 50, rate: float = 10.0) -> record.Pose:
    t = np.arange(n) / rate
    return record.Pose(t, np.c_[t, 0 * t, 0 * t + 1.5], np.tile([1.0, 0, 0, 0], (n, 1)))


def _rows(path) -> Counter:
    rows: Counter = Counter()
    for chunk in rc.RrdReader(str(path)).stream():
        rows[chunk.entity_path] += 0 if chunk.is_static else chunk.num_rows
        rows.setdefault(chunk.entity_path, 0)
    return rows


def _views(blueprint: rrb.Blueprint) -> list[str]:
    found = []

    def visit(part):
        for child in getattr(part, "contents", []) or []:
            if isinstance(child, rrb.View):
                found.append(type(child).__name__)
            else:
                visit(child)

    visit(blueprint.root_container)
    return found


def test_a_recording_of_just_a_carrier_is_its_path_and_a_3d_view(tmp_path):
    rec = record.Recording()
    rec.carrier("pole", _pose())
    out = rec.write(tmp_path / "a.rrd")
    rows = _rows(out)
    assert "/world/pole" in rows and "/world/paths/pole" in rows
    assert [p for p in rows if p.startswith("/world/paths")] == ["/world/paths/pole"]
    assert _views(rec.blueprint()) == ["Spatial3DView"]


def test_a_sensor_mounted_on_a_body_is_one_static_transform_from_the_bodys_frame(tmp_path):
    rec = record.Recording()
    rec.body("pole", _pose())  # no mesh: its frame all the same
    mount = record.Mounted("pole", np.array([0.1, 0.0, 0.3]), np.array([0.0, 1.0, 0.0, 0.0]))
    rec.sensor("lidar", mount)
    rec.carrier("tip", _pose(), mounted=mount)
    out = rec.write(tmp_path / "a.rrd")
    rows = _rows(out)
    assert rows["/world/bodies/pole"] == 50
    assert rows["/world/sensors/lidar"] == 0 and rows["/world/tip"] == 0  # static, all of it
    placed = {}
    for chunk in rc.RrdReader(str(out)).stream():
        batch = chunk.to_record_batch()
        if "Transform3D:parent_frame" in batch.schema.names:
            row = batch.to_pylist()[0]
            placed[chunk.entity_path] = (
                row["Transform3D:parent_frame"][0],
                row["Transform3D:translation"][0],
                row["Transform3D:quaternion"][0],
            )
    assert placed["/world/sensors/lidar"] == placed["/world/tip"]
    frame, at, xyzw = placed["/world/sensors/lidar"]
    assert frame == "tf#/world/bodies/pole"
    assert np.allclose(at, [0.1, 0, 0.3]) and np.allclose(xyzw, [1, 0, 0, 0])


def test_missing_sources_are_left_out_of_the_recording_and_its_layout(tmp_path):
    rec = record.Recording()
    rec.camera(
        "front",
        np.arange(3) / 10,
        [tmp_path / f"{i}.jpg" for i in range(3)],
        record.Lens(4, 4, 4, 3, 8, 6),
    )
    rec.lidar("lidar", np.zeros(0), lambda i, every: None)
    rec.imu("imu", np.arange(3) / 10)
    rec.states("location", [])
    rec.gnss("rtk", np.zeros(0))
    rec.write(tmp_path / "b.rrd")
    assert (
        rec.holds.cameras,
        rec.holds.lidars,
        rec.holds.imus,
        rec.holds.lanes,
        rec.holds.gnsss,
    ) == ([], {}, [], [], {})
    assert _views(rec.blueprint()) == ["Spatial3DView"]


def test_everything_there_is_recorded_and_laid_out(tmp_path):
    pose = _pose()
    frames = []
    for i in range(20):
        path = tmp_path / "frames" / f"{i:06d}.jpg"
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (64, 48), (i * 10, 100, 200)).save(path)
        frames.append(path)
    scans = [np.random.default_rng(i).normal(size=(5000, 3)) for i in range(30)]
    t = np.arange(30) / 10
    rec = record.Recording(name="trajectory", properties={"place": "forest", "seconds": 3.0})
    rec.carrier("pole", pose)
    rec.camera("front", np.arange(20) / 10, frames, record.Lens(40, 40, 32, 24, 64, 48), pose=pose)
    rec.lidar("mlxs", t, lambda i, every: scans[i][::every], map_points=10_000)
    rec.lidar("ml30s", t, lambda i, every: scans[i][::every] if i % 2 else None, shown=False)
    rec.imu("imu", t, np.zeros((30, 3)), np.zeros((30, 3)))
    rec.gnss("rtk", t, open_sky=np.linspace(0.2, 0.9, 30))
    rec.states("location", [(0.0, 1.5, "field"), (1.5, 3.0, "forest")])
    rec.states("action", [(0.0, 1.0, "calibrating"), (1.2, 3.0, "walking")])
    rec.mesh("ground", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))
    out = rec.write(tmp_path / "c.rrd")
    rows = _rows(out)
    assert rows["/world/sensors/front/image"] == 20  # a video sample a frame
    assert (tmp_path / "frames" / video.KEPT).is_file()  # kept beside the frames
    # The map: at most what was asked, spread over every scan; the other lidar's every other.
    assert 9_000 <= rows["/world/scans/mlxs"] <= 10_000 or rows["/world/scans/mlxs"] == 30
    assert "/world/scans/ml30s" in rows
    for path in ("/imu/imu/accel", "/gnss/rtk/sky_percent", "/states/location",
                 "/states/action", "/world/scenery/ground"):  # fmt: skip
        assert path in rows, path
    assert [p for p in rows if p.startswith("/world/paths")] == ["/world/paths/pole"]
    views = Counter(_views(rec.blueprint()))
    assert views == {
        "Spatial3DView": 1,
        "Spatial2DView": 1,
        "TimeSeriesView": 3,
        "StateTimelineView": 1,
    }  # fmt: skip (no 2D map)


def test_an_imu_with_errors_has_how_far_off_its_truth_it_is_plotted_in_mg_and_degrees_an_hour(
    tmp_path,
):
    t = np.arange(30) / 10
    true_accel, true_gyro = np.tile([0, 0, 9.80665], (30, 1)), np.zeros((30, 3))
    accel = true_accel + np.array([9.80665e-3, 0, 0])  # 1 mg on x
    gyro = true_gyro + np.array([0, 0, np.pi / 180 / 3600 * 5])  # 5 deg/h on z
    rec = record.Recording()
    rec.imu("imu", t, true_accel, true_gyro)
    rec.imu("imu hpc1", t, accel, gyro, truth=(true_accel, true_gyro))
    out = rec.write(tmp_path / "e.rrd")
    errors = {}
    for chunk in rc.RrdReader(str(out)).stream():
        if chunk.entity_path.endswith("_error") and not chunk.is_static:
            batch = chunk.to_record_batch()
            column = next(c for c in batch.schema.names if "scalars" in c)
            errors[chunk.entity_path] = np.array(batch.column(column).to_pylist())
    assert sorted(errors) == ["/imu/imu_hpc1/accel_error", "/imu/imu_hpc1/gyro_error"]
    assert np.allclose(errors["/imu/imu_hpc1/accel_error"], [1, 0, 0])
    assert np.allclose(errors["/imu/imu_hpc1/gyro_error"], [0, 0, 5])
    plots = [v.name for v in _plots(rec.blueprint())]
    assert plots == [
        "imu: angular rate (rad/s)",
        "imu: specific force (m/s²)",
        "imu_hpc1: angular rate (rad/s)",
        "imu_hpc1: specific force (m/s²)",
        "imu_hpc1: angular rate error (°/h)",
        "imu_hpc1: specific force error (mg)",
    ]


def _plots(blueprint: rrb.Blueprint) -> list:
    found = []

    def visit(part):
        for child in getattr(part, "contents", []) or []:
            if isinstance(child, rrb.TimeSeriesView):
                found.append(child)
            elif not isinstance(child, rrb.View):
                visit(child)

    visit(blueprint.root_container)
    return found


def test_a_lidars_map_points_are_capped(tmp_path):
    rec = record.Recording()
    rec.lidar(
        "l",
        np.arange(100) / 10,
        lambda i, every: (np.zeros((2000, 3)) + i)[::every],
        map_points=20_000,
    )
    points = 0
    for chunk in rc.RrdReader(str(rec.write(tmp_path / "l.rrd"))).stream():
        if chunk.entity_path == "/world/scans/l" and not chunk.is_static:
            batch = chunk.to_record_batch()
            column = next(c for c in batch.schema.names if "positions" in c)
            points += sum(len(v) for v in batch.column(column).to_pylist() if v)
    assert 15_000 <= points <= 20_000


def test_a_cameras_video_is_encoded_once_and_used_again(tmp_path):
    frames = []
    for i in range(10):
        path = tmp_path / f"{i:06d}.jpg"
        Image.new("RGB", (64, 48), (i * 20, 0, 0)).save(path)
        frames.append(path)
    samples, keys = video.video(frames, 10.0)
    assert len(samples) == 10 and keys[0]
    kept = (tmp_path / video.KEPT).stat().st_mtime_ns
    again, _ = video.video(frames, 10.0)
    assert again == samples and (tmp_path / video.KEPT).stat().st_mtime_ns == kept


def test_the_same_frames_in_two_places_are_encoded_once(tmp_path, monkeypatch):
    one, two = tmp_path / "a", tmp_path / "b"
    one.mkdir()
    two.mkdir()
    for i in range(6):
        Image.new("RGB", (64, 48), (0, i * 40, 0)).save(one / f"{i:06d}.jpg")
        (two / f"{i:06d}.jpg").hardlink_to(one / f"{i:06d}.jpg")  # as rigs' captures share
    encoded = []
    real = video.encode
    monkeypatch.setattr(video, "encode", lambda *a, **k: encoded.append(1) or real(*a, **k))
    shared = tmp_path / "videos"
    first = video.video(sorted(one.iterdir()), 10.0, keep_in=shared)
    second = video.video(sorted(two.iterdir()), 10.0, keep_in=shared)
    assert first == second and len(encoded) == 1


def test_a_frame_made_ready_for_the_encoder_keeps_its_colour(tmp_path):
    import av

    path = tmp_path / "f.jpg"
    Image.new("RGB", (64, 48), (200, 60, 30)).save(path, quality=95)
    rgb = video.ready(path).to_ndarray(format="rgb24")  # back from video's range
    with av.open(str(path)) as image:
        direct = next(image.decode(video=0)).to_ndarray(format="rgb24")
    assert np.abs(rgb.astype(int) - direct.astype(int)).mean() < 3  # not stretched


def test_writing_a_recording_says_how_far_its_cameras_have_got(tmp_path, monkeypatch):
    frames = []
    for i in range(4):
        path = tmp_path / f"{i:06d}.jpg"
        Image.new("RGB", (64, 48), (i * 50, 0, 0)).save(path)
        frames.append(path)
    rec = record.Recording()
    lens = record.Lens(50.0, 50.0, 32.0, 24.0, 64, 48)
    rec.camera("front", np.arange(4) / 10, frames, lens)
    told = []
    rec.write(tmp_path / "r.rrd", on_progress=lambda step, done: told.append((step, done)))
    assert ("encoding front's video", 0.0) in told
    rec.lidar("ml30s", np.arange(3) / 10, lambda i, every: (np.zeros((5, 3)) + i)[::every])
    told.clear()
    rec.write(tmp_path / "r2.rrd", on_progress=lambda step, done: told.append((step, done)))
    shares = [done for _, done in told]
    assert shares == sorted(shares) and shares[0] == 0.0 and max(shares) <= 1.0
    # Written at once, each its share: both told, the whole done at the end.
    assert {"mapping ml30s's scans", "encoding front's video"} <= {step for step, _ in told}
    assert told[-1][1] == 1.0


def test_a_body_without_a_mesh_may_be_drawn_as_its_axes(tmp_path):
    rec = record.Recording()
    t = np.arange(4) / 10
    rec.body(
        "blade", record.Pose(t, np.c_[t, 0 * t, 0 * t], np.tile([1.0, 0, 0, 0], (4, 1))), axes=0.3
    )
    chunks = list(rc.RrdReader(str(rec.write(tmp_path / "b.rrd"))).stream())
    blade = [c for c in chunks if c.entity_path == "/world/bodies/blade"]
    assert sum(c.num_rows for c in blade if not c.is_static) == 4
    said = [r for c in blade if c.is_static for r in c.to_record_batch().to_pylist()]
    lengths = [
        r["TransformAxes3D:axis_length"][0] for r in said if "TransformAxes3D:axis_length" in r
    ]
    assert lengths == [pytest.approx(0.3)], said


def test_what_goes_on_over_time_is_sent_in_pieces_video_from_its_keyframes():
    seconds = np.arange(0, 25, 0.1)
    keys = (np.arange(len(seconds)) % 15) == 0  # a keyframe each 1.5 s
    parts = record._pieces(seconds, 2.0, starts=keys)
    assert all(keys[p.start] for p in parts)  # each from a keyframe
    assert all(seconds[p.stop - 1] - seconds[p.start] >= 1.9 for p in parts[:-1])
    assert sum(p.stop - p.start for p in parts) == len(seconds)
    assert len(record._pieces(np.arange(0, 35, 0.01), 10.0)) == 4


def test_a_long_recording_is_in_many_chunks(tmp_path):
    t = np.arange(0, 30, 0.1)
    pose = record.Pose(t, np.c_[t, 0 * t, 0 * t + 1.5], np.tile([1.0, 0, 0, 0], (len(t), 1)))
    rec = record.Recording(name="long")
    rec.carrier("pole", pose)
    rec.imu("imu", t, np.zeros((len(t), 3)))
    rec.gnss("rtk", t, open_sky=np.full(len(t), 0.5))
    out = rec.write(tmp_path / "long.rrd")
    chunks: Counter = Counter()
    for chunk in rc.RrdReader(str(out)).stream():
        if not chunk.is_static:
            chunks[chunk.entity_path] += 1
    for path in ("/imu/imu/accel", "/gnss/rtk/sky_percent", "/world/pole"):
        assert chunks[path] >= 3, (path, chunks)


def test_cameras_can_be_h264_kept_apart_from_their_av1(tmp_path):
    frames = []
    for i in range(30):
        path = tmp_path / "frames" / f"{i:06d}.jpg"
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (128, 96), (i * 8, 100, 200)).save(path)
        frames.append(path)
    rec = record.Recording(name="trajectory", video_codec="h264")
    rec.camera("front", np.arange(30) / 15, frames, record.Lens(80, 80, 64, 48, 128, 96))
    out = rec.write(tmp_path / "h264.rrd")
    assert _rows(out)["/world/sensors/front/image"] == 30
    assert (tmp_path / "frames" / video.KEPT_AS["h264"]).is_file()
    assert not (tmp_path / "frames" / video.KEPT).exists()
    samples, keys = video.video(frames, 15.0, kind="h264")
    assert keys[0] and samples[0][:4] in (b"\x00\x00\x00\x01", b"\x00\x00\x01\x09")  # Annex B
    with pytest.raises(ValueError):
        record.Recording(video_codec="vp9")


def test_a_rigs_own_cameras_are_big_and_the_drone_and_skies_under_them(tmp_path):
    frames = []
    for i in range(2):
        path = tmp_path / f"{i:06d}.jpg"
        Image.new("RGB", (64, 48)).save(path)
        frames.append(path)
    lens, t = record.Lens(40, 40, 32, 24, 64, 48), np.arange(2) / 10

    def kinds(view) -> list:
        return [type(v).__name__ for v in view.contents]

    one = record.Recording()  # a rig with one camera of its own, and the drone
    one.camera("fwd_cam", t, frames, lens)
    one.camera("drone", t, frames, lens, order=1)
    laid = layout.pictures(one.holds)
    assert type(laid).__name__ == "Vertical" and kinds(laid) == ["Spatial2DView", "Horizontal"]
    assert laid.contents[0].origin == "world/sensors/fwd_cam/image"

    two = record.Recording()  # a pole: two of its own, the drone and its antenna's sky
    two.camera("front", t, frames, lens)
    two.camera("sky", t, frames, lens, order=0)
    two.camera("drone", t, frames, lens, order=1)
    two.gnss("gnss", t, sky=frames, open_sky=np.array([0.5, 0.6]))
    laid = layout.pictures(two.holds)
    assert kinds(laid) == ["Grid", "Horizontal"] and len(laid.contents[1].contents) == 2

    alone = record.Recording()  # nothing of its own: the drone alone
    alone.camera("drone", t, frames, lens, order=1)
    assert type(layout.pictures(alone.holds)).__name__ == "Grid"
    assert layout.pictures(record.Recording().holds) is None


def test_a_recording_added_onto_another_keeps_its_data_its_id_and_its_name_laid_out_anew(tmp_path):
    from darkroom.rerun.onto import onto

    t = np.arange(30) / 10
    whole = record.Recording(app_id="a", name="trajectory", properties={"place": "forest"})
    whole.imu("imu", t, np.zeros((30, 3)), np.zeros((30, 3)))
    whole.gnss("rtk", t, open_sky=np.linspace(0.2, 0.9, 30))
    out = whole.write(tmp_path / "w.rrd")
    first = rc.RrdReader(str(out)).recordings()[0]

    extra = record.Recording(app_id="a")
    extra.imu(
        "imu noisy",
        t,
        np.ones((30, 3)),
        np.ones((30, 3)),
        truth=(np.zeros((30, 3)), np.zeros((30, 3))),
    )
    whole.imu(
        "imu noisy",
        t,
        np.ones((30, 3)),
        np.ones((30, 3)),
        truth=(np.zeros((30, 3)), np.zeros((30, 3))),
    )
    for _ in range(2):  # twice: the noisy IMU is still there once
        onto(out, extra, blueprint=whole.blueprint(), replace=["imu/imu_noisy"])

    reader = rc.RrdReader(str(out))
    assert [r.recording_id for r in reader.recordings()] == [first.recording_id]
    assert len(reader.blueprints()) == 1
    rows = _rows(out)
    assert rows["/imu/imu/accel"] == 30 and rows["/gnss/rtk/sky_percent"] == 30
    assert rows["/imu/imu_noisy/accel"] == 30 and rows["/imu/imu_noisy/gyro_error"] == 30
    assert any(p.startswith("/__properties") for p in rows)
    assert not list(tmp_path.glob(".*making"))


def test_a_recordings_start_is_utc_with_or_without_a_zone_to_the_nearest_nanosecond():
    from datetime import datetime, timedelta, timezone

    from darkroom.rerun.where import _stamps

    utc = datetime(2025, 11, 5, 21, 30, 3, 600000)
    auckland = datetime(2025, 11, 6, 10, 30, 3, 600000, tzinfo=timezone(timedelta(hours=13)))
    for start in (utc, utc.replace(tzinfo=UTC), auckland):
        (got,) = _stamps(start, [0.3])
        assert got == np.datetime64("2025-11-05T21:30:03.900000000", "ns"), start
