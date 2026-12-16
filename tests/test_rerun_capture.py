import numpy as np
import rerun.chunk as rc
from PIL import Image

from darkroom import format
from darkroom.rerun import capture


def fixture(folder):
    """A capture: a camera (2 frames) and a lidar (2 scans) moving 1 m/s along x, an IMU, a GNSS receiver."""
    sensors = {
        "front": format.Sensor(
            "camera",
            "/F/Front",
            10.0,
            {"width": 64, "height": 48, "fx": 40.0, "fy": 40.0, "cx": 32.0, "cy": 24.0},
        ),
        "lidar": format.Sensor("lidar", "/F/Lidar", 10.0),
        "imu": format.Sensor("imu", "/F/Imu", 100.0),
        "gnss": format.Sensor("gnss", "/F/Gnss", 10.0),
    }
    format.write_meta(
        folder, format.Meta("run.usda", 0.0, 0.1, sensors, format.Site(1.0, 2.0, 3.0))
    )
    for name, s in sensors.items():
        t = np.arange(round(0.1 * s.rate) + 1) / s.rate
        format.write_poses(
            folder,
            name,
            format.Poses(t, np.stack([t, 0 * t, 0 * t], 1), np.tile([1.0, 0, 0, 0], (len(t), 1))),
        )
    scans = []
    for i in range(2):
        path = format.frame_path(folder, "front", i)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48)).save(path)
        scans.append(
            (
                i,
                format.Scan(
                    np.array([[1, 0, 0]], np.float32),
                    np.ones(1, np.float32),
                    np.array([0.05], np.float32),
                    np.zeros(1, np.uint32),
                    np.zeros(1, np.uint8),
                ),
            )
        )
    format.write_scans(folder, "lidar", scans)
    t = np.arange(11) / 100
    format.write_arrays(
        folder, "imu", format.IMU, seconds=t, accel=np.zeros((11, 3)), gyro=np.zeros((11, 3))
    )
    format.write_arrays(
        folder,
        "gnss",
        format.GNSS,
        seconds=np.array([0, 0.1]),
        latitude=np.ones(2),
        longitude=np.ones(2),
        height=np.ones(2),
    )
    format.done(folder)


def test_a_capture_is_one_recording(tmp_path):
    fixture(tmp_path / "c")
    out = capture.write(tmp_path / "c", tmp_path / "c.rrd")
    paths = {chunk.entity_path for chunk in rc.RrdReader(str(out)).stream()}
    assert {
        "/world/sensors/front",
        "/world/sensors/front/image",
        "/world/scans/lidar",
        "/imu/imu/accel",
        "/world/gnss",
        "/world/paths/gnss",
    } <= paths
    assert [p for p in paths if p.startswith("/world/paths")] == ["/world/paths/gnss"]


def test_lidar_points_are_placed_where_they_were_fired(tmp_path):
    """A lidar turning a quarter turn a scan (0.1 s), its poses 120 times a second: a point 1 m
    ahead fired half way through scan 0 lies 45 degrees round, not on the chord between the
    scan poses."""
    folder = tmp_path / "c"
    fixture(folder)
    t = np.arange(13) / 120
    half = np.radians(90.0) * t / 0.1 / 2  # half the angle turned by then
    turning = np.stack([np.cos(half), 0 * t, 0 * t, np.sin(half)], 1)
    format.write_motion(folder, "lidar", format.Poses(t, np.zeros((13, 3)), turning))
    poses = format.read_poses(folder, "lidar")
    placed = capture._placed(folder, "lidar", poses)(0, 1)  # its point: 1 m ahead at 0.05 s
    assert np.allclose(placed, [[np.cos(np.pi / 4), np.sin(np.pi / 4), 0]], atol=1e-3)


def test_a_scan_is_shown_once_its_last_point_was_fired_the_lidar_on_its_fine_poses(tmp_path):
    folder = tmp_path / "c"
    fixture(folder)  # each scan's one point fired 0.05 s after its pose
    poses = format.read_poses(folder, "lidar")
    assert np.allclose(capture._ended(folder, "lidar", poses), poses.seconds + 0.05)
    t = np.arange(13) / 120
    format.write_motion(
        folder, "lidar", format.Poses(t, np.zeros((13, 3)), np.tile([1.0, 0, 0, 0], (13, 1)))
    )
    out = capture.write(folder, tmp_path / "c.rrd")
    sensor = [
        c for c in rc.RrdReader(str(out)).stream() if c.entity_path == "/world/scans/lidar/sensor"
    ]
    assert sum(c.num_rows for c in sensor if not c.is_static) == 13  # 120 a second, not 10


def _rotate(q, p):
    """Points `p` (N x 3) turned by unit quaternions `q` (N x 4, w x y z)."""
    w, v = q[:, :1], q[:, 1:]
    t = 2 * np.cross(v, p)
    return p + w * t + np.cross(v, t)


def test_live_scans_are_in_the_lidars_own_frame_under_its_pose_at_each_scans_stamp(tmp_path):
    """As a lidar's driver publishes them and a viewer's tf lookup at a cloud's stamp places
    them: a lidar moving 1 m/s and turning a quarter turn a scan, each scan's two points (1 m
    ahead, fired 0.01 and 0.05 s after its pose) kept in the lidar's frame, under that frame's
    pose at the scan's stamp (its first firing), both at the time the scan is shown. Not
    deskewed: the later point is where the lidar's pose at the stamp puts it, not where the
    lidar was when it fired it."""
    folder = tmp_path / "c"
    fixture(folder)
    two = format.Scan(
        np.array([[1, 0, 0], [1, 0, 0]], np.float32),
        np.ones(2, np.float32),
        np.array([0.01, 0.05], np.float32),
        np.zeros(2, np.uint32),
        np.zeros(2, np.uint8),
    )
    format.write_scans(folder, "lidar", [(0, two), (1, two)])
    t = np.arange(13) / 120
    half = np.radians(90.0) * t / 0.1 / 2
    turning = np.stack([np.cos(half), 0 * t, 0 * t, np.sin(half)], 1)
    moving = np.stack([t, 0 * t, 0 * t], 1)
    format.write_motion(folder, "lidar", format.Poses(t, moving, turning))
    out = capture.write(folder, tmp_path / "c.rrd", lidars="live")
    chunks = list(rc.RrdReader(str(out)).stream())
    seconds, at, q, parent = _transforms(chunks, "/world/scans/lidar/scan")
    shown, points = [], []
    for chunk in chunks:
        if chunk.entity_path == "/world/scans/lidar/scan" and not chunk.is_static:
            for row in chunk.to_record_batch().to_pylist():
                if row.get("Points3D:positions"):
                    shown.append(row["time"].total_seconds())
                    points.append(row["Points3D:positions"][0])
    poses = format.read_poses(folder, "lidar")
    ended = capture._ended(folder, "lidar", poses)
    assert parent is None  # from the world's frame: the whole chain at the stamp
    assert np.allclose(seconds, ended) and np.allclose(shown, ended)  # shown when fired
    assert np.allclose(points, [[[1, 0, 0]] * 2] * 2)  # as measured: the lidar's own frame
    fine = format.read_motion(folder, "lidar")
    stamp_at, stamp_q = fine.at(poses.seconds[:2] + 0.01)
    assert np.allclose(at, stamp_at, atol=1e-6) and np.allclose(np.abs(np.sum(q * stamp_q, 1)), 1)
    turn = np.radians(9.0)  # a quarter turn a scan, 0.01 s in (between poses: to 0.1 mm)
    seen = _rotate(np.repeat(q[:1], 2, 0), np.array(points[0], float)) + at[0]  # as drawn
    assert np.allclose(seen, [[0.01 + np.cos(turn), np.sin(turn), 0]] * 2, atol=1e-4)
    deskewed = capture._placed(folder, "lidar", poses)(0, 1)
    assert np.allclose(deskewed[0], seen[0], atol=1e-6)  # the first firing: the same
    late = [0.05 + np.cos(np.pi / 4), np.sin(np.pi / 4), 0]  # fired 45 degrees round
    assert np.allclose(deskewed[1], late, atol=1e-6)
    assert np.linalg.norm(deskewed[1] - seen[1]) > 0.5  # not deskewed: drawn at the stamp's


def test_a_lidars_points_are_classed_by_the_labels_the_capture_gives_what_they_hit(tmp_path):
    """Each prim a point hit labelled as the stage labels it (`format.HIT_LABELS`); one
    unlabelled, or a point RTX did not name, is `other`."""
    folder = tmp_path / "c"
    fixture(folder)
    format.write_hits(folder, "lidar", ["/W/Prism", "/W/Stone"])
    format.write_hit_labels(folder, "lidar", ["mast, survey_prism", ""])
    hit = np.array([0, 1, format.NO_HIT], np.uint32)
    three = format.Scan(
        np.ones((3, 3), np.float32), np.ones(3, np.float32), np.zeros(3, np.float32),
        np.zeros(3, np.uint32), np.zeros(3, np.uint8), hit, np.ones(3, np.uint32),
    )  # fmt: skip
    format.write_scans(folder, "lidar", [(0, three), (1, three)])
    rec = capture.recording(folder, lidars="live")
    assert rec.labels == ["", "mast, survey_prism", "other"]
    read = capture._Scans(folder, "lidar")
    _, class_of = capture._classes(folder, format.read_meta(folder), True)
    assert list(capture._hit_classes(read, class_of["lidar"])(0)) == [1, 2, 2]
    assert capture.recording(folder, by_class=False).labels == []


def test_a_capture_without_fine_lidar_poses_places_by_its_poses_a_scan_apart_and_says_so(
    tmp_path,
):
    folder = tmp_path / "c"
    fixture(folder)  # no motion.npz: made before format 3
    placed = capture._placed(folder, "lidar", format.read_poses(folder, "lidar"))(0, 1)
    assert np.allclose(placed, [[1.05, 0, 0]])  # 1 m/s along x, fired at 0.05 s, 1 m ahead
    rec = capture.recording(folder)
    assert any("lidar: placed by its poses a scan apart" in line for line in rec.said)


def test_an_antenna_logs_how_much_of_its_view_was_open_sky_and_the_sky_it_saw(tmp_path):
    folder = tmp_path / "c"
    fixture(folder)
    format.write_arrays(
        folder,
        "gnss",
        format.GNSS,
        seconds=np.array([0, 0.1]),
        latitude=np.array([1.0, 1.0]),
        longitude=np.array([1.0, 1.0]),
        height=np.array([1.0, 1.0]),
        sky=np.array([1.0, 0.0]),
    )
    for i in range(2):
        format.write_sky(folder, "gnss", i, np.eye(8, dtype=np.uint8) * 2)
    out = capture.write(folder, tmp_path / "c.rrd")
    paths = {chunk.entity_path for chunk in rc.RrdReader(str(out)).stream()}
    assert {"/gnss/gnss/sky_percent", "/gnss/gnss/sky"} <= paths
    assert not {"/states/gnss_fix", "/gnss/gnss/precision"} & paths


def test_a_captures_lanes_are_recorded_and_whatever_is_missing_is_left_out(tmp_path):
    folder = tmp_path / "c"
    fixture(folder)
    format.write_states(folder, {"location": [(0.0, 0.1, "field")], "action": []})
    for sensor in ("front", "lidar"):  # their files gone: no camera, no lidar in the recording
        for f in sorted((folder / sensor).rglob("*"), reverse=True):
            f.unlink() if f.is_file() else f.rmdir()
    rec = capture.recording(folder)
    assert rec.holds.cameras == [] and rec.holds.lidars == {} and rec.holds.lanes == ["location"]
    paths = {c.entity_path for c in rc.RrdReader(str(rec.write(tmp_path / "c.rrd"))).stream()}
    assert "/states/location" in paths and "/world/scans/lidar" not in paths


def test_a_recording_holds_all_a_capture_has(tmp_path):
    """Everything a recording is to hold: the truth antenna's and the pole
    tip's paths, the pole riding where it is, the place, a lidar's map with the lidar and what it sees
    (if it does not spin) under it, the sky a receiver saw, and time in UTC. Nothing of it is to go missing again."""
    folder = tmp_path / "c"
    fixture(folder)
    meta = format.read_meta(folder)
    meta.bodies = {"Pole": "/W/Props/Pole", "Pole_tip": "/W/Props/Pole/Frames/Tip"}
    meta.start_utc = "2025-10-28T21:30:00+00:00"
    meta.sensors["lidar"].settings = {"fov": [-60.0, 60.0, -10.0, 10.0]}  # one that does not spin
    format.write_meta(folder, meta)
    t = np.arange(11) / 100
    for body, z in (("Pole", 1.3), ("Pole_tip", 0.0)):
        format.write_poses(
            folder,
            body,
            format.Poses(t, np.stack([t, 0 * t, 0 * t + z], 1), np.tile([1.0, 0, 0, 0], (11, 1))),
        )
    rod = format.Mesh(
        np.array([[0, 0, -1.3], [0.02, 0, -1.3], [0, 0, 0.6]], np.float32),
        np.array([[0, 1, 2]], np.uint32),
        np.tile([[0, -1.0, 0]], (3, 1)).astype(np.float32),
    )
    format.write_mesh(folder / "Pole" / format.MODEL, rod)
    format.write_mesh(folder / format.SCENERY, rod)
    scans = []
    for i in range(2):  # a lidar that does not spin: its points within 60 degrees of ahead
        a = np.radians(np.linspace(-60, 60, 50))
        scans.append((i, format.Scan(
            np.stack([np.cos(a), np.sin(a), 0.1 * np.sin(3 * a)], 1).astype(np.float32),
            np.ones(50, np.float32), np.zeros(50, np.float32), np.zeros(50, np.uint32), np.zeros(50, np.uint8),
        )))  # fmt: skip
        format.write_sky(folder, "gnss", i, np.eye(8, dtype=np.uint8) * 2)
    format.write_scans(folder, "lidar", scans)
    out = capture.write(folder, tmp_path / "c.rrd")
    chunks = list(rc.RrdReader(str(out)).stream())
    paths = {chunk.entity_path for chunk in chunks}
    assert {
        "/world/paths/gnss",  # the truth antenna
        "/world/paths/Pole_tip",  # the pole's tip
        "/world/Pole_tip/point",
        "/world/bodies/Pole/model",  # the pole
        "/world/scenery/place",  # the place
        "/world/scans/lidar",  # its map, and under it the lidar and what it sees: one tree
        "/world/scans/lidar/sensor/fov",
        "/gnss/gnss/sky",  # the sky the antenna saw
    } <= paths
    assert not any(p.startswith("/map") for p in paths)
    stamps = [
        f.type
        for c in chunks
        if c.entity_path == "/world/scans/lidar" and not c.is_static
        for f in c.to_record_batch().schema
        if f.name == "time"
    ]
    assert stamps and "timestamp" in str(stamps[0]).lower()  # UTC, not seconds from the start


def test_an_imus_readings_with_noise_are_another_imu_made_or_added_onto_its_recording(tmp_path):
    folder = tmp_path / "c"
    fixture(folder)
    first = capture.write(folder, tmp_path / "c.rrd")
    t = np.arange(11) / 100
    noisy = np.full((11, 3), 1e-3)
    format.write_arrays(folder, "imu", format.imu_with("hpc1"), seconds=t, accel=noisy, gyro=noisy)

    made = capture.write(folder, tmp_path / "made.rrd")
    added = capture.add_imu_noise(folder, first)

    for out in (made, added):
        paths = {chunk.entity_path for chunk in rc.RrdReader(str(out)).stream()}
        for part in ("accel", "gyro", "accel_error", "gyro_error"):
            assert f"/imu/imu_HPC1/{part}" in paths, (out, part)
        assert "/world/sensors/front/image" in paths  # what it had, kept


def test_a_recording_laid_out_anew_shows_its_cameras_once_their_frames_are_gone(tmp_path):
    folder = tmp_path / "c"
    fixture(folder)
    made = capture.write(folder, tmp_path / "c.rrd")
    for frame in folder.glob(f"*/{format.FRAMES}/*.jpg"):  # in its MCAP: removed
        frame.unlink()
    assert capture.recording(folder).holds.cameras == []  # nothing to make them from
    assert capture.recording(folder, made=made).holds.cameras == ["front"]  # as it holds it
    added = capture.add_imu_noise(folder, made)
    views = [
        c.to_record_batch().to_pydict()
        for c in rc.RrdReader(str(added)).stream(store=rc.RrdReader(str(added)).blueprints()[0])
    ]
    origins = {o[0] for v in views for k, os in v.items() if "space_origin" in k for o in os if o}
    assert "world/sensors/front/image" in origins  # its layout still shows the camera


def _turn(axis, radians) -> np.ndarray:
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    half = np.atleast_1d(np.asarray(radians, float))[:, None] / 2
    return np.concatenate([np.cos(half), np.sin(half) * axis], axis=1)


def _walking(seconds):
    """A pole walked along x, swaying and turning as it goes."""
    from darkroom import mounts

    t = np.asarray(seconds, float)
    at = np.stack([1.5 * t, 0.05 * np.sin(9 * t), 1.2 + 0.02 * np.sin(13 * t)], 1)
    q = mounts.multiply(
        _turn([0, 0, 1], 0.3 * np.sin(2 * t)), _turn([1, 0, 0], 0.1 * np.sin(7 * t))
    )
    return mounts.Track(t, at, q)


def _transforms(chunks, entity) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None]:
    """An entity's transforms: seconds (none when static), positions, quaternions (w x y z),
    the frame they are from."""
    seconds, at, xyzw, parent = [], [], [], None
    for chunk in chunks:
        if chunk.entity_path != entity:
            continue
        rows = chunk.to_record_batch().to_pylist()
        for row in rows:
            if row.get("Transform3D:translation") is None:
                continue
            at.append(row["Transform3D:translation"][0])
            xyzw.append(row["Transform3D:quaternion"][0])
            parent = (row.get("Transform3D:parent_frame") or [parent])[0]
            if "time" in row:
                seconds.append(row["time"].total_seconds())
    q = np.array(xyzw, float).reshape(-1, 4)
    return np.array(seconds), np.array(at, float), np.c_[q[:, 3], q[:, :3]], parent


def test_sensors_rigid_on_the_pole_ride_it_and_the_rest_move_on_their_own(tmp_path):
    from darkroom import mounts

    folder = tmp_path / "c"
    pole = "/W/Props/Pole"
    sensors = {
        "lidar": format.Sensor("lidar", f"{pole}/Frames/SensorMount/Pole/lidar/lidar", 10.0),
        "drone": format.Sensor("imu", "/W/Onlookers/Frames/Drone/drone", 15.0),
    }
    meta = format.Meta("run.usda", 0.0, 1.0, sensors, format.Site(1.0, 2.0, 3.0))
    meta.bodies = {"Pole": pole, "Pole_tip": pole + "/Frames/Tip"}
    format.write_meta(folder, meta)
    on = (np.array([0.1, 0.0, 0.3]), _turn([0, 1, 0], 0.4)[0])
    tip = (np.array([0.0, 0.0, -1.8]), np.array([1.0, 0, 0, 0]))

    def write(name, track, fine=False):
        poses = format.Poses(track.seconds, track.positions, track.rotations)
        (format.write_motion if fine else format.write_poses)(folder, name, poses)

    write("Pole", _walking(np.arange(61) / 60))
    write("Pole_tip", _walking(np.arange(61) / 60).moved(*tip))
    write("lidar", _walking(np.arange(11) / 10).moved(*on))
    write("lidar", _walking(np.arange(121) / 120).moved(*on), fine=True)
    t = np.arange(16) / 15
    write(
        "drone",
        mounts.Track(t, np.stack([t, 0 * t, 0 * t + 10], 1), np.tile([1.0, 0, 0, 0], (16, 1))),
    )
    format.write_arrays(
        folder, "drone", format.IMU, seconds=t, accel=np.zeros((16, 3)), gyro=np.zeros((16, 3))
    )
    scans = [(i, format.Scan(np.ones((1, 3), np.float32), np.ones(1, np.float32), np.zeros(1, np.float32),
                             np.zeros(1, np.uint32), np.zeros(1, np.uint8))) for i in range(11)]  # fmt: skip
    format.write_scans(folder, "lidar", scans)
    format.done(folder)
    chunks = list(rc.RrdReader(str(capture.write(folder, tmp_path / "c.rrd"))).stream())
    seconds, at, q, _ = _transforms(chunks, "/world/bodies/Pole")
    assert len(seconds) == 121  # its 60 a second and the lidar's 120
    for entity, (offset, turned) in (("/world/scans/lidar/sensor", on), ("/world/Pole_tip", tip)):
        none, fixed, fixed_q, parent = _transforms(chunks, entity)
        assert not len(none) and parent == "tf#/world/bodies/Pole"
        assert np.allclose(fixed[0], offset) and np.allclose(np.abs(fixed_q[0] @ turned), 1)
    fine = format.read_motion(folder, "lidar")
    composed, _ = mounts.compose(at, q, *on)
    assert np.abs(composed - fine.position).max() < 1e-6  # where the capture says (float32)
    drone, _, _, _ = _transforms(chunks, "/world/sensors/drone")
    assert len(drone) == 16  # on its own
