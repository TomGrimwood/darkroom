import numpy as np

from darkroom import mounts


def turn(axis, radians) -> np.ndarray:
    """Quaternions (w x y z) turning `radians` (N) about `axis`."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    half = np.asarray(radians, float)[:, None] / 2
    return np.concatenate([np.cos(half), np.sin(half) * axis], axis=1)


def walking(seconds) -> mounts.Track:
    """A body walking along x, swaying and turning as it goes."""
    t = np.asarray(seconds, float)
    at = np.stack([1.5 * t, 0.05 * np.sin(9 * t), 1.2 + 0.02 * np.sin(13 * t)], 1)
    q = mounts.multiply(turn([0, 0, 1], 0.3 * np.sin(2 * t)), turn([1, 0, 0], 0.1 * np.sin(7 * t)))
    return mounts.Track(t, at, q)


ON = np.array([0.1, -0.05, 0.4]), turn([0, 1, 0], [0.5])[0]


def test_quaternions_compose_and_undo():
    q = turn([0, 0, 1], [np.pi / 2])[0]
    assert np.allclose(mounts.rotate(q, [1.0, 0, 0]), [0, 1, 0])
    p, r = mounts.compose([1.0, 0, 0], q, [1.0, 0, 0], q)
    assert np.allclose(p, [1, 1, 0]) and np.allclose(mounts.rotate(r, [1.0, 0, 0]), [-1, 0, 0])
    back = mounts.compose(*mounts.invert(p, r), p, r)
    assert np.allclose(back[0], 0) and np.allclose(np.abs(back[1][0]), 1)


def test_a_rigid_rider_is_fixed_and_its_carrier_moves_at_every_instant_either_was_sampled():
    body = walking(np.arange(61) / 60)
    lidar = walking(np.arange(121) / 120).moved(*ON)  # sampled twice as often
    tree = mounts.tree({"body": body, "lidar": lidar}, {"lidar": "body"})
    assert set(tree.moving) == {"body"} and tree.fixed["lidar"].parent == "body"
    assert np.allclose(tree.fixed["lidar"].position, ON[0], atol=1e-12)
    assert tree.fixed["lidar"].spread[0] < 1e-12
    assert len(tree.moving["body"].seconds) == 121
    for name, track in (("body", body), ("lidar", lidar)):
        p, q = tree.world(name, track.seconds)
        assert np.abs(p - track.positions).max() < 1e-12
        assert mounts._apart(q, track.rotations).max() < 1e-7


def test_one_that_moves_on_its_carrier_moves_on_its_own():
    body = walking(np.arange(61) / 60)
    gimbal = body.moved(np.array([0, 0, 0.3]), turn([1, 0, 0], [0.0])[0])
    swung = mounts.multiply(gimbal.rotations, turn([0, 0, 1], np.linspace(0, 0.01, 61)))
    drone = mounts.Track(body.seconds, gimbal.positions, swung)  # turned 0.6° by the end
    tree = mounts.tree({"body": body, "drone": drone}, {"drone": "body"})
    assert set(tree.moving) == {"body", "drone"} and not tree.fixed
    assert np.array_equal(tree.moving["drone"].positions, drone.positions)


def test_a_rider_sampled_between_its_carriers_instants_is_judged_more_loosely():
    body = walking(np.arange(121) / 120)
    camera = walking(np.arange(30) / 30 + 1 / 240).moved(*ON)  # none of the body's instants
    tree = mounts.tree({"body": body, "camera": camera}, {"camera": "body"})
    assert "camera" in tree.fixed
    p, _ = tree.world("camera", camera.seconds)
    assert np.abs(p - camera.positions).max() < 1e-3


def test_a_tip_on_a_pole_on_a_carrier_composes_down_the_tree():
    body = walking(np.arange(61) / 60)
    tip = body.moved(np.array([0, 0, -1.8]), np.array([1.0, 0, 0, 0]))
    on_tip = tip.moved(*ON)
    tree = mounts.tree({"body": body, "tip": tip, "probe": on_tip}, {"tip": "body", "probe": "tip"})
    assert tree.root("probe") == "body" and tree.children("body") == ["tip"]
    p, _ = tree.world("probe", body.seconds)
    assert np.abs(p - on_tip.positions).max() < 1e-12


def test_a_twist_is_in_the_frames_own_axes():
    t = np.arange(101) / 100
    q = turn([0, 0, 1], 0.5 * t)  # turning 0.5 rad/s, going 2 m/s along its own x
    at = np.cumsum(mounts.rotate(q, np.tile([2.0, 0, 0], (101, 1))) * 0.01, axis=0)
    linear, angular = mounts.Track(t, at, q).twist()
    assert np.allclose(linear[5:-5], [2, 0, 0], atol=1e-2)
    assert np.allclose(angular, [0, 0, 0.5], atol=1e-6)
