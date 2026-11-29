"""ROS 2 bags (MCAP): reading, topic choice, timing faults, and conversion to LeRobot."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("mcap_ros2")
from mcap_ros2.writer import Writer  # noqa: E402

from robolint import Severity, lint  # noqa: E402
from robolint.cli import main  # noqa: E402
from robolint.dataset import DatasetError, load_dataset  # noqa: E402

TIME = "int32 sec\nuint32 nanosec"
HEADER = "builtin_interfaces/Time stamp\nstring frame_id"
SEP = "=" * 80
JOINT_STATE = (
    "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n"
    f"{SEP}\nMSG: std_msgs/Header\n{HEADER}\n{SEP}\nMSG: builtin_interfaces/Time\n{TIME}"
)
ARRAY = (
    "std_msgs/MultiArrayLayout layout\nfloat64[] data\n"
    f"{SEP}\nMSG: std_msgs/MultiArrayLayout\nstd_msgs/MultiArrayDimension[] dim\nuint32 data_offset\n"
    f"{SEP}\nMSG: std_msgs/MultiArrayDimension\nstring label\nuint32 size\nuint32 stride"
)
IMAGE = (
    "std_msgs/Header header\nuint32 height\nuint32 width\nstring encoding\nuint8 is_bigendian\nuint32 step\nuint8[] data\n"
    f"{SEP}\nMSG: std_msgs/Header\n{HEADER}\n{SEP}\nMSG: builtin_interfaces/Time\n{TIME}"
)
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FPS = 30


def write_bag(path, *, n=150, seed=0, fault=None, camera=False, header_stamps=True, action=True):
    rng = np.random.default_rng(seed)
    t_ = np.arange(n) / FPS
    a = np.column_stack([20 * np.sin(2 * np.pi * (0.2 + 0.05 * j) * t_ + j) for j in range(6)])
    a += rng.normal(0, 0.1, a.shape)
    if fault == "dead":
        a[:] = a[0]
    if fault == "spike":
        a[n // 2, 1] += 150.0
    s = np.vstack([a[:2], a[:-2]]) + rng.normal(0, 0.05, a.shape)
    if fault == "dead":
        s = np.tile(s[0], (n, 1)) + rng.normal(0, 1e-4, s.shape)
    stamps = (1_700_000_000 + t_) * 1e9
    if fault == "dropped":
        stamps[n // 2 :] += 10 / FPS * 1e9
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        w = Writer(f)
        js = w.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE)
        arr = w.register_msgdef("std_msgs/msg/Float64MultiArray", ARRAY)
        img = w.register_msgdef("sensor_msgs/msg/Image", IMAGE) if camera else None
        for i in range(n):
            ns = int(stamps[i])
            hdr = {"stamp": {"sec": ns // 10**9, "nanosec": ns % 10**9}, "frame_id": ""}
            if not header_stamps:
                hdr["stamp"] = {"sec": 0, "nanosec": 0}
            if action:
                w.write_message(
                    "/leader/command",
                    arr,
                    {"layout": {"dim": [], "data_offset": 0}, "data": a[i].tolist()},
                    log_time=ns - 1000,
                    publish_time=ns - 1000,
                )
            w.write_message(
                "/joint_states",
                js,
                {"header": hdr, "name": JOINTS, "position": s[i].tolist(), "velocity": [], "effort": []},
                log_time=ns,
                publish_time=ns,
            )
            if img is not None:
                w.write_message(
                    "/camera/image_raw",
                    img,
                    {
                        "header": hdr,
                        "height": 2,
                        "width": 2,
                        "encoding": "rgb8",
                        "is_bigendian": 0,
                        "step": 6,
                        "data": [0] * 12,
                    },
                    log_time=ns,
                    publish_time=ns,
                )
        w.finish()
    return path


def make_bags(root, faults=None, n_bags=6, **kw):
    faults = faults or {}
    for e in range(n_bags):
        bag = root / f"take_{e:02d}"
        bag.mkdir(parents=True)
        (bag / "metadata.yaml").write_text("rosbag2_bagfile_information: {}\n")
        write_bag(bag / f"take_{e:02d}_0.mcap", seed=e, fault=faults.get(e), **kw)
    return root


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ROBOLINT_CACHE", str(tmp_path / "cache"))


def test_clean_bags_pass(tmp_path):
    r = lint(make_bags(tmp_path / "bags"))
    assert len(r.dataset.episodes) == 6
    assert r.dataset.fps == pytest.approx(FPS, rel=0.01)
    assert r.bad_episodes(Severity.ERROR) == []
    assert r.extra["ros2"]["state_topic"] == "/joint_states"
    assert r.extra["ros2"]["action_topic"] == "/leader/command"
    assert r.dataset.feature_names("observation.state") == JOINTS


def test_faults_found_in_the_right_bag(tmp_path):
    r = lint(make_bags(tmp_path / "bags", {1: "dead", 3: "spike", 4: "dropped"}))
    codes = {e: {f.code for f in r.episode_findings(e)} for e in range(6)}
    assert r.bad_episodes(Severity.ERROR) == [1, 4]  # dead episode and lost frames are errors
    assert "DEAD_EPISODE" in codes[1]
    assert any("SPIKE" in c for c in codes[3])
    assert any("GAP" in c or "DROP" in c for c in codes[4])
    assert not codes[0] and not codes[2] and not codes[5]
    assert r.episode_sources()["4"] == "take_04"
    d = r.to_dict()
    assert d["ros2"]["episode_bags"]["1"] == "take_01"


def test_log_time_used_without_header_stamps(tmp_path):
    r = lint(write_bag(tmp_path / "one.mcap", header_stamps=False))
    assert len(r.dataset.episodes) == 1
    assert r.dataset.fps == pytest.approx(FPS, rel=0.01)


def test_cameras_listed_and_missing_action_noted(tmp_path):
    r = lint(make_bags(tmp_path / "bags", n_bags=3, camera=True, action=False))
    ros = r.extra["ros2"]
    assert ros["camera_topics"] == ["/camera/image_raw"]
    assert ros["action_topic"] is None
    assert any("no command topic" in n for n in ros["notes"])
    assert any("not checked yet" in n for n in ros["notes"])


def test_bad_topic_names_list_what_exists(tmp_path):
    make_bags(tmp_path / "bags", n_bags=2)
    with pytest.raises(DatasetError, match="/joint_states"):
        lint(tmp_path / "bags", state_topic="/nope")


def test_conversion_is_cached_and_redone_when_a_bag_changes(tmp_path):
    bags = make_bags(tmp_path / "bags", n_bags=2)
    r1 = lint(bags)
    r2 = lint(bags)
    assert r1.dataset.root == r2.dataset.root
    write_bag(bags / "take_01" / "take_01_0.mcap", seed=1, fault="dead")
    r3 = lint(bags)
    assert r3.dataset.root != r1.dataset.root
    assert r3.bad_episodes(Severity.ERROR) == [1]


def test_convert_command_writes_a_lerobot_dataset(tmp_path, capsys):
    bags = make_bags(tmp_path / "bags", n_bags=3)
    out = tmp_path / "lerobot"
    assert main(["convert", str(bags), str(out), "--task", "pick the cube"]) == 0
    assert "3 episodes" in capsys.readouterr().out
    ds = load_dataset(out)
    assert len(ds.episodes) == 3
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["features"]["action"]["shape"] == [6]
    assert ds.episodes[0].tasks == ["pick the cube"]
    assert main(["convert", str(bags), str(out)]) == 2  # refuses to overwrite
    assert main(["check", str(out), "--fail-on-error"]) == 0


def test_check_command_names_bags(tmp_path, capsys):
    bags = make_bags(tmp_path / "bags", {2: "dead"}, n_bags=3)
    assert main(["check", str(bags), "--fail-on-error", "--no-color"]) == 1
    out = capsys.readouterr().out
    assert "episode 2 = take_02" in out
    assert "state from /joint_states" in out
