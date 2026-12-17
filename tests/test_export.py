"""--export-clean: a loadable LeRobot dataset without the flagged episodes."""

from __future__ import annotations

import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from robolint import Severity, lint
from robolint.cli import main
from robolint.dataset import DatasetError
from robolint.export import export_clean

from .synth import make_dataset

FAULTS = {1: ["dead"], 4: ["nan"], 7: ["dropped"]}


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_export_drops_flagged_and_renumbers(tmp_path, version):
    src = make_dataset(tmp_path / "src", version=version, n_eps=10, faults=FAULTS)
    r = lint(src)
    bad = r.bad_episodes(Severity.ERROR)
    assert bad == [1, 4, 7]
    out = tmp_path / "clean"
    s = export_clean(r.dataset, out, set(bad), {})
    assert (s.kept, s.dropped) == (7, 3)

    r2 = lint(out)
    assert [ep.index for ep in r2.dataset.episodes] == list(range(7))
    assert r2.bad_episodes(Severity.ERROR) == []
    assert not [f for f in r2.dataset_findings if f.severity >= Severity.WARNING]  # metadata all consistent
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 7 and info["total_frames"] == s.frames == 7 * 150

    # global index runs 0..N-1 in episode order; frames are the same ones as before
    tables = [pq.read_table(f) for f in sorted((out / "data").rglob("*.parquet"))]
    idx = np.concatenate([t.column("index").to_numpy() for t in tables])
    ep = np.concatenate([t.column("episode_index").to_numpy() for t in tables])
    order = np.lexsort((idx, ep))
    assert np.array_equal(idx[order], np.arange(len(idx)))
    old = r.dataset.episodes[2].frames["action"]  # old episode 2 is new episode 1
    assert np.allclose(r2.dataset.episodes[1].frames["action"], old)

    rec = json.loads((out / "meta" / "robolint_export.json").read_text())
    assert [d["episode_index"] for d in rec["dropped"]] == [1, 4, 7]
    assert rec["new_episode_index"]["8"] == 5


def test_stats_recomputed_from_kept_frames(tmp_path):
    src = make_dataset(tmp_path / "src", n_eps=6, faults={2: ["spike"]})
    (src / "meta" / "stats.json").write_text(
        json.dumps(
            {
                "action": {
                    "min": [0] * 6,
                    "max": [999] * 6,
                    "mean": [0] * 6,
                    "std": [1] * 6,
                    "count": [1],
                    "q01": [0] * 6,
                    "q99": [0] * 6,
                }
            }
        )
    )
    r = lint(src)
    out = tmp_path / "clean"
    export_clean(r.dataset, out, {2}, {})
    st = json.loads((out / "meta" / "stats.json").read_text())["action"]
    kept = np.concatenate([lint(out).dataset.episodes[i].frames["action"] for i in range(5)])
    assert np.allclose(st["max"], kept.max(0), atol=1e-4)
    assert np.allclose(st["mean"], kept.mean(0), atol=1e-3)
    assert st["count"] == [len(kept)]
    assert np.allclose(st["q99"], np.quantile(kept, 0.99, axis=0), atol=1e-3)


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_export_keeps_videos_playable(tmp_path, version):
    pytest.importorskip("av")
    src = make_dataset(tmp_path / "src", version=version, n_eps=4, videos=True, faults={1: ["dead"]})
    r = lint(src, videos=True)
    out = tmp_path / "clean"
    export_clean(r.dataset, out, {1}, {})
    r2 = lint(out, videos=True)
    assert len(r2.dataset.episodes) == 3
    assert all(ep.videos and ep.videos[0].path.exists() for ep in r2.dataset.episodes)
    assert not [f for f in r2.findings if f.severity >= Severity.WARNING]


def test_cli_export_and_refusals(tmp_path, capsys):
    src = make_dataset(tmp_path / "src", n_eps=6, faults={3: ["dead"]})
    out = tmp_path / "clean"
    assert main(["check", str(src), "--export-clean", str(out), "--no-color"]) == 0
    assert "5 episodes" in capsys.readouterr().out
    assert main(["check", str(src), "--export-clean", str(out)]) == 2  # not empty
    assert main(["check", str(src), "--export-clean", str(src / "inside")]) == 2
    assert main(["check", str(src), "--max-episodes", "3", "--export-clean", str(tmp_path / "q")]) == 2
    with pytest.raises(DatasetError):
        export_clean(lint(src).dataset, tmp_path / "all", set(range(6)), {})


def test_fail_on_error(tmp_path):
    clean = make_dataset(tmp_path / "a", n_eps=4)
    bad = make_dataset(tmp_path / "b", n_eps=4, faults={0: ["dead"]})
    assert main(["check", str(clean), "--fail-on-error"]) == 0
    assert main(["check", str(bad), "--fail-on-error"]) == 1


def test_export_from_ros2_bags(tmp_path, monkeypatch):
    pytest.importorskip("mcap_ros2")
    from .test_ros2 import make_bags

    monkeypatch.setenv("ROBOLINT_CACHE", str(tmp_path / "cache"))
    bags = make_bags(tmp_path / "bags", {0: "dead"}, n_bags=4)
    out = tmp_path / "clean"
    assert main(["check", str(bags), "--export-clean", str(out)]) == 0
    r = lint(out)
    assert len(r.dataset.episodes) == 3 and r.bad_episodes(Severity.ERROR) == []


def test_trim_idle_cuts_padding_and_keeps_frames_aligned(tmp_path):
    from robolint.cli import idle_trims

    src = make_dataset(tmp_path / "src", n_eps=5, faults={2: ["idle"], 3: ["dead"]})
    r = lint(src)
    trim = idle_trims(r, {3}, margin_s=0.25)
    assert list(trim) == [2] and trim[2][0] > 50
    out = tmp_path / "clean"
    s = export_clean(r.dataset, out, {3}, {}, trim=trim)
    lead, tail = trim[2]
    assert s.trimmed_frames == lead + tail and s.frames == 4 * 150 - lead - tail

    r2 = lint(out)
    ep = r2.dataset.episodes[2]  # old 2 stays new 2 (old 3 was dropped after it)
    assert ep.length == 150 - lead - tail
    assert np.allclose(ep.frames["action"], r.dataset.episodes[2].frames["action"][lead : 150 - tail])
    assert not [f for f in r2.findings if f.code == "IDLE_PADDING" and f.severity >= Severity.WARNING]
    assert not [f for f in r2.dataset_findings if f.severity >= Severity.WARNING]
    t = pq.read_table(sorted((out / "data").rglob("*.parquet"))[0])
    m = t.column("episode_index").to_numpy() == 2
    assert t.column("frame_index").to_numpy()[m][0] == 0 and abs(t.column("timestamp").to_numpy()[m][0]) < 1e-6
    rec = json.loads((out / "meta" / "robolint_export.json").read_text())
    assert rec["trimmed"] == [{"episode_index": 2, "lead_frames": lead, "tail_frames": tail}]


def test_trim_idle_moves_video_clip_boundaries(tmp_path):
    pytest.importorskip("av")
    src = make_dataset(tmp_path / "src", n_eps=3, videos=True, faults={1: ["idle"]})
    r = lint(src, videos=True)
    out = tmp_path / "clean"
    from robolint.cli import idle_trims

    trim = idle_trims(r, set())
    export_clean(r.dataset, out, set(), {}, trim=trim)
    r2 = lint(out, videos=True)  # video length, sync and frame checks all run against the moved boundaries
    assert not [f for f in r2.findings if f.code.startswith("VIDEO") and f.severity >= Severity.WARNING]
    old = pq.read_table(sorted((src / "meta" / "episodes").rglob("*.parquet"))[0])
    new = pq.read_table(sorted((out / "meta" / "episodes").rglob("*.parquet"))[0])
    col = [c for c in new.column_names if c.endswith("/from_timestamp")][0]
    lead = trim[1][0]
    assert abs(new.column(col).to_numpy()[1] - (old.column(col).to_numpy()[1] + lead / 30)) < 1e-6


def test_trim_refused_on_v2(tmp_path):
    src = make_dataset(tmp_path / "src", version="v2.1", n_eps=3, faults={1: ["idle"]})
    with pytest.raises(DatasetError):
        export_clean(lint(src).dataset, tmp_path / "o", set(), {}, trim={1: (10, 0)})
