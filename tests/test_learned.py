"""--learned: flags episodes the rest of the data disagrees with, and nothing else."""

from __future__ import annotations

from robolint import lint
from robolint.cli import main

from .synth import make_dataset


def test_flags_the_contradicting_episode_only(tmp_path):
    src = make_dataset(tmp_path / "ds", n_eps=30, faults={5: ["state_unrelated"], 9: ["dead"]})
    r = lint(src, learned=True)
    flagged = sorted(f.episode for f in r.findings if f.code == "POLICY_OUTLIER")
    assert flagged == [5]  # episode 9 already has an error, so it is left out


def test_off_by_default_and_skips_small_datasets(tmp_path):
    src = make_dataset(tmp_path / "ds", n_eps=8)
    assert not [f for f in lint(src).findings if f.code.startswith(("POLICY", "LEARNED"))]
    assert any(f.code == "LEARNED_SKIPPED" for f in lint(src, learned=True).findings)


def test_cli_flag(tmp_path, capsys):
    src = make_dataset(tmp_path / "ds", n_eps=25, faults={3: ["state_unrelated"]})
    assert main(["check", str(src), "--learned", "--no-color"]) == 0
    assert "POLICY_OUTLIER" in capsys.readouterr().out


def test_top_share_flags_the_worst_episodes(tmp_path):
    src = make_dataset(tmp_path / "ds", n_eps=20, faults={5: ["state_unrelated"]})
    r = lint(src, learned=True, learned_top=0.10)
    flagged = sorted(f.episode for f in r.findings if f.code == "POLICY_OUTLIER")
    assert len(flagged) == 2 and 5 in flagged
