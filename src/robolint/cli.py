"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, ros2
from .api import lint
from .audit_report import write_audit_report
from .badge import write_badge
from .checks import Config
from .dataset import DatasetError
from .export import export_clean
from .findings import ScoreWeights, Severity
from .report import audit_markdown, write_exclude, write_html, write_json, write_text


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--videos", action="store_true", help="also check camera streams (downloads videos; needs PyAV)")
    p.add_argument("--revision", help="Hub revision (branch, tag, or commit)")
    p.add_argument("--cache-dir", help="where to cache Hub downloads")
    p.add_argument("--max-episodes", type=int, help="only check the first N episodes (quick look)")
    p.add_argument(
        "--cache-mb",
        type=float,
        help="decoded frame data kept in memory, in MB (default 512); larger datasets are streamed from disk",
    )
    p.add_argument(
        "--weight",
        action="append",
        metavar="KEY=W",
        help="change how much of the score a finding takes (0 to 1): KEY is error, warning or info "
        "(episode findings), dataset-error, dataset-warning or dataset-info, or a finding code "
        "such as IDLE_PADDING; repeatable",
    )
    r = p.add_argument_group("ROS 2 bags (an .mcap file, or a folder of bags, one per episode)")
    r.add_argument(
        "--state-topic",
        help="topic with the measured joint state (default: /joint_states or the only JointState topic)",
    )
    r.add_argument(
        "--action-topic",
        help="topic with the commands sent to the robot (default: the busiest topic named like command, action, leader, joy)",
    )
    k = p.add_argument_group("columns (found automatically unless given)")
    k.add_argument(
        "--action-key",
        action="append",
        metavar="COLUMN",
        help="data column that makes up the action; repeat to join several side by side, in order "
        "(e.g. --action-key action.left --action-key action.right)",
    )
    k.add_argument("--state-key", action="append", metavar="COLUMN", help="the same for observation.state")
    k.add_argument(
        "--gripper",
        action="append",
        metavar="DIM",
        help="action dimension that is a gripper, by name or 0-based index; repeat for each gripper",
    )
    k.add_argument(
        "--state-gripper",
        action="append",
        metavar="DIM",
        help="state dimension that is a gripper (default: the same name, or the same index if action "
        "and state have the same width)",
    )


def _dim(v: str) -> str | int:
    return int(v) if v.lstrip("-").isdigit() else v


def _weights(items: list[str] | None) -> ScoreWeights:
    overrides: dict[str, float] = {}
    for item in items or ():
        key, sep, value = item.partition("=")
        try:
            overrides[key] = float(value)
        except ValueError:
            raise ValueError(f"--weight expects KEY=W with a number W, got {item!r}") from None
        if not sep:
            raise ValueError(f"--weight expects KEY=W, got {item!r}")
    return ScoreWeights().with_overrides(overrides)


def _config(args: argparse.Namespace) -> Config:
    return Config(
        score_weights=_weights(args.weight),
        action_keys=tuple(args.action_key or ()),
        state_keys=tuple(args.state_key or ()),
        gripper_dims=tuple(_dim(v) for v in args.gripper or ()),
        state_gripper_dims=tuple(_dim(v) for v in args.state_gripper or ()),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="robolint",
        description="Quality checks for robot learning datasets in LeRobot format.",
    )
    parser.add_argument("--version", action="version", version=f"robolint {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="check one dataset (local folder or Hub repo id like lerobot/pusht)")
    c.add_argument("source")
    _common(c)
    c.add_argument("--json", type=Path, help="write the full report as JSON")
    c.add_argument("--html", type=Path, help="write a shareable HTML report")
    c.add_argument(
        "--audit-report",
        type=Path,
        help="write a client-facing audit report (HTML; prints cleanly to PDF)",
    )
    c.add_argument("--client", help="client name shown on the audit report")
    c.add_argument("--badge", type=Path, help="write an SVG badge with the grade, for a dataset card or README")
    c.add_argument("--exclude-out", type=Path, help="write flagged episode indices, one per line")
    c.add_argument(
        "--exclude-level",
        choices=["error", "warning"],
        default="error",
        help="minimum severity for --exclude-out (default: error)",
    )
    c.add_argument(
        "--export-clean",
        type=Path,
        metavar="DIR",
        help="write a training-ready copy of the dataset without the flagged episodes (see --exclude-level)",
    )
    c.add_argument(
        "--trim-idle",
        action="store_true",
        help="with --export-clean, also cut idle lead-in and tail frames from kept episodes, keeping "
        "0.25 s before motion starts and after it ends (LeRobot v3; videos are not re-encoded)",
    )
    c.add_argument(
        "--learned",
        action="store_true",
        help="also train small policies on the data and flag episodes the rest of the dataset disagrees with",
    )
    c.add_argument(
        "--learned-threshold", type=float, default=6.0, help="score above which --learned flags an episode (default 6)"
    )
    c.add_argument(
        "--learned-top",
        type=float,
        default=0.0,
        metavar="PCT",
        help="also flag the worst PCT percent of episodes by the --learned score (e.g. 15 before --export-clean)",
    )
    c.add_argument("--fail-under", type=float, help="exit 1 if the score is below this (for CI)")
    c.add_argument(
        "--fail-on-error",
        action="store_true",
        help="exit 1 if any episode or the dataset has an error-level finding (for CI)",
    )
    c.add_argument("--no-color", action="store_true")

    v = sub.add_parser("convert", help="convert ROS 2 bags (.mcap) to a LeRobot v3 dataset")
    v.add_argument("source", help="an .mcap file or a folder of bags, one per episode")
    v.add_argument("out", type=Path, help="new folder for the LeRobot dataset")
    v.add_argument("--state-topic")
    v.add_argument("--action-topic")
    v.add_argument("--task", help="task description stored with every episode (default: the folder name)")
    v.add_argument("--fps", type=float, help="frame rate to record (default: measured from the state topic)")

    a = sub.add_parser("audit", help="check many datasets and write a summary table")
    a.add_argument("sources", nargs="*", help="local folders or Hub repo ids")
    a.add_argument("--from-file", type=Path, help="file with one dataset per line")
    _common(a)
    a.add_argument("--out", type=Path, default=Path("robolint-audit"), help="output folder (default: robolint-audit)")
    return parser


def _cmd_check(args: argparse.Namespace) -> int:
    try:
        cfg = _config(args)
    except ValueError as e:
        print(f"robolint: {e}", file=sys.stderr)
        return 2
    try:
        result = lint(
            args.source,
            videos=args.videos,
            revision=args.revision,
            cache_dir=args.cache_dir,
            max_episodes=args.max_episodes,
            cache_mb=args.cache_mb,
            config=cfg,
            state_topic=args.state_topic,
            action_topic=args.action_topic,
            fetch_videos=args.videos or args.export_clean is not None,
            learned=args.learned,
            learned_threshold=args.learned_threshold,
            learned_top=args.learned_top / 100,
        )
    except DatasetError as e:
        print(f"robolint: {e}", file=sys.stderr)
        return 2
    write_text(result, color=False if args.no_color else None)
    level = Severity.ERROR if args.exclude_level == "error" else Severity.WARNING
    if "ros2" in result.extra:
        r = result.extra["ros2"]
        print(f"  ROS 2: state from {r['state_topic']}, actions from {r['action_topic'] or '(none)'}")
        for note in r["notes"]:
            print(f"  note: {note}")
        bags = result.episode_sources()
        bad = result.bad_episodes(level)
        for e in bad[:20]:
            print(f"  episode {e} = {bags.get(str(e), '?')}")
        if len(bad) > 20:
            print(f"  ... {len(bad) - 20} more (all listed in --json)")
    if args.json:
        write_json(result, args.json)
        print(f"  JSON report: {args.json}")
    if args.html:
        write_html(result, args.html)
        print(f"  HTML report: {args.html}")
    if args.audit_report:
        imp = write_audit_report(result, args.audit_report, client=args.client)
        print(
            f"  Audit report: {args.audit_report} "
            f"({len(imp.drop_episodes)} episodes to remove, {imp.trim_frames:,} idle frames to trim)"
        )
    if args.badge:
        write_badge(result.scores.grade, result.scores.dataset_score, args.badge)
        print(f"  Badge: {args.badge}")
    if args.exclude_out:
        n = write_exclude(result, args.exclude_out, level)
        print(f"  {n} episode indices written to {args.exclude_out}")
    if args.export_clean:
        drop = set(result.bad_episodes(level))
        reasons: dict[int, list[str]] = {}
        for f in result.findings:
            if f.episode in drop and f.severity >= level:
                reasons.setdefault(f.episode, []).append(f.code)
        trim = idle_trims(result, drop, margin_s=0.25) if args.trim_idle else None
        try:
            summary = export_clean(result.dataset, args.export_clean, drop, reasons, trim=trim)
        except DatasetError as e:
            print(f"robolint: {e}", file=sys.stderr)
            return 2
        print(
            f"  Clean dataset: {summary.out} ({summary.kept} episodes, {summary.frames:,} frames; "
            f"{summary.dropped} dropped"
            + (f", {summary.trimmed_frames:,} idle frames trimmed" if args.trim_idle else "")
            + ")"
        )
    if args.fail_under is not None and result.scores.dataset_score < args.fail_under:
        return 1
    if args.fail_on_error and (
        result.scores.episodes_with_errors or any(f.severity >= Severity.ERROR for f in result.dataset_findings)
    ):
        return 1
    return 0


def idle_trims(result, drop: set[int], margin_s: float = 0.25) -> dict[int, tuple[int, int]]:
    """Frames to cut from each kept episode with IDLE_PADDING, leaving margin_s of rest at each end."""
    fps = float(result.dataset.fps or 0)
    keep = max(0, round(margin_s * fps)) if fps > 0 else 0
    out: dict[int, tuple[int, int]] = {}
    for f in result.findings:
        if f.code != "IDLE_PADDING" or f.episode is None or f.episode in drop:
            continue
        lead = max(0, int(f.details.get("lead_frames", 0) or 0) - keep)
        tail = max(0, int(f.details.get("tail_frames", 0) or 0) - keep)
        if lead + tail:
            out[f.episode] = (lead, tail)
    return out


def _cmd_convert(args: argparse.Namespace) -> int:
    out: Path = args.out
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        print(f"robolint convert: {out} already exists and is not empty", file=sys.stderr)
        return 2
    try:
        conv = ros2.convert(
            args.source, out, state_topic=args.state_topic, action_topic=args.action_topic, task=args.task, fps=args.fps
        )
    except DatasetError as e:
        print(f"robolint convert: {e}", file=sys.stderr)
        return 2
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    print(
        f"Wrote {out}: {info['total_episodes']} episodes, {info['total_frames']:,} frames at {info['fps']} fps "
        f"(state {conv.state_topic}, actions {conv.action_topic or '(none)'})"
    )
    for note in conv.warnings:
        print(f"  note: {note}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    sources = list(args.sources)
    if args.from_file:
        for line in args.from_file.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                sources.append(line)
    if not sources:
        print("robolint audit: no datasets given", file=sys.stderr)
        return 2
    try:
        cfg = _config(args)
    except ValueError as e:
        print(f"robolint audit: {e}", file=sys.stderr)
        return 2
    out: Path = args.out
    (out / "reports").mkdir(parents=True, exist_ok=True)
    summary = []
    for i, src in enumerate(sources, 1):
        print(f"[{i}/{len(sources)}] {src} ...", flush=True)
        safe = src.replace("/", "__").replace("\\", "__")
        try:
            r = lint(
                src,
                videos=args.videos,
                revision=args.revision,
                cache_dir=args.cache_dir,
                max_episodes=args.max_episodes,
                cache_mb=args.cache_mb,
                config=cfg,
                state_topic=args.state_topic,
                action_topic=args.action_topic,
            )
        except Exception as e:  # noqa: BLE001 - keep going across many datasets
            msg = str(e).replace("|", "/").replace("\n", " ")[:200]
            print(f"    failed: {msg}")
            summary.append({"source": src, "error": msg})
            continue
        d = r.to_dict()
        write_json(r, out / "reports" / f"{safe}.json")
        write_html(r, out / "reports" / f"{safe}.html")
        print(
            f"    score {r.scores.dataset_score:.1f} ({r.scores.grade}), "
            f"{r.scores.episodes_with_errors}/{len(r.dataset.episodes)} episodes with errors"
        )
        d.pop("findings", None)
        d.pop("episode_scores", None)
        summary.append(d)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(audit_markdown(summary), encoding="utf-8")
    print(f"\nAudit written to {out}/summary.md (per-dataset reports in {out}/reports/)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check":
        return _cmd_check(args)
    if args.command == "convert":
        return _cmd_convert(args)
    return _cmd_audit(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
