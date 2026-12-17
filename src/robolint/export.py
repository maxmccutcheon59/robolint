"""Write a copy of a LeRobot dataset without the episodes robolint flagged.

The copy is a complete dataset that LeRobot loads as usual: the kept episodes are renumbered
0..N-1, the global frame index, episode metadata, totals and splits are rewritten to match, and
meta/stats.json is recomputed for the numeric features from the kept frames only, so a policy
trained on the copy is not normalized by the dropped data. Camera files are copied unchanged:
in v3 the kept episodes still point into the same video files (the dropped clips are simply no
longer referenced); in v2 each kept episode's video is copied under its new number.
meta/robolint_export.json records which episodes were dropped and why, and the old -> new numbering.

With `trim`, idle lead-in and tail frames are also cut from kept episodes (v3 only). No video is
re-encoded: each episode's clip boundaries (from_timestamp/to_timestamp) move inward, and its
frame_index and timestamp restart at 0, so frames and images stay aligned.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import __version__
from .dataset import Dataset, DatasetError

SKIP_TOP = {"data", "meta", "videos", ".cache", ".git", ".huggingface"}


@dataclass
class ExportSummary:
    out: Path
    kept: int
    dropped: int
    frames: int
    trimmed_frames: int = 0


def _check_out(ds: Dataset, out: Path) -> None:
    src = ds.root.resolve()
    dst = out.resolve()
    if dst == src or src in dst.parents or dst in src.parents:
        raise DatasetError(f"--export-clean folder {out} must be outside the dataset folder")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise DatasetError(f"--export-clean folder {out} already exists and is not empty")


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = src.resolve()  # Hub caches keep files as symlinks into a blob store
    try:
        os.link(src, dst)  # same disk: no extra space
    except OSError:
        shutil.copy2(src, dst)


def _remap(col: pa.ChunkedArray | pa.Array, mapping: np.ndarray) -> pa.Array:
    old = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.int64)
    return pa.array(mapping[old], type=pa.int64())


def _set(t: pa.Table, name: str, arr: pa.Array) -> pa.Table:
    i = t.schema.get_field_index(name)
    arr = arr.cast(t.schema.field(name).type)
    return t.set_column(i, name, arr)


def _stats(values: list[np.ndarray], old: dict[str, Any]) -> dict[str, Any]:
    x = np.concatenate(values).astype(np.float64)
    if x.ndim == 1:
        x = x[:, None]
    x = x[np.all(np.isfinite(x), axis=1)] if len(x) else x
    if len(x) == 0:
        return old
    new: dict[str, Any] = {
        "min": x.min(0).tolist(),
        "max": x.max(0).tolist(),
        "mean": x.mean(0).tolist(),
        "std": x.std(0).tolist(),
        "count": [len(x)],
    }
    for k in old:  # LeRobot >= 0.4 also stores quantiles such as q01 and q99
        if k.startswith("q") and k[1:].isdigit():
            new[k] = np.quantile(x, int(k[1:]) / 100, axis=0).tolist()
    # keep the old layout: scalar features stored as [v] stay [v]
    return {k: new.get(k, v) for k, v in old.items()} | {k: v for k, v in new.items() if k not in old}


def export_clean(
    ds: Dataset,
    out: str | Path,
    drop: set[int],
    reasons: dict[int, list[str]],
    trim: dict[int, tuple[int, int]] | None = None,
) -> ExportSummary:
    """Write `ds` without the episodes in `drop` to the new folder `out`.

    trim: old episode index -> (frames to cut at the start, frames to cut at the end)."""
    if ds.format != "lerobot":
        raise DatasetError("--export-clean writes LeRobot datasets; this source is not one")
    if ds.partial:
        raise DatasetError("--export-clean needs every episode checked; run without --max-episodes")
    out = Path(out)
    _check_out(ds, out)
    missing = sorted({str(v.path.relative_to(ds.root)) for ep in ds.episodes for v in ep.videos if not v.path.exists()})
    if missing:
        raise DatasetError(
            f"{len(missing)} camera files are missing from the source (first: {missing[0]}), so the copy "
            "would be incomplete"
        )
    root = ds.root
    v3 = ds.major_version >= 3
    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    chunks = int(info.get("chunks_size") or 1000)

    # Episode numbering. Episodes in the data that the loader saw but did not keep never happen:
    # every episode with rows is in ds.episodes.
    present = sorted(ep.index for ep in ds.episodes)
    kept = [e for e in present if e not in drop]
    if not kept:
        raise DatasetError("every episode would be dropped; nothing to export")
    top = max(present + list(drop)) + 1
    new_of = np.full(top, -1, dtype=np.int64)
    new_of[kept] = np.arange(len(kept))
    src_len = {ep.index: ep.length for ep in ds.episodes}
    cut = {e: (int(a), int(b)) for e, (a, b) in (trim or {}).items() if e in src_len and e not in drop and a + b > 0}
    if cut and not v3:
        raise DatasetError("trimming idle frames needs a LeRobot v3 dataset (v2 stores one video per episode)")
    for e, (a, b) in cut.items():
        if a < 0 or b < 0 or a + b >= src_len[e]:
            raise DatasetError(f"cannot trim {a} + {b} frames from episode {e} of {src_len[e]}")
    lead = np.zeros(top, dtype=np.int64)
    tail = np.zeros_like(lead)
    for e, (a, b) in cut.items():
        lead[e], tail[e] = a, b
    lengths = {e: n - int(lead[e]) - int(tail[e]) for e, n in src_len.items()}
    fps = float(info.get("fps") or 0)
    if cut and fps <= 0:
        raise DatasetError("trimming needs the dataset's fps in meta/info.json")
    start = np.zeros(top, dtype=np.int64)
    acc = 0
    for e in kept:
        start[e] = acc
        acc += lengths[e]

    files = sorted((root / "data").rglob("*.parquet"))
    numeric: dict[str, list[np.ndarray]] = {}
    features = info.get("features") or {}
    stat_keys = [
        k for k, v in features.items() if isinstance(v, dict) and v.get("dtype") not in ("video", "image", "string")
    ]
    done_in_ep: dict[int, int] = {}
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        t = pq.read_table(f)
        if "episode_index" not in t.column_names:
            continue
        ep = np.asarray(t.column("episode_index").to_numpy(zero_copy_only=False))
        ok = np.isfinite(ep) if ep.dtype.kind == "f" else np.ones(len(ep), bool)
        epi = np.where(ok, ep, -1).astype(np.int64)
        keep = ok & (epi >= 0) & (epi < top)
        keep[keep] = new_of[epi[keep]] >= 0
        if not keep.any():
            continue
        t = t.filter(pa.array(keep))
        epi = epi[keep]
        # position of each row within its episode, continuing across files
        within = np.empty(len(epi), dtype=np.int64)
        for e in np.unique(epi):
            m = epi == e
            k0 = done_in_ep.get(int(e), 0)
            within[m] = k0 + np.arange(int(m.sum()))
            done_in_ep[int(e)] = k0 + int(m.sum())
        if cut:  # drop idle frames at either end, then renumber from the first kept frame
            n_src = np.array([src_len.get(int(x), 0) for x in epi])
            inside = (within >= lead[epi]) & (within < n_src - tail[epi])
            if not inside.any():
                continue
            t = t.filter(pa.array(inside))
            epi, within = epi[inside], within[inside] - lead[epi[inside]]
            if "frame_index" in t.column_names:
                t = _set(t, "frame_index", pa.array(within))
            if "timestamp" in t.column_names:
                ts = np.asarray(t.column("timestamp").to_numpy(zero_copy_only=False), dtype=np.float64)
                t = _set(t, "timestamp", pa.array(ts - lead[epi] / fps))
        t = _set(t, "episode_index", pa.array(new_of[epi]))
        if "index" in t.column_names:
            t = _set(t, "index", pa.array(start[epi] + within))
        rel = f.relative_to(root)
        if v3:
            dst = out / rel  # same file layout, so episode metadata keeps pointing at the right file
        else:
            # one file per episode; its name carries the episode number
            ne = int(new_of[epi[0]])
            template = info.get("data_path") or "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
            dst = out / template.format(episode_chunk=ne // chunks, episode_index=ne)
            if len(np.unique(epi)) > 1:
                raise DatasetError(f"{rel} holds more than one episode, which a v2 dataset does not allow")
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, dst)
        for k in stat_keys:
            if k in t.column_names:
                try:
                    a = t.column(k).combine_chunks()
                    if (
                        pa.types.is_list(a.type)
                        or pa.types.is_fixed_size_list(a.type)
                        or pa.types.is_large_list(a.type)
                    ):
                        w = len(a[0]) if len(a) else 0
                        vals = np.asarray(pc.list_flatten(a).to_numpy(zero_copy_only=False), dtype=np.float64)
                        vals = vals.reshape(len(a), w) if w else vals.reshape(len(a), 0)
                    else:
                        vals = np.asarray(a.to_numpy(zero_copy_only=False), dtype=np.float64)
                    numeric.setdefault(k, []).append(vals)
                except (pa.ArrowInvalid, pa.ArrowTypeError, ValueError, TypeError):
                    pass

    meta = out / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    # Episode metadata
    if v3:
        ep_files = sorted((root / "meta" / "episodes").rglob("*.parquet"))
        for f in ep_files:
            t = pq.read_table(f)
            e = np.asarray(t.column("episode_index").to_numpy(zero_copy_only=False), dtype=np.int64)
            m = (e >= 0) & (e < top)
            m[m] = new_of[e[m]] >= 0
            t = t.filter(pa.array(m))
            e = e[m]
            t = _set(t, "episode_index", pa.array(new_of[e]))
            if "dataset_from_index" in t.column_names:
                t = _set(t, "dataset_from_index", pa.array(start[e]))
            if "dataset_to_index" in t.column_names:
                t = _set(t, "dataset_to_index", pa.array(start[e] + np.array([lengths[int(x)] for x in e])))
            if "length" in t.column_names:
                t = _set(t, "length", pa.array([lengths[int(x)] for x in e]))
            if cut:  # move each trimmed clip's boundaries inward; the video files stay as they are
                for name in t.column_names:
                    if name.startswith("videos/") and name.endswith(("/from_timestamp", "/to_timestamp")):
                        v = np.asarray(t.column(name).to_numpy(zero_copy_only=False), dtype=np.float64)
                        shift = lead[e] / fps if name.endswith("from_timestamp") else -tail[e] / fps
                        t = _set(t, name, pa.array(v + shift))
            dst = out / f.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(t, dst)
        if (root / "videos").is_dir():
            for f in sorted((root / "videos").rglob("*")):
                if f.is_file():
                    _copy(f, out / f.relative_to(root))
    else:
        for name in ("episodes.jsonl", "episodes_stats.jsonl"):
            src = root / "meta" / name
            if not src.exists():
                continue
            lines = []
            for line in src.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                e = int(row.get("episode_index", -1))
                if 0 <= e < top and new_of[e] >= 0:
                    row["episode_index"] = int(new_of[e])
                    if name == "episodes.jsonl" and "length" in row:
                        row["length"] = lengths[e]
                    lines.append((row["episode_index"], json.dumps(row)))
            (meta / name).write_text("".join(s + "\n" for _, s in sorted(lines)), encoding="utf-8")
        vt = info.get("video_path")
        video_keys = [k for k, v in features.items() if isinstance(v, dict) and v.get("dtype") == "video"]
        if isinstance(vt, str):
            for e in kept:
                ne = int(new_of[e])
                for key in video_keys:
                    src = root / vt.format(video_key=key, episode_chunk=e // chunks, episode_index=e)
                    if src.exists():
                        _copy(src, out / vt.format(video_key=key, episode_chunk=ne // chunks, episode_index=ne))

    # Everything else in meta (tasks, info, stats) and at the top (README, .gitattributes)
    for f in (root / "meta").iterdir():
        if f.is_file() and f.name not in ("info.json", "stats.json", "episodes.jsonl", "episodes_stats.jsonl"):
            _copy(f, meta / f.name)
    for f in root.iterdir():
        if f.is_file() and f.name not in SKIP_TOP:
            _copy(f, out / f.name)

    stats_path = root / "meta" / "stats.json"
    if stats_path.exists() or numeric:
        old = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        new = dict(old)
        for k, vals in numeric.items():
            if k in ("episode_index", "index"):
                continue
            new[k] = _stats(vals, old.get(k, {"min": 0, "max": 0, "mean": 0, "std": 0, "count": 0}))
        (meta / "stats.json").write_text(json.dumps(new, indent=2), encoding="utf-8")

    frames = int(sum(lengths[e] for e in kept))
    info["total_episodes"] = len(kept)
    info["total_frames"] = frames
    if isinstance(info.get("splits"), dict):
        info["splits"] = {"train": f"0:{len(kept)}"}
    if not v3:
        info["total_chunks"] = (len(kept) - 1) // chunks + 1
        if "total_videos" in info:
            n_keys = len([k for k, v in features.items() if isinstance(v, dict) and v.get("dtype") == "video"])
            info["total_videos"] = len(kept) * n_keys
    (meta / "info.json").write_text(json.dumps(info, indent=4), encoding="utf-8")

    dropped = sorted(e for e in present if e in drop)
    record = {
        "tool": {"name": "robolint", "version": __version__},
        "source": ds.source,
        "dropped": [{"episode_index": e, "codes": sorted(set(reasons.get(e, [])))} for e in dropped],
        "new_episode_index": {str(e): int(new_of[e]) for e in kept},
        "trimmed": [
            {"episode_index": int(new_of[e]), "lead_frames": a, "tail_frames": b} for e, (a, b) in sorted(cut.items())
        ],
    }
    (meta / "robolint_export.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    trimmed = sum(a + b for a, b in cut.values())
    return ExportSummary(out=out, kept=len(kept), dropped=len(dropped), frames=frames, trimmed_frames=trimmed)
