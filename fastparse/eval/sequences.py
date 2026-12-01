"""Incremental parsing on recorded interaction sequences: speed, and agreement with a fresh full parse.

    fastparse-seq-eval --pipeline omniparser_v2 --split test        # every sequence of the split in data/manifest.json
    fastparse-seq-eval --pipeline omniparser_v2 data/sequences/<id>  # or sequence folders (tools/record_sequence.py)

Every frame is parsed twice with the same models: by an IncrementalParser (fastparse/incremental.py) that has seen
the frames before it, and by a fresh full parse, the reference. Per frame it records what the incremental parser
did (mode, share of the screen re-parsed, scroll shift), both times, and how its elements agree with the full parse:

  recall / precision   full-parse elements paired with an incremental one by box (IoU >= 0.5), and the reverse
  content              paired elements with the same type, text and caption, also split by where the element is:
                       in a re-parsed region (read from a crop) or carried over from earlier frames (scrolled or
                       unchanged; OCR reads the same text differently at another position, so a scroll alone can
                       change a full parse's reading of a line)
  exact                frames where every element pairs up with the same content

Agreement is over the frames the incremental parser did not fully parse (a full parse agrees by construction).
Writes results/incremental/<pipeline>_<device>_<time>.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from fastparse import paths
from fastparse.eval.data import load_manifest
from fastparse.eval.metrics import greedy_match
from fastparse.schema import ParseResult

SETTINGS = ("tile", "pixel_tol", "thin_px", "pad", "full_parse_frac", "caption_iou")


def agreement(inc: ParseResult, full: ParseResult) -> dict:
    """How the incremental parse's elements pair up with the full parse's."""
    def boxes(r):
        return np.array([e.bbox for e in r.elements], np.float64).reshape(-1, 4)

    def content(e):
        return e.type, e.text, e.caption

    def in_region(e):
        cx, cy = (e.bbox[0] + e.bbox[2]) / 2 * full.width, (e.bbox[1] + e.bbox[3]) / 2 * full.height
        return any(x1 <= cx < x2 and y1 <= cy < y2 for x1, y1, x2, y2 in inc.meta["incremental"]["regions"])

    match = greedy_match(boxes(full), boxes(inc), None)
    pairs = [(full.elements[i], inc.elements[j]) for i, j in enumerate(match) if j >= 0]
    same = [content(a) == content(b) for a, b in pairs]
    region = [in_region(a) for a, _ in pairs]
    n_full, n_inc = len(full.elements), len(inc.elements)
    return {"n_full": n_full, "n_inc": n_inc, "paired": len(pairs), "same": sum(same),
            "paired_region": sum(region), "same_region": sum(s and r for s, r in zip(same, region)),
            "exact": sum(same) == n_full == n_inc}


def summarize(frames: list[dict]) -> dict:
    def ratio(a, b):
        return round(a / b, 4) if b else None

    def ms(key):
        v = np.array([f[key] for f in frames])
        return {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "sum": float(v.sum())}

    checked = [f for f in frames if f["mode"] != "full"]
    total = {k: sum(f[k] for f in checked) for k in ("n_full", "n_inc", "paired", "same", "paired_region",
                                                     "same_region")}
    inc, full = ms("inc_ms"), ms("full_ms")
    return {"frames": len(frames),
            "modes": {m: sum(f["mode"] == m for f in frames) for m in ("full", "partial", "unchanged")},
            "reparsed_frac_mean": round(float(np.mean([f["reparsed_frac"] for f in frames])), 4),
            "inc_ms": inc, "full_ms": full, "speedup": ratio(full["sum"], inc["sum"]),
            "checked_frames": len(checked),
            "recall": ratio(total["paired"], total["n_full"]),
            "precision": ratio(total["paired"], total["n_inc"]),
            "content": ratio(total["same"], total["paired"]),
            "content_region": ratio(total["same_region"], total["paired_region"]),
            "content_carried": ratio(total["same"] - total["same_region"], total["paired"] - total["paired_region"]),
            "exact": ratio(sum(f["exact"] for f in checked), len(checked))}


def run_sequence(inc, seq_dir: Path, limit: int | None) -> list[dict]:
    """Parse a sequence's frames incrementally (from a fresh start) and with a full parse each."""
    inc.reset()
    rows = []
    for path in sorted((seq_dir / "frames").glob("*.png"))[:limit]:
        image = np.asarray(Image.open(path).convert("RGB"))
        r_inc = inc.parse(image)
        r_full = inc.pipeline.parse(image)
        info = r_inc.meta["incremental"]
        row = {"frame": path.name, **{k: info[k] for k in ("mode", "reparsed_frac", "scroll_dy", "ignored",
                                                             "captions_reused", "regions")},
               "inc_ms": r_inc.timings_ms["total"], "full_ms": r_full.timings_ms["total"],
               "inc_stages_ms": r_inc.timings_ms, **agreement(r_inc, r_full)}
        rows.append(row)
        print(f"  {path.name} {row['mode']:9s} re-parsed {row['reparsed_frac']:6.1%} {row['inc_ms']:8.0f} ms "
              f"(full {row['full_ms']:6.0f} ms)  paired {row['paired']}/{row['n_full']}, same {row['same']}",
              flush=True)
    return rows


def table_row(name: str, kind: str, s: dict) -> list:
    def pct(v):
        return "-" if v is None else f"{v:.1%}"

    return [name, kind, s["frames"], "/".join(str(v) for v in s["modes"].values()), pct(s["reparsed_frac_mean"]),
            f"{s['inc_ms']['median']:.0f}", f"{s['full_ms']['median']:.0f}", f"{s['speedup']:.1f}x",
            pct(s["recall"]), pct(s["precision"]), pct(s["content"]), pct(s["content_region"]),
            pct(s["content_carried"]), pct(s["exact"])]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*", type=Path, help="sequence folders (default: the split's sequences)")
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--device", default="cpu", help="cpu | cuda | mps")
    ap.add_argument("--split", default="test")
    ap.add_argument("--manifest", type=Path, default=paths.DATA / "manifest.json")
    ap.add_argument("--limit-frames", type=int, default=None, help="only the first N frames of each sequence")
    ap.add_argument("--warmup", type=int, default=1, help="untimed full parses of the first frame, before timing")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--out", type=Path, default=paths.RESULTS / "incremental")
    args = ap.parse_args(argv)

    import torch
    from tabulate import tabulate

    from fastparse.eval.run import env_info
    from fastparse.incremental import IncrementalParser
    from fastparse.pipeline import build_pipeline

    if args.threads:
        torch.set_num_threads(args.threads)
    dirs = args.dirs or [args.manifest.parent / s["dir"] for s in load_manifest(args.manifest).get("sequences", [])
                         if s["split"] == args.split]
    if not dirs:
        sys.exit(f"no sequences in split {args.split!r} of {args.manifest}; record some with tools/record_sequence.py")

    pipe = build_pipeline(args.pipeline, device=args.device)
    inc = IncrementalParser(pipe)
    first = np.asarray(Image.open(min((dirs[0] / "frames").glob("*.png"))).convert("RGB"))
    for _ in range(args.warmup):
        pipe.parse(first)

    sequences = []
    for d in dirs:
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        print(f"{d.name} ({meta.get('kind', '?')})")
        frames = run_sequence(inc, d, args.limit_frames)
        sequences.append({"id": d.name, "kind": meta.get("kind"), "summary": summarize(frames), "frames": frames})
    overall = summarize([f for s in sequences for f in s["frames"]])

    print(tabulate([table_row(s["id"], s["kind"] or "", s["summary"]) for s in sequences]
                   + [table_row("all", "", overall)],
                   headers=["sequence", "kind", "frames", "full/partial/same", "re-parsed", "inc ms (med)",
                            "full ms (med)", "speedup", "recall", "precision", "content", "in regions",
                            "carried", "exact"]))
    out = args.out / f"{args.pipeline}_{args.device}_{dt.datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"pipeline": args.pipeline, "env": env_info(args.device),
                               "settings": {k: getattr(inc, k) for k in SETTINGS}, "summary": overall,
                               "sequences": sequences}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
