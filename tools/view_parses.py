"""Build a local HTML page for going through screenshots, organized by pipeline part.

    # parses from a full-pipeline run (each parse records the OCR and detector output before the merge)
    python -m fastparse.eval.run --pipeline omniparser_v2 --split test --tasks ocr --save-parses
    python tools/view_parses.py --parses results/<run>/parses          # -> results/<run>/viewer.html
    python tools/view_parses.py --parses runA/parses --parses runB/parses   # combine runs (later fill gaps)

    python tools/view_parses.py --split test                           # labels only (label review)

Open the HTML file in a browser (no server needed). Each part is judged against the true labels it
should match:

- Detector (YOLO) vs. labeled interactables, IoU >= 0.5 greedy matching (as the eval).
- OCR, before the merge, vs. labeled text, with the eval's center rule applied to OCR's own output.
- Florence-2 captions vs. the labels under each captioned box.
- Merge -> final output: which OCR text stayed text, which moved onto a detector box, which detector
  boxes were dropped and why, and text the eval counts as missed only because the merge moved it.
  The end-to-end numbers here are exactly the eval's CER and text recall.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastparse import paths  # noqa: E402
from fastparse.eval import metrics  # noqa: E402
from fastparse.eval.data import Sample, load_samples  # noqa: E402
from fastparse.schema import Element, ParseResult  # noqa: E402
from tools.draw_labels import COLORS  # noqa: E402

TEMPLATE = Path(__file__).with_name("parse_viewer.html")
SAME_BOX = 1e-4  # stage boxes are stored rounded to 5 decimals


def _r(box) -> list[float]:
    return [round(float(v), 5) for v in box]


def _edits(ref: str, hyp: str) -> int:
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.distance(ref, hyp)


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _inside(a, b) -> float:
    """Share of box a that lies inside box b (remove_overlap_new's is_inside uses > 0.8)."""
    return _inter(a, b) / _area(a) if _area(a) > 0 else 0.0


def _merge_iou(a, b) -> float:
    """remove_overlap_new's IoU: max of IoU and each box's share inside the other."""
    i = _inter(a, b)
    u = _area(a) + _area(b) - i + 1e-6
    if _area(a) <= 0 or _area(b) <= 0:
        return i / u
    return max(i / u, i / _area(a), i / _area(b))


def _same(a, b) -> bool:
    return max(abs(x - y) for x, y in zip(a, b)) <= SAME_BOX


def _merge_iou_of(pipeline: str | None) -> float:
    """Merge IoU for parses saved before Pipeline.parse recorded it: read it off the registered pipeline."""
    import inspect
    import re

    from fastparse.pipeline import PIPELINES

    fn = PIPELINES.get(pipeline or "")
    hit = re.search(r"merge_iou=([0-9.]+)", inspect.getsource(fn)) if fn else None
    return float(hit.group(1)) if hit else 0.1  # Pipeline's default


def _stages(pred: ParseResult) -> tuple[list[dict], dict, float, bool]:
    """OCR items, detector boxes and merge IoU recorded by Pipeline.parse; older parses fall back."""
    st = pred.meta.get("stages")
    if st:
        iou = st.get("merge_iou") or _merge_iou_of(pred.meta.get("pipeline"))
        return st["ocr"], st["detector"], iou, True
    ocr = [{"bbox": e.bbox, "text": e.text, "score": e.score} for e in pred.elements if e.source == "ocr"]
    det = [e for e in pred.elements if e.source and e.source.startswith("detector")]
    return ocr, {"boxes": [e.bbox for e in det], "scores": [1.0] * len(det)}, _merge_iou_of(pred.meta.get("pipeline")), False


def _text_status(label: ParseResult, pred: ParseResult) -> tuple[dict[int, dict], dict]:
    """Per labeled text element: found / misread / missed under the eval's rule, plus totals."""
    out, chars, edits, found = {}, 0, 0, 0
    for g, inside, hyp in metrics.match_text_elements(label, pred):
        ref = metrics._norm(g.text)
        d = _edits(ref, hyp)
        out[g.id] = {"status": "missed" if not inside else ("found" if d == 0 else "misread"),
                     "hyp": hyp, "cer": round(d / max(len(ref), 1), 3)}
        chars += len(ref); edits += d; found += bool(inside)
    n = len(out)
    return out, {"CER": round(edits / max(chars, 1), 4) if n else None,
                 "text_recall": round(found / max(n, 1), 4) if n else None, "text_found": found, "text_labels": n}


def screen_payload(s: Sample, label: ParseResult, pred: ParseResult | None, out_dir: Path) -> dict:
    truth = [{"id": e.id, "type": e.type, "bbox": _r(e.bbox), "inter": e.interactable, "text": e.text,
              "caption": e.caption, "is_text": bool(e.text and metrics._norm(e.text))} for e in label.elements]
    item = {"id": s.id, "app": s.app, "complexity": s.complexity, "source": s.source,
            "img": os.path.relpath(s.image_path, out_dir), "w": label.width, "h": label.height,
            "truth": truth, "has_pred": pred is not None}
    if pred is None:
        item["stats"] = {"labels": len(truth), "text_labels": sum(t["is_text"] for t in truth),
                         "interactables": sum(t["inter"] for t in truth)}
        return item

    ocr_raw, det_raw, merge_iou, recorded = _stages(pred)
    final = [{"id": e.id, "type": e.type, "bbox": _r(e.bbox), "text": e.text, "caption": e.caption,
              "source": e.source, "from_ocr": []} for e in pred.elements]
    t = pred.timings_ms
    ms = lambda *keys: {k: round(t[k]) for k in keys if k in t}  # noqa: E731

    # ---------------------------------------------------------------- OCR, before the merge
    ocr = [{"i": i, "bbox": _r(o["bbox"]), "text": o["text"], "score": o.get("score")} for i, o in enumerate(ocr_raw)]
    ocr_parse = ParseResult(elements=[Element(i, "text", o["bbox"], False, text=o["text"]) for i, o in enumerate(ocr)],
                            width=label.width, height=label.height)
    pre, pre_tot = _text_status(label, ocr_parse)
    text_boxes = np.array([t_["bbox"] for t_ in truth if t_["is_text"]], dtype=np.float64).reshape(-1, 4)
    for o in ocr:
        b = o["bbox"]
        o["on_text"] = bool(metrics._centers_inside(np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]]), text_boxes).any())
    item["ocr"] = {"items": ocr, "labels": pre,
                   "stats": {**pre_tot, "boxes": len(ocr), "on_no_label": sum(not o["on_text"] for o in ocr),
                             "ms": ms("ocr", "ocr.det", "ocr.rec")}}

    # ---------------------------------------------------------------- detector
    inter = [t_ for t_ in truth if t_["inter"]]
    dboxes = np.asarray(det_raw["boxes"], dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(det_raw["scores"], dtype=np.float64)
    m = metrics.greedy_match(np.array([g["bbox"] for g in inter], dtype=np.float64).reshape(-1, 4), dboxes, scores)
    match_of = {int(j): g["id"] for g, j in zip(inter, m) if j >= 0}
    det = [{"i": k, "bbox": _r(b), "score": round(float(sc), 3), "label": match_of.get(k)}
           for k, (b, sc) in enumerate(zip(dboxes, scores))]
    missed = [g["id"] for g, j in zip(inter, m) if j < 0]
    item["detector"] = {"boxes": det, "missed": missed, "stats": {
        "recall": round(len(match_of) / len(inter), 4) if inter else None,
        "precision": round(len(match_of) / len(det), 4) if det else None,
        "interactables": len(inter), "boxes": len(det), "matched": len(match_of), "ms": ms("detector")}}

    # ---------------------------------------------------------------- merge tracing
    final_det = [f for f in final if f["source"] and f["source"].startswith("detector")]
    for o in ocr:
        if any(f["source"] == "ocr" and _same(f["bbox"], o["bbox"]) for f in final):
            o["merge"], o["final"] = "kept", next(f["id"] for f in final if f["source"] == "ocr" and _same(f["bbox"], o["bbox"]))
            continue
        hosts = sorted(((_inside(o["bbox"], f["bbox"]), f) for f in final if f["source"] == "detector+ocr"),
                       key=lambda x: -x[0])
        if hosts and hosts[0][0] > 0.8:
            o["merge"], o["final"] = "moved", hosts[0][1]["id"]
            hosts[0][1]["from_ocr"].append(o["i"])
        else:
            o["merge"], o["final"] = "gone", None  # zero-area box, dropped before the merge
    for d in det:
        f = next((f for f in final_det if _same(f["bbox"], d["bbox"])), None)
        if f is not None:
            d["merge"], d["final"] = "kept", f["id"]
            continue
        d["merge"], d["final"] = "dropped", None
        b = d["bbox"]
        if any(e is not d and _merge_iou(b, e["bbox"]) > merge_iou and _area(b) > _area(e["bbox"]) for e in det):
            d["reason"] = "overlaps a smaller detector box"
        elif any(_inside(b, o["bbox"]) > 0.8 for o in ocr):
            d["reason"] = "inside an OCR text box"
        else:
            d["reason"] = "zero-area box"
    post, post_tot = _text_status(label, pred)
    lost = 0
    for gid, st in post.items():
        if st["status"] == "missed" and pre.get(gid, {}).get("status") in ("found", "misread"):
            st["status"] = "lost_in_merge"; st["pre_hyp"] = pre[gid]["hyp"]; lost += 1
    item["merge"] = {"final": final, "labels": post, "stats": {
        **post_tot, "final_elements": len(final), "text_kept": sum(o["merge"] == "kept" for o in ocr),
        "text_moved": sum(o["merge"] == "moved" for o in ocr), "lost_in_merge": lost,
        "det_dropped": sum(d["merge"] == "dropped" for d in det), "merge_iou": merge_iou,
        "stages_recorded": recorded, "ms": ms("merge", "total")}}

    # ---------------------------------------------------------------- Florence-2 captions
    caps = []
    for f in final:
        if f["source"] != "detector+caption":
            continue
        b = f["bbox"]
        under = []
        for t_ in truth:
            tb = t_["bbox"]
            c_in = b[0] <= (tb[0] + tb[2]) / 2 <= b[2] and b[1] <= (tb[1] + tb[3]) / 2 <= b[3]
            b_in = tb[0] <= (b[0] + b[2]) / 2 <= tb[2] and tb[1] <= (b[1] + b[3]) / 2 <= tb[3]
            if c_in or b_in:
                under.append((_merge_iou(b, tb), t_))
        under.sort(key=lambda x: -x[0])
        caps.append({"final": f["id"], "bbox": b, "caption": f["caption"],
                     "labels": [{"id": t_["id"], "type": t_["type"], "name": t_["text"] or t_["caption"]}
                                for _, t_ in under[:3]]})
    item["caption"] = {"items": caps, "stats": {
        "captioned": len(caps), "on_label": sum(bool(c["labels"]) for c in caps), "ms": ms("caption")}}
    return item


def build(parses: list[Path] | Path | None, split: str, out: Path, manifest: Path = paths.DATA / "manifest.json",
          limit: int | None = None) -> dict:
    dirs = [parses] if isinstance(parses, Path) else list(parses or [])
    found: dict[str, Path] = {}
    for d in dirs:  # later directories fill ids the earlier ones don't have
        for p in sorted(Path(d).glob("*.json")):
            found.setdefault(p.stem, p)
    samples = load_samples(split, manifest, labeled_only=True)
    if dirs:
        samples = [s for s in samples if s.id in found]
    samples = samples[:limit]
    if not samples:
        sys.exit(f"no labeled screenshots in split {split!r}" + (" with a parse" if dirs else ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    screens = [screen_payload(s, s.load_label(), ParseResult.load(found[s.id]) if dirs else None, out.parent.resolve())
               for s in samples]
    title = f"labels · {split}"
    if dirs:
        first = ParseResult.load(found[samples[0].id])
        title = f"{first.meta.get('pipeline', '?')} · " + " + ".join(Path(d).parent.name for d in dirs)
    data = {"title": title, "has_pred": bool(dirs), "screens": screens,
            "colors": {k: "rgb(%d,%d,%d)" % c for k, c in COLORS.items()}}
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(TEMPLATE.read_text().replace("/*__DATA__*/{}", payload))
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parses", type=Path, action="append", default=None,
                    help="results/<run>/parses from fastparse-eval --save-parses (repeat to combine runs)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--manifest", type=Path, default=paths.DATA / "manifest.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None, help="default: next to the first parses dir, or results/label_viewer.html")
    args = ap.parse_args()
    out = args.out or (args.parses[0].parent / "viewer.html" if args.parses else paths.RESULTS / "label_viewer.html")
    data = build(args.parses, args.split, out, args.manifest, args.limit)
    print(f"{len(data['screens'])} screenshots -> {out.resolve()}")


if __name__ == "__main__":
    main()
