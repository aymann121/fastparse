"""Where the shared eval's icon task loses label accuracy: one row per labeled element of the test split.

Parses each test screenshot once with the first variant's pipeline (all share the baseline detector, OCR and
merge), captions the same icon boxes with every other variant, matches predictions to labeled elements as
fastparse.eval.metrics.icon_metrics does, and writes one JSONL row per labeled element (default under data/icons/,
git-ignored) and a summary JSON. icon_metrics itself is run on every variant's parses as a check.

    HF_HUB_OFFLINE=1 .venv/bin/python -I experiments/icon_captioner/diagnose_icon_task.py --variants icon_classifier omniparser_v2
    HF_HUB_OFFLINE=1 .venv/bin/python -I experiments/icon_captioner/diagnose_icon_task.py --summary-only

Both-sides mapping uses fastparse.icon_labels.to_label (a label_map lookup; unknown names become `other`).
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fastparse import paths
from fastparse.eval.metrics import _norm_label as norm
from fastparse.eval.metrics import greedy_match, icon_metrics, iou_matrix
from fastparse.icon_labels import OTHER, to_label
from fastparse.schema import Element, ParseResult

NAMED_BY_TEXT = ("link", "input", "menu")
KINDS = ("same_label_both_mapped", "word_overlap", "true_name_is_visible_text", "true_name_unmappable",
         "predicted_other", "both_other", "wrong_label")


def screen_rows(sid: str, label: ParseResult, pred: ParseResult, captions: dict[str, list[str]],
                label_map: dict[str, str]) -> list[dict]:
    """Rows for one screenshot. captions[variant] holds one caption per `detector+caption` element of pred, in order."""
    lm = {norm(k): norm(v) for k, v in label_map.items()}
    gt = [e for e in label.elements if e.caption]
    icons = [e for e in pred.elements if e.source == "detector+caption"]
    pr = [k for k, e in enumerate(icons) if e.caption]  # icon_metrics: predictions that have a caption
    un = [e for e in pred.elements if not e.caption]
    gb = np.array([e.bbox for e in gt]).reshape(-1, 4)
    pb = np.array([icons[k].bbox for k in pr]).reshape(-1, 4)
    ub = np.array([e.bbox for e in un]).reshape(-1, 4)
    m = greedy_match(gb, pb, None)
    iou_p, iou_u = iou_matrix(gb, pb), iou_matrix(gb, ub)
    centers = np.stack([(ub[:, 0] + ub[:, 2]) / 2, (ub[:, 1] + ub[:, 3]) / 2], 1)
    rows = []
    for i, (g, j) in enumerate(zip(gt, m)):
        x1, y1, x2, y2 = g.bbox
        inside = [k for k in np.flatnonzero((centers[:, 0] >= x1) & (centers[:, 0] <= x2) &
                                            (centers[:, 1] >= y1) & (centers[:, 1] <= y2))]
        inside.sort(key=lambda k: (un[k].bbox[1], un[k].bbox[0]))
        name = norm(g.caption)
        row = {"screenshot": sid, "source": sid.split("_")[0], "type": g.type, "name": name, "matched": bool(j >= 0),
               "iou": round(float(iou_p[i, j]), 3) if j >= 0 else None,
               "inside_texts": [un[k].text for k in inside if un[k].text]}
        b = int(iou_u[i].argmax()) if len(un) else -1
        if b >= 0 and iou_u[i, b] >= 0.5:
            row |= {"text_iou": round(float(iou_u[i, b]), 3), "text": un[b].text, "text_source": un[b].source}
        if j >= 0:
            row["variants"] = {}
            for v, caps in captions.items():
                c = norm(caps[pr[j]])
                row["variants"][v] = {"caption": caps[pr[j]], "label": lm.get(c, c), "correct": lm.get(c, c) == name}
        rows.append(row)
    return rows


def has_words(outer: str, inner: str) -> bool:
    """inner is a whole word, or a run of whole words, of outer."""
    o, i = outer.split(), inner.split()
    return bool(i) and any(o[k:k + len(i)] == i for k in range(len(o) - len(i) + 1))


def visible_text(row: dict) -> bool:
    texts = [norm(t) for t in row["inside_texts"]] + [norm(" ".join(row["inside_texts"]))]
    return row["name"] in texts + [norm(row.get("text") or "")]


def error_kind(row: dict, v: str, label_map: dict[str, str]) -> str:
    """Kind of a matched row that variant v gets wrong under the shared rule (first that applies, in KINDS order)."""
    name, r = row["name"], row["variants"][v]
    t, p = to_label(name, label_map), to_label(r["caption"], label_map)
    if t == p != OTHER:
        return "same_label_both_mapped"
    if (r["label"] != OTHER and (has_words(name, r["label"]) or has_words(r["label"], name))) \
            or has_words(norm(r["caption"]), name):
        return "word_overlap"
    if visible_text(row) or (row["type"] in NAMED_BY_TEXT and len(name.split()) >= 3):
        return "true_name_is_visible_text"
    if t == OTHER:
        return "both_other" if p == OTHER else "true_name_unmappable"
    return "predicted_other" if p == OTHER else "wrong_label"


def by(rows: list[dict], fn) -> dict:
    """Counts of fn(row) overall, by element type and by source; rows where fn returns None are skipped."""
    out = {"all": Counter(), "type": defaultdict(Counter), "source": defaultdict(Counter)}
    for r in rows:
        k = fn(r)
        if k is not None:
            for c in (out["all"], out["type"][r["type"]], out["source"][r["source"]]):
                c[k] += 1
    return {"all": dict(out["all"]), "type": {t: dict(c) for t, c in sorted(out["type"].items())},
            "source": {s: dict(c) for s, c in sorted(out["source"].items())}}


def summarize(rows: list[dict], labels: set[str], label_map: dict[str, str]) -> dict:
    lm = {norm(k) for k in label_map}
    tl = lambda s: to_label(s, label_map)  # noqa: E731
    matched = [r for r in rows if r["matched"]]
    variants = list(matched[0]["variants"]) if matched else []
    out = {
        "labeled": len(rows), "matched": len(matched),
        "a_boxes": by(rows, lambda r: "captioned" if r["matched"] else "text_only" if "text" in r else "none"),
        "b_names": by(matched, lambda r: "in_list" if r["name"] in labels else "via_label_map" if tl(r["name"]) != OTHER
                      else "key_to_other" if r["name"] in lm else "not_a_key"),
        "e_ceiling": {
            "matched": len(matched),
            "shared_label_list_only": sum(r["name"] in labels for r in matched),
            "shared_free_text": sum(r["name"] in labels or r["name"] not in lm for r in matched),
            "both_sides": sum(tl(r["name"]) != OTHER for r in matched),
            "any_variant_correct": sum(any(x["correct"] for x in r["variants"].values()) for r in matched)},
        "f_text": {
            "text_only": by([r for r in rows if not r["matched"] and "text" in r],
                            lambda r: "text_equals_name" if norm(r["text"]) == r["name"] else "text_differs"),
            "all_labeled": by(rows, lambda r: "name_is_visible_text" if visible_text(r) else "not")},
        "variants": {},
    }

    def both(r, v):
        t, p = tl(r["name"]), tl(r["variants"][v]["caption"])
        return ("other_other" if t == OTHER else "same_label") if t == p else \
            "pred_other" if p == OTHER else "true_other" if t == OTHER else "wrong_label"

    for v in variants:
        wrong = [r for r in matched if not r["variants"][v]["correct"]]
        kinds = {k: Counter() for k in KINDS}
        for r in wrong:
            x = r["variants"][v]
            kinds[error_kind(r, v, label_map)][(r["name"], x["caption"], x["label"], r["type"], r["source"])] += 1
        out["variants"][v] = {
            "c_shared": by(matched, lambda r: "correct" if r["variants"][v]["correct"] else "wrong"),
            "c_both_sides": by(matched, lambda r: both(r, v)),
            "d_confusions": Counter((tl(r["name"]), tl(r["variants"][v]["caption"])) for r in matched
                                    if tl(r["name"]) != tl(r["variants"][v]["caption"])).most_common(30),
            "d_wrong_names": Counter(r["name"] for r in wrong).most_common(30),
            "error_kinds": by(wrong, lambda r: error_kind(r, v, label_map)),
            "error_examples": {k: [list(e) + [n] for e, n in c.most_common(8)] for k, c in kinds.items()},
            "wrong_label_pairs": Counter((tl(r["name"]), tl(r["variants"][v]["caption"])) for r in wrong
                                         if error_kind(r, v, label_map) == "wrong_label").most_common(40),
        }
    return out


def collect(variants: list[str], label_map: dict[str, str], threads: int) -> tuple[list[dict], dict]:
    """Parse the test split once with the first variant's pipeline and caption its icon boxes with the others."""
    import torch

    from fastparse.eval.data import load_samples
    from fastparse.pipeline import build_pipeline
    from fastparse.timing import StageTimer

    torch.set_num_threads(threads)
    first = build_pipeline(variants[0], device="cpu")
    captioners = {v: build_pipeline(v, device="cpu").captioner for v in variants[1:]}
    rows, pairs = [], defaultdict(list)
    samples = [s for s in load_samples("test") if s.label_path]
    for n, s in enumerate(samples, 1):
        image = np.asarray(s.load_image())
        parse, label = first.parse(image), s.load_label()
        icons = [e for e in parse.elements if e.source == "detector+caption"]
        boxes = np.array([e.bbox for e in icons], np.float32).reshape(-1, 4)
        captions = {v: [e.caption for e in icons] if v == variants[0] else captioners[v].caption(image, boxes, StageTimer())
                    for v in variants}
        for v, caps in captions.items():
            it = iter(caps)
            els = [Element(e.id, e.type, e.bbox, e.interactable, text=e.text, caption=next(it), source=e.source)
                   if e.source == "detector+caption" else e for e in parse.elements]
            pairs[v].append((label, ParseResult(els, parse.width, parse.height)))
        rows += screen_rows(s.id, label, parse, captions, label_map)
        print(f"[{n}/{len(samples)}] {s.id} icons={len(icons)}", flush=True)
    check = {}
    for v in variants:
        r = icon_metrics(pairs[v], label_map)
        check[v] = {"labeled": r["labeled_icons"], "matched": round(r["matched"] * r["labeled_icons"]),
                    "correct": round(r["label_accuracy"] * r["labeled_icons"])}
    return rows, check


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["icon_classifier", "omniparser_v2"], help="registered pipeline names")
    ap.add_argument("--rows", type=Path, default=paths.DATA / "icons" / "icon_task_rows.jsonl")
    ap.add_argument("--summary", type=Path, default=paths.RESULTS / "icon_captioner" / "icon_task_diagnosis.json")
    ap.add_argument("--summary-only", action="store_true", help="summarize existing --rows without parsing")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    label_dir = paths.DATA / "icon_labels"
    label_map = json.loads((label_dir / "label_map.json").read_text())
    labels = set(json.loads((label_dir / "labels.json").read_text()))
    check_path = args.rows.with_suffix(".check.json")
    if not args.summary_only:
        rows, check = collect(args.variants, label_map, args.threads)
        args.rows.write_text("".join(json.dumps(r) + "\n" for r in rows))
        check_path.write_text(json.dumps(check, indent=1))
    rows = [json.loads(line) for line in args.rows.read_text().splitlines()]
    out = {"icon_metrics_check": json.loads(check_path.read_text())} | summarize(rows, labels, label_map)
    for v, x in out["variants"].items():
        print(f"{v}: rows correct={x['c_shared']['all'].get('correct', 0)} icon_metrics={out['icon_metrics_check'][v]}")
    print(f"labeled={out['labeled']} matched={out['matched']}")
    args.summary.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
