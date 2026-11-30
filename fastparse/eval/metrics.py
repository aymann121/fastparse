"""Accuracy metrics shared by the whole team.

Detector: COCO mAP@0.5 and mAP@0.5:0.95 (pycocotools, up to 1000 boxes per
screen), plus recall/precision at IoU 0.5 at the deployed score threshold,
overall and for small elements. "Small" means under 32x32 *logical* pixels
(pixel area / scale^2), so Retina and 1x screenshots are judged alike.

OCR: character error rate (CER) per ground-truth text element. Predicted text
whose box center falls inside the element is joined in reading order; text
that was never found counts as all deletions, so missing text is penalized,
not ignored.

Icons: label accuracy on ground-truth icons that carry a ``caption``, after an
optional caption->label map (Alex's label list).
"""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import numpy as np

from fastparse.components.base import Detections
from fastparse.schema import Element, ParseResult

SMALL_AREA = 32 * 32  # logical px^2, COCO's "small"


# --------------------------------------------------------------------------- geometry

def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def greedy_match(gt: np.ndarray, pred: np.ndarray, scores: np.ndarray | None, thr: float = 0.5) -> np.ndarray:
    """For each GT box, the index of its matched prediction (or -1). Highest-score predictions match first."""
    match = -np.ones(len(gt), dtype=int)
    if len(gt) == 0 or len(pred) == 0:
        return match
    ious = iou_matrix(pred, gt)
    order = np.argsort(-scores) if scores is not None else np.arange(len(pred))
    for p in order:
        cand = np.where((ious[p] >= thr) & (match < 0))[0]
        if len(cand):
            match[cand[np.argmax(ious[p, cand])]] = p
    return match


def _px(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    return boxes * np.array([w, h, w, h], dtype=np.float64)


# --------------------------------------------------------------------------- detector

def detector_targets(label: ParseResult, which: str = "interactable") -> np.ndarray:
    els = [e for e in label.elements if which == "all" or e.interactable]
    return np.array([e.bbox for e in els], dtype=np.float64).reshape(-1, 4)


def detector_metrics(items: list[tuple[ParseResult, Detections, Detections, float]]) -> dict:
    """items: (label, detections at low conf for mAP, detections at deployed conf, scale) per image."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, dets = [], [], []
    tp = n_gt = n_pred = tp_small = n_small = 0
    for img_id, (label, low, deployed, scale) in enumerate(items):
        w, h = label.width, label.height
        images.append({"id": img_id, "width": w, "height": h})
        gt = _px(detector_targets(label), w, h)
        for b in gt:
            bw, bh = b[2] - b[0], b[3] - b[1]
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": 1, "iscrowd": 0,
                         "bbox": [b[0], b[1], bw, bh], "area": bw * bh / scale ** 2})
        for b, s in zip(_px(low.boxes, w, h), low.scores):
            dets.append({"image_id": img_id, "category_id": 1, "score": float(s),
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
        # Recall / precision at the deployed threshold.
        pred = _px(deployed.boxes, w, h)
        m = greedy_match(gt, pred, deployed.scores)
        small = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) / scale ** 2) < SMALL_AREA
        tp += int((m >= 0).sum()); n_gt += len(gt); n_pred += len(pred)
        tp_small += int((m[small] >= 0).sum()); n_small += int(small.sum())

    out = {"images": len(items), "gt_boxes": n_gt, "gt_small": n_small,
           "recall@0.5": tp / max(n_gt, 1), "precision@0.5": tp / max(n_pred, 1),
           "recall_small@0.5": tp_small / max(n_small, 1)}
    if anns and dets:
        coco_gt = COCO()
        coco_gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "element"}]}
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt.createIndex()
            coco_dt = coco_gt.loadRes(dets)
            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.maxDets = [10, 100, 1000]  # busy screens have hundreds of elements
            ev.evaluate(); ev.accumulate(); ev.summarize()
        s = ev.stats
        out.update({"mAP@0.5:0.95": float(s[0]), "mAP@0.5": float(s[1]), "AP_small": float(s[3]),
                    "AR_small@1000": float(s[9])})
    return out


# --------------------------------------------------------------------------- OCR

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _reading_order(els: list[Element]) -> list[Element]:
    return sorted(els, key=lambda e: (round((e.bbox[1] + e.bbox[3]) / 2, 2), e.bbox[0]))


def match_text_elements(label: ParseResult, pred: ParseResult) -> list[tuple[Element, list[Element], str]]:
    """For each GT text element: (element, predicted text elements whose box center lies inside it,
    their text joined in reading order). The rule ocr_metrics scores, shared with tools/view_parses.py."""
    pred_text = [e for e in pred.elements if e.text]
    centers = np.array([[(e.bbox[0] + e.bbox[2]) / 2, (e.bbox[1] + e.bbox[3]) / 2] for e in pred_text]).reshape(-1, 2)
    out = []
    for g in label.elements:
        if not g.text or not _norm(g.text):
            continue
        inside = [pred_text[i] for i in np.where(
            (centers[:, 0] >= g.bbox[0]) & (centers[:, 0] <= g.bbox[2]) &
            (centers[:, 1] >= g.bbox[1]) & (centers[:, 1] <= g.bbox[3]))[0]]
        out.append((g, inside, _norm(" ".join(e.text for e in _reading_order(inside)))))
    return out


def ocr_metrics(pairs: list[tuple[ParseResult, ParseResult]]) -> dict:
    """pairs: (label, prediction). Micro-averaged CER over all GT text characters."""
    from rapidfuzz.distance import Levenshtein

    edits = chars = found = total = 0
    edits_ci = 0
    for label, pred in pairs:
        for g, inside, hyp in match_text_elements(label, pred):
            ref = _norm(g.text)
            edits += Levenshtein.distance(ref, hyp)
            edits_ci += Levenshtein.distance(ref.lower(), hyp.lower())
            chars += len(ref)
            found += bool(inside)
            total += 1
    return {"text_elements": total, "chars": chars, "CER": edits / max(chars, 1),
            "CER_case_insensitive": edits_ci / max(chars, 1), "text_recall": found / max(total, 1)}


def cer_aligned(pairs: list[tuple[str, str | None]]) -> dict:
    """CER over (reference, reading) pairs that are already matched one to one.

    For a reader given the labels' own text boxes: each box is scored only against its own reading.
    ocr_metrics' center rule would merge readings of overlapping or duplicated label boxes.
    A box the reader returned nothing for (None) counts as all deletions.
    """
    from rapidfuzz.distance import Levenshtein

    edits = edits_ci = chars = 0
    for ref, hyp in pairs:
        ref, hyp = _norm(ref), _norm(hyp or "")
        edits += Levenshtein.distance(ref, hyp)
        edits_ci += Levenshtein.distance(ref.lower(), hyp.lower())
        chars += len(ref)
    return {"text_elements": len(pairs), "chars": chars, "CER": edits / max(chars, 1),
            "CER_case_insensitive": edits_ci / max(chars, 1),
            "read_rate": sum(h is not None for _, h in pairs) / max(len(pairs), 1)}


def _centers_inside(centers: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(N, M) bool: center n lies inside box m."""
    if len(centers) == 0 or len(boxes) == 0:
        return np.zeros((len(centers), len(boxes)), dtype=bool)
    c = centers[:, None, :]
    return ((c[..., 0] >= boxes[None, :, 0]) & (c[..., 0] <= boxes[None, :, 2]) &
            (c[..., 1] >= boxes[None, :, 1]) & (c[..., 1] <= boxes[None, :, 3]))


def finder_metrics(items: list[tuple[ParseResult, np.ndarray, np.ndarray | None]]) -> dict:
    """Text finder only, before any reading. items: (label, found boxes, reference boxes or None).

    Boxes are normalized xyxy. Against the labels, a GT text element counts as found when a box center
    lies inside it (the rule ocr_metrics uses), and a found box counts as on-text when its center lies in
    some GT text element. Labels can miss minor text, so on-text precision is a lower bound.
    Against a reference finder (the baseline's CRAFT boxes), recall/precision at IoU 0.5 measure how
    faithfully a compressed finder reproduces the original.
    """
    found = n_gt = on_text = n_pred = 0
    ref_tp = ref_n = ref_pred = 0
    for label, pred, ref in items:
        gt = np.array([e.bbox for e in label.elements if e.text and _norm(e.text)], dtype=np.float64).reshape(-1, 4)
        pred = np.asarray(pred, dtype=np.float64).reshape(-1, 4)
        centers = np.stack([(pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2], 1)
        inside = _centers_inside(centers, gt)
        found += int(inside.any(0).sum()); n_gt += len(gt)
        on_text += int(inside.any(1).sum()); n_pred += len(pred)
        if ref is not None:
            ref = np.asarray(ref, dtype=np.float64).reshape(-1, 4)
            m = greedy_match(ref, pred, None)
            ref_tp += int((m >= 0).sum()); ref_n += len(ref); ref_pred += len(pred)
    out = {"images": len(items), "gt_text_elements": n_gt, "boxes": n_pred,
           "text_recall": found / max(n_gt, 1), "on_text_precision": on_text / max(n_pred, 1)}
    if ref_n or ref_pred:
        out.update({"ref_recall@0.5": ref_tp / max(ref_n, 1), "ref_precision@0.5": ref_tp / max(ref_pred, 1)})
    return out


# --------------------------------------------------------------------------- icons

def _norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()


def icon_metrics(pairs: list[tuple[ParseResult, ParseResult]], label_map: dict[str, str] | None = None) -> dict:
    """pairs: (label, prediction). GT icons need a ``caption``; predictions are matched at IoU 0.5."""
    label_map = {_norm_label(k): _norm_label(v) for k, v in (label_map or {}).items()}
    correct = matched = total = 0
    for label, pred in pairs:
        gt = [e for e in label.elements if e.caption]
        pr = [e for e in pred.elements if e.caption]
        if not gt:
            continue
        m = greedy_match(np.array([e.bbox for e in gt]), np.array([e.bbox for e in pr]).reshape(-1, 4), None)
        for g, j in zip(gt, m):
            total += 1
            if j < 0:
                continue
            matched += 1
            p = _norm_label(pr[j].caption)
            correct += label_map.get(p, p) == _norm_label(g.caption)
    return {"labeled_icons": total, "matched": matched / max(total, 1), "label_accuracy": correct / max(total, 1)}


# --------------------------------------------------------------------------- size

def model_size_mb(files: dict[str, list[Path]]) -> dict[str, float]:
    def size(p: Path) -> int:
        p = Path(p)
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size

    out = {k: round(sum(size(p) for p in v) / 1e6, 1) for k, v in files.items()}
    out["total"] = round(sum(out.values()), 1)
    return out
