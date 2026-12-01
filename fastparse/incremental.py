"""Incremental parsing: re-parse only the parts of the screen that changed since the previous frame.

    inc = IncrementalParser(build_pipeline("omniparser_v2"))
    for frame in frames:
        result = inc.parse(frame)  # a ParseResult, as Pipeline.parse gives; meta["incremental"] says what ran

Each frame goes through four steps:

1. Change detection. The frame is compared, in ``tile`` px tiles, with the pixels the saved result describes. A tile
   changed if one of its pixels differs by more than ``pixel_tol`` in some channel. A group of changed tiles whose
   changed pixels fit in a strip at most ``thin_px`` wide or tall (a blinking caret, a focus underline) is ignored.
2. Scrolling. When the changed area is tall, its vertical shift is estimated from pixel rows that occur once in both
   frames. If shifting the saved pixels by it explains most of the change, the saved text lines and captions in that
   area move with it, and only what still differs (the newly exposed strip, a scrollbar) counts as changed.
3. Regions. Each group of changed tiles becomes a rectangle, grown until it fully contains every saved text line it
   touches. If the rectangles plus ``pad`` px of context cover more than ``full_parse_frac`` of the screen, the frame
   gets a full parse instead.
4. Partial re-parse. OCR reads each rectangle, and its text lines replace the saved ones there. The detector runs on
   the whole frame: it is the cheapest stage, the team's quantized exports take a fixed 1280 px input (so a crop
   costs as much as the frame), and YOLO would scale a crop up to 1280 px, showing elements larger than it was
   trained on. A detector box clear of changed tiles reuses the caption of the saved box it overlaps
   (IoU >= ``caption_iou``); only new or changed boxes go to the captioner. Merging and numbering are the
   pipeline's own code, so a partial parse can be checked against a full one (fastparse/eval/sequences.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from fastparse.components.base import TextItem
from fastparse.eval.metrics import iou_matrix
from fastparse.pipeline import Pipeline, to_rgb_array
from fastparse.schema import ParseResult
from fastparse.timing import StageTimer

Rect = tuple[int, int, int, int]  # pixels x1, y1, x2, y2, with x2 and y2 exclusive

MIN_SCROLL_VOTES = 8  # rows that must agree on a shift before it is tried
SCROLL_STRIPS = 8  # tile-wide column strips the shift is estimated from


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _contains(outer, inner) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


def _union(a, b) -> Rect:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _intersection(a, b):
    """The overlap of two rectangles, or None if they do not overlap."""
    return (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])) if _overlaps(a, b) else None


@dataclass
class _Plan:
    """What differs between the saved state and a new frame, with the saved state moved by any scroll."""
    diff: np.ndarray  # (H, W) pixels that differ from the saved pixels
    forced: list[Rect]  # areas read again whatever their pixels (a scroll's newly exposed strip)
    regions: list[Rect]  # areas to read again
    texts: list[TextItem]  # saved text lines
    cap_boxes: np.ndarray  # saved captioned boxes, normalized
    captions: list[str]
    pixels: np.ndarray  # saved pixels
    scroll_dy: int
    ignored: int


class IncrementalParser:
    def __init__(self, pipeline: Pipeline, tile: int = 32, pixel_tol: int = 8, thin_px: int = 3, pad: int = 8,
                 full_parse_frac: float = 0.5, caption_iou: float = 0.9):
        self.pipeline = pipeline
        self.tile, self.pixel_tol, self.thin_px, self.pad = tile, pixel_tol, thin_px, pad
        self.full_parse_frac, self.caption_iou = full_parse_frac, caption_iou
        # Integer weights make a row's hash exact: equal rows always get equal hashes.
        self._row_weights = np.random.default_rng(0).integers(1, 2**31, size=tile * 3)
        self.reset()

    def reset(self) -> None:
        """Forget the saved state; the next frame gets a full parse."""
        self.pixels: np.ndarray | None = None  # the pixels the saved result describes
        self.texts: list[TextItem] = []
        self.cap_boxes = np.zeros((0, 4), np.float32)
        self.captions: list[str] = []
        self.result: ParseResult | None = None

    def parse(self, image: Image.Image | np.ndarray) -> ParseResult:
        p = self.pipeline
        timer = StageTimer(sync_cuda=p.device.startswith("cuda"))
        with timer.stage("total"):
            with timer.stage("preprocess"):
                image = to_rgb_array(image)
            h, w = image.shape[:2]
            plan = None
            if self.pixels is not None and self.pixels.shape == image.shape:
                with timer.stage("diff"):
                    plan = self._plan(image)
            crops = [self._padded(r, w, h) for r in plan.regions] if plan else [(0, 0, w, h)]
            frac = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in crops) / (w * h)
            info = {"scroll_dy": plan.scroll_dy if plan else 0, "ignored": plan.ignored if plan else 0,
                    "captions_reused": 0}

            if plan is not None and not plan.regions:
                info.update(mode="unchanged", reparsed_frac=0.0, regions=[])
            elif plan is None or frac > self.full_parse_frac:
                info.update(mode="full", reparsed_frac=1.0, regions=[[0, 0, w, h]])
                texts = p.ocr.read(image, timer)
                dets = p.detector.detect(image, timer)
                elements = p.assemble(image, texts, dets, timer)
                pixels = image.copy()
            else:
                info.update(mode="partial", reparsed_frac=round(frac, 5), regions=[list(c) for c in crops])
                new = [self._read_region(image, core, crop, timer) for core, crop in zip(plan.regions, crops)]
                # Keep the saved order (the OCR's own, which the merge joins text in) and put each region's new
                # lines where its first old line was; regions with no old line go last.
                texts, placed = [], set()
                for t in plan.texts:
                    k = next((k for k, r in enumerate(plan.regions) if _overlaps(self._px(t.bbox, w, h), r)), None)
                    if k is None:
                        texts.append(t)
                    elif k not in placed:
                        texts += new[k]
                        placed.add(k)
                texts += [t for k in range(len(new)) if k not in placed for t in new[k]]
                dets = p.detector.detect(image, timer)
                elements = p.assemble(image, texts, dets, timer, known_caption=self._caption_lookup(plan, info, w, h))
                pixels = plan.pixels
                for x1, y1, x2, y2 in plan.regions:
                    pixels[y1:y2, x1:x2] = image[y1:y2, x1:x2]

        if info["mode"] == "unchanged":
            return ParseResult(elements=self.result.elements, width=w, height=h, timings_ms=timer.as_dict(),
                               meta={"pipeline": p.name, "stages": self.result.meta["stages"], "incremental": info})
        self.pixels, self.texts = pixels, texts
        captioned = [e for e in elements if e.source == "detector+caption"]
        self.cap_boxes = np.array([e.bbox for e in captioned], np.float32).reshape(-1, 4)
        self.captions = [e.caption for e in captioned]
        self.result = ParseResult(elements=elements, width=w, height=h, timings_ms=timer.as_dict(),
                                  meta={"pipeline": p.name, "stages": p.stage_outputs(texts, dets, elements),
                                        "incremental": info})
        return self.result

    # ----------------------------------------------------------------- change detection

    def _plan(self, image: np.ndarray) -> _Plan:
        h, w = image.shape[:2]
        t = self.tile
        diff = self._diff(image, self.pixels)
        plan = _Plan(diff, [], [], self.texts, self.cap_boxes, self.captions, self.pixels, 0, 0)
        if diff.any():
            self._scroll(image, plan)
        tiles = self._tiles(plan.diff)
        forced = np.zeros_like(tiles)
        for x1, y1, x2, y2 in plan.forced:
            forced[y1 // t:-(-y2 // t), x1 // t:-(-x2 // t)] = True
        n, labels, stats, _ = cv2.connectedComponentsWithStats((tiles | forced).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            tx, ty, tw, th = (int(v) for v in stats[k, :4])
            rect = (tx * t, ty * t, min((tx + tw) * t, w), min((ty + th) * t, h))
            if not forced[labels == k].any():
                ys, xs = self._own_pixels(plan.diff, labels, k, rect)
                if min(np.ptp(xs), np.ptp(ys)) < self.thin_px:
                    plan.ignored += 1
                    plan.diff[ys, xs] = False  # so it does not stop a caption from being reused either
                    continue
            plan.regions.append(rect)
        plan.regions = self._grow(plan.regions, plan.texts, w, h)
        return plan

    def _diff(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """(H, W) pixels that differ by more than pixel_tol in some channel."""
        return (cv2.absdiff(a, b) > self.pixel_tol).any(axis=2)

    def _tiles(self, px: np.ndarray) -> np.ndarray:
        t = self.tile
        h, w = px.shape
        padded = np.zeros((-(-h // t) * t, -(-w // t) * t), bool)
        padded[:h, :w] = px
        return padded.reshape(padded.shape[0] // t, t, padded.shape[1] // t, t).any(axis=(1, 3))

    def _own_pixels(self, diff: np.ndarray, labels: np.ndarray, k: int, rect: Rect) -> tuple[np.ndarray, np.ndarray]:
        """Rows and columns of the changed pixels in tile group k (other groups can share its rectangle)."""
        x1, y1, x2, y2 = rect
        ys, xs = np.nonzero(diff[y1:y2, x1:x2])
        ys, xs = ys + y1, xs + x1
        own = labels[ys // self.tile, xs // self.tile] == k
        return ys[own], xs[own]

    # ----------------------------------------------------------------- scrolling

    def _scroll(self, image: np.ndarray, plan: _Plan) -> None:
        """If a vertical shift explains most of the change, move the plan's saved pixels, text lines and captions."""
        h, w = image.shape[:2]
        t = self.tile
        before = self._tiles(plan.diff)
        # Exact rows, since a tile edge can be past the top or bottom of the scrolling pane, where it cuts lines off;
        # whole tiles across, since OCR boxes reach a few px past the text's own changed pixels.
        ys = np.nonzero(plan.diff.any(axis=1))[0]
        tx = np.nonzero(before.any(axis=0))[0]
        x1, y1, x2, y2 = int(tx[0]) * t, int(ys[0]), min(int(tx[-1] + 1) * t, w), int(ys[-1]) + 1
        if y2 - y1 < 4 * t:
            return
        dy = self._estimate_dy(image, (x1, y1, x2, y2))
        if dy == 0:
            return
        moved = plan.pixels.copy()
        if dy > 0:
            moved[y1 + dy:y2, x1:x2] = plan.pixels[y1:y2 - dy, x1:x2]
            exposed = (x1, y1, x2, y1 + dy)
        else:
            moved[y1:y2 + dy, x1:x2] = plan.pixels[y1 - dy:y2, x1:x2]
            exposed = (x1, y2 + dy, x2, y2)
        moved_diff = self._diff(image, moved)
        after = self._tiles(moved_diff)
        after[exposed[1] // t:-(-exposed[3] // t), x1 // t:-(-x2 // t)] = True
        if after.sum() > 0.5 * before.sum():
            return
        area = (x1, y1, x2, y2)

        def inside(top: float, bottom: float) -> bool:  # touching the area's edge counts as crossing it: the
            return y1 < top and bottom < y2                # pane may cut the line off there

        def move(box):
            """A saved box after the scroll, or None if it crosses the top or bottom of the scrolled area."""
            px = self._px(box, w, h)
            if not _overlaps(px, area):
                return box
            if x1 <= px[0] and px[2] <= x2 and inside(px[1], px[3]) and inside(px[1] + dy, px[3] + dy):
                return [box[0], box[1] + dy / h, box[2], box[3] + dy / h]
            return None

        forced = [exposed]
        texts, plan.texts = plan.texts, []
        for item in texts:
            box = move(item.bbox)
            if box is not None:
                plan.texts.append(TextItem(box, item.text, item.score))
                continue
            # Read it again where part of it may still show, and where it was if part of it did not scroll.
            px = self._px(item.bbox, w, h)
            shown = _intersection((px[0], px[1] + dy, px[2], px[3] + dy), area)
            forced += [self._clip(r, w, h) for r in (shown, None if _contains(area, px) else px) if r]
        kept = [(move(b.tolist()), c) for b, c in zip(plan.cap_boxes, plan.captions)]
        kept = [(b, c) for b, c in kept if b is not None]
        plan.cap_boxes = np.array([b for b, _ in kept], np.float32).reshape(-1, 4)
        plan.captions = [c for _, c in kept]
        plan.pixels, plan.diff, plan.forced, plan.scroll_dy = moved, moved_diff, forced, dy

    def _estimate_dy(self, image: np.ndarray, area: Rect) -> int:
        """The vertical shift most rows agree on, from rows whose hash occurs once in a strip of each frame."""
        x1, y1, x2, y2 = area
        n = y2 - y1
        votes = np.zeros(2 * n + 1, np.int64)
        for cx in np.unique(np.linspace(x1, max(x1, x2 - self.tile), SCROLL_STRIPS).astype(int)):
            a = self._row_hashes(self.pixels[y1:y2, cx:cx + self.tile])  # the saved pixels, before any move
            b = self._row_hashes(image[y1:y2, cx:cx + self.tile])
            ua, ia, ca = np.unique(a, return_index=True, return_counts=True)
            ub, ib, cb = np.unique(b, return_index=True, return_counts=True)
            _, i, j = np.intersect1d(ua[ca == 1], ub[cb == 1], assume_unique=True, return_indices=True)
            np.add.at(votes, ib[cb == 1][j] - ia[ca == 1][i] + n, 1)
        votes[n] = 0  # rows that did not move say nothing about a scroll
        return int(votes.argmax()) - n if votes.max() >= MIN_SCROLL_VOTES else 0

    def _row_hashes(self, strip: np.ndarray) -> np.ndarray:
        rows = strip.reshape(len(strip), -1).astype(np.int64)
        return rows @ self._row_weights[:rows.shape[1]]

    # ----------------------------------------------------------------- partial re-parse

    def _grow(self, regions: list[Rect], texts: list[TextItem], w: int, h: int) -> list[Rect]:
        """Grow each region over the saved text lines it touches and merge regions that overlap, until stable.

        A line reaches half its height past each end: EasyOCR joins words closer than that into one line
        (width_ths=0.5), so text typed that close to a line must be read together with it.
        """
        lines = [self._clip(self._px(t.bbox, w, h), w, h) for t in texts]
        reach = [(x1 - (y2 - y1) / 2, y1, x2 + (y2 - y1) / 2, y2) for x1, y1, x2, y2 in lines]
        while True:
            grown: list[Rect] = []
            for r in regions:
                for b, near in zip(lines, reach):
                    if _overlaps(r, near):
                        r = _union(r, b)
                for i, g in enumerate(grown):
                    if _overlaps(r, g):
                        grown[i], r = _union(r, g), None
                        break
                if r is not None:
                    grown.append(r)
            if grown == regions:
                return regions
            regions = grown

    def _read_region(self, image: np.ndarray, core: Rect, crop: Rect, timer: StageTimer) -> list[TextItem]:
        """OCR on the crop; the text lines centered in the region, in frame coordinates."""
        h, w = image.shape[:2]
        x1, y1, x2, y2 = crop
        cw, ch = x2 - x1, y2 - y1
        out = []
        for t in self.pipeline.ocr.read(np.ascontiguousarray(image[y1:y2, x1:x2]), timer):
            bx1, by1, bx2, by2 = x1 + t.bbox[0] * cw, y1 + t.bbox[1] * ch, x1 + t.bbox[2] * cw, y1 + t.bbox[3] * ch
            if core[0] <= (bx1 + bx2) / 2 < core[2] and core[1] <= (by1 + by2) / 2 < core[3]:
                out.append(TextItem([bx1 / w, by1 / h, bx2 / w, by2 / h], t.text, t.score))
        return out

    def _caption_lookup(self, plan: _Plan, info: dict, w: int, h: int):
        def known_caption(box: list[float]) -> str | None:
            px = self._clip(self._px(box, w, h), w, h)
            x1, y1, x2, y2 = px
            if not len(plan.cap_boxes) or plan.diff[y1:y2, x1:x2].any() or any(_overlaps(px, f) for f in plan.forced):
                return None
            ious = iou_matrix(np.array([box], np.float32), plan.cap_boxes)[0]
            best = int(ious.argmax())
            if ious[best] < self.caption_iou:
                return None
            info["captions_reused"] += 1
            return plan.captions[best]

        return known_caption

    # ----------------------------------------------------------------- geometry

    @staticmethod
    def _px(box, w: int, h: int) -> tuple[float, float, float, float]:
        return box[0] * w, box[1] * h, box[2] * w, box[3] * h

    @staticmethod
    def _clip(r, w: int, h: int) -> Rect:
        return max(0, math.floor(r[0])), max(0, math.floor(r[1])), min(w, math.ceil(r[2])), min(h, math.ceil(r[3]))

    def _padded(self, r: Rect, w: int, h: int) -> Rect:
        return self._clip((r[0] - self.pad, r[1] - self.pad, r[2] + self.pad, r[3] + self.pad), w, h)
