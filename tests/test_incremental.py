"""Incremental parsing against a fresh full parse, with fake models that read synthetic screens (no weights needed).

Synthetic screen: white background; gray rectangles (R == G == B < 128) are text, read as "t<gray value of the
top-left pixel>", with words less than GAP px apart on a row joined into one line, as EasyOCR does; pure-blue squares
are icons, captioned "icon<blue value>". Text is shaded row by row, like glyphs, so rows are not all alike. Each test checks that the incremental result equals a full parse of the same frame, and
that the models only saw what changed.
"""
import json

import cv2
import numpy as np
import pytest

from fastparse.components.base import Detections, TextItem
from fastparse.incremental import IncrementalParser
from fastparse.pipeline import Pipeline

H, W = 640, 960
GAP = 6


def _blobs(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return [(x, y, x + w, y + h) for x, y, w, h, _ in stats[1:]]


class FakeOCR:
    name = "fake_ocr"

    def __init__(self):
        self.calls: list[tuple[int, int]] = []  # (h, w) of every image read

    def read(self, image, timer, boxes=None):
        self.calls.append(image.shape[:2])
        h, w = image.shape[:2]
        r, g, b = (image[..., i].astype(int) for i in range(3))
        gray = (r == g) & (g == b) & (r < 128)
        _, labels = cv2.connectedComponents(cv2.dilate(gray.astype(np.uint8), np.ones((1, GAP))), connectivity=4)
        items = []
        for k in range(1, labels.max() + 1):
            ys, xs = np.nonzero(gray & (labels == k))
            x1, y1 = xs.min(), ys.min()
            x1 = xs[ys == y1].min()  # the top-left pixel names the line
            items.append(TextItem([xs.min() / w, y1 / h, (xs.max() + 1) / w, (ys.max() + 1) / h],
                                  f"t{image[y1, x1, 0]}", 1.0))
        return items

    def model_files(self):
        return []


class FakeDetector:
    name = "fake_det"

    def __init__(self):
        self.calls = 0

    def detect(self, image, timer, conf=None):
        self.calls += 1
        h, w = image.shape[:2]
        blue = (image[..., 0] == 0) & (image[..., 1] == 0) & (image[..., 2] >= 128)
        boxes = [[x1 / w, y1 / h, x2 / w, y2 / h] for x1, y1, x2, y2 in _blobs(blue)]
        return Detections(np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), 0.9), ["icon"] * len(boxes))

    def model_files(self):
        return []


class FakeCaptioner:
    name = "fake_cap"

    def __init__(self):
        self.captioned = 0

    def caption(self, image, boxes, timer):
        self.captioned += len(boxes)
        h, w = image.shape[:2]
        return [f"icon{image[int((y1 + y2) / 2 * h), int((x1 + x2) / 2 * w), 2]}" for x1, y1, x2, y2 in boxes]

    def model_files(self):
        return []


def text(img, x, y, w, value, h=14):
    img[y:y + h, x:x + w] = (value + np.arange(h))[:, None, None]


def icon(img, x, y, value, size=24):
    img[y:y + size, x:x + size] = (0, 0, value)


def content(img: np.ndarray, offset: int) -> None:
    """The scrollable pane (x 200..940, y 40..600): rows of text and icons, scrolled down by ``offset`` px."""
    img[40:600, 200:940] = 255
    for i in range(40):
        y = 48 + 32 * i - offset
        if 40 <= y and y + 24 <= 600:
            text(img, 240 + (i * 37) % 200, y + 5, 120 + (i * 53) % 300, 20 + i)
            if i % 3 == 0:
                icon(img, 210, y, 140 + i)


def screen() -> np.ndarray:
    """A sidebar of icons with labels on the left, the scrollable pane on the right."""
    img = np.full((H, W, 3), 255, np.uint8)
    for i in range(8):
        icon(img, 16, 40 + 60 * i, 128 + 10 * i)
        text(img, 52, 45 + 60 * i, 60 + 7 * i, 10 + i)
    content(img, 0)
    return img


def make():
    ocr, det, cap = FakeOCR(), FakeDetector(), FakeCaptioner()
    pipe = Pipeline("fake", det, ocr, cap, merge_iou=0.7)
    return pipe, IncrementalParser(pipe), ocr, det, cap


def summary(result):
    """Elements with whole-pixel boxes, in a fixed order."""
    return sorted((e.type, tuple(round(v * s) for v, s in zip(e.bbox, (W, H, W, H))), e.text, e.caption, e.source)
                  for e in result.elements)


def full_parse(img):
    return make()[0].parse(img)


def reset_counts(ocr, det, cap):
    ocr.calls.clear()
    det.calls = cap.captioned = 0


def test_first_frame_is_a_full_parse():
    pipe, inc, *_ = make()
    img = screen()
    r = inc.parse(img)
    assert r.meta["incremental"]["mode"] == "full"
    assert summary(r) == summary(pipe.parse(img))


def test_unchanged_frame_runs_no_model():
    _, inc, ocr, det, cap = make()
    img = screen()
    first = inc.parse(img)
    reset_counts(ocr, det, cap)
    r = inc.parse(img.copy())
    assert r.meta["incremental"]["mode"] == "unchanged"
    assert (ocr.calls, det.calls, cap.captioned) == ([], 0, 0)
    assert summary(r) == summary(first)


def test_typing_rereads_only_the_changed_line():
    _, inc, ocr, det, cap = make()
    img = screen()
    inc.parse(img)
    reset_counts(ocr, det, cap)
    text(img, 52, 45, 60 + 90, 10)  # the first sidebar label grows to the right, past its old tiles
    img[45:59, 52:60] = 99  # and its first characters change
    r = inc.parse(img)
    info = r.meta["incremental"]
    assert info["mode"] == "partial"
    assert info["reparsed_frac"] < 0.05
    assert len(ocr.calls) == 1 and ocr.calls[0][0] * ocr.calls[0][1] < 0.05 * H * W
    assert cap.captioned == 0  # no icon changed, so every caption is reused
    assert summary(r) == summary(full_parse(img))


def test_only_the_changed_icon_is_recaptioned():
    _, inc, ocr, det, cap = make()
    img = screen()
    inc.parse(img)
    reset_counts(ocr, det, cap)
    icon(img, 16, 100, 250)
    r = inc.parse(img)
    assert r.meta["incremental"]["mode"] == "partial"
    assert cap.captioned == 1
    assert summary(r) == summary(full_parse(img))


@pytest.mark.parametrize("box", [(300, 200, 302, 220), (300, 200, 330, 201)])
def test_blinking_cursor_is_ignored(box):
    _, inc, ocr, det, cap = make()
    img = screen()
    first = inc.parse(img)
    reset_counts(ocr, det, cap)
    x1, y1, x2, y2 = box
    img[y1:y2, x1:x2] = 0  # a 2 px wide caret, or a 1 px underline
    r = inc.parse(img)
    assert r.meta["incremental"]["mode"] == "unchanged"
    assert r.meta["incremental"]["ignored"] == 1
    assert (ocr.calls, det.calls, cap.captioned) == ([], 0, 0)
    assert summary(r) == summary(first)


def test_change_next_to_a_cursor_is_not_ignored():
    _, inc, *_ = make()
    img = screen()
    inc.parse(img)
    img[200:220, 300:302] = 0
    text(img, 304, 200, 8, 50)  # a character typed right after the caret
    r = inc.parse(img)
    assert r.meta["incremental"]["mode"] == "partial"
    assert summary(r) == summary(full_parse(img))


@pytest.mark.parametrize("start, end", [(0, 64), (0, 100), (200, 160)])
def test_scroll_moves_saved_results_and_parses_only_the_exposed_strip(start, end):
    _, inc, ocr, det, cap = make()
    img = screen()
    content(img, start)
    inc.parse(img)
    reset_counts(ocr, det, cap)
    content(img, end)
    r = inc.parse(img)
    info = r.meta["incremental"]
    assert info["mode"] == "partial"
    assert info["scroll_dy"] == start - end
    assert info["reparsed_frac"] < 0.2
    assert cap.captioned <= 2  # only icons in the newly exposed strip
    assert summary(r) == summary(full_parse(img))


def test_most_of_the_screen_changing_falls_back_to_a_full_parse():
    _, inc, *_ = make()
    inc.parse(screen())
    img = np.ascontiguousarray(screen()[::-1])
    r = inc.parse(img)
    assert r.meta["incremental"]["mode"] == "full"
    assert summary(r) == summary(full_parse(img))


def test_new_screen_size_starts_over():
    _, inc, *_ = make()
    inc.parse(screen())
    img = np.ascontiguousarray(screen()[:, : W // 2])
    r = inc.parse(img)
    assert r.meta["incremental"]["mode"] == "full"
    assert summary(r) == summary(full_parse(img))


def test_a_run_of_frames_stays_equal_to_full_parses():
    """Typing, a new icon, a scroll, a caret blinking on, then typing: the saved state never drifts."""
    _, inc, *_ = make()
    img = screen()
    modes = []
    for step in range(6):
        if step == 1:
            text(img, 52, 165, 200, 12)
        elif step == 2:
            icon(img, 900, 8, 200)
        elif step == 3:
            content(img, 96)
        elif step == 4:
            img[300:320, 600:602] = 0
        elif step == 5:
            img[300:320, 600:602] = 255
            text(img, 52, 285, 90, 77)
        r = inc.parse(img)
        modes.append(r.meta["incremental"]["mode"])
        if modes[-1] != "unchanged":
            assert summary(r) == summary(full_parse(img)), f"step {step}"
    assert modes == ["full", "partial", "partial", "partial", "unchanged", "partial"]


def test_typing_right_after_a_line_joins_it():
    """A word typed a few px after a saved line belongs to that line, as in a full parse (not a second line)."""
    _, inc, *_ = make()
    img = screen()
    text(img, 52, 400, 44, 90)  # a saved line ending at x 96, on a tile edge
    inc.parse(img)
    text(img, 96 + GAP - 2, 400, 30, 100)
    r = inc.parse(img)
    assert r.meta["incremental"]["mode"] == "partial"
    assert summary(r) == summary(full_parse(img))
    assert [e.text for e in r.elements if e.text in ("t90", "t100")] == ["t90"]


def test_text_in_an_icon_box_keeps_the_full_parse_order():
    """The merge joins the text inside a detector box in OCR order, so the saved lines must keep that order."""
    _, inc, *_ = make()
    img = screen()
    img[296:346, 560:760] = (0, 0, 200)  # a button
    text(img, 570, 300, 60, 70, h=40)  # a tall line on the left: starts higher, so read first, but centered lower
    text(img, 650, 305, 60, 60, h=10)
    first = inc.parse(img)
    text(img, 52, 165, 200, 12)  # an unrelated change
    r = inc.parse(img)
    assert r.meta["incremental"]["mode"] == "partial"
    button = [e.text for e in r.elements if e.source == "detector+ocr"]
    assert button == [e.text for e in first.elements if e.source == "detector+ocr"] == ["t70 t60"]
    assert [e.text for e in r.elements] == [e.text for e in full_parse(img).elements]


def test_caption_seen_with_a_caret_is_not_kept_after_it_goes():
    """A caret over an icon is ignored, so the icon's caption must describe the icon without it."""
    _, inc, *_ = make()
    img = screen()
    inc.parse(img)
    img[100:120, 27:29] = (0, 0, 200)  # a caret through the middle of the second sidebar icon
    text(img, 52, 165, 200, 12)  # and a change elsewhere
    inc.parse(img)
    img[100:120, 27:29] = (0, 0, 138)  # the caret blinks off
    inc.parse(img)
    text(img, 52, 225, 200, 13)
    r = inc.parse(img)
    assert summary(r) == summary(full_parse(img))


def scroll_frame(offset: int) -> np.ndarray:
    """screen() with the pane showing a long page from ``offset`` px down, rows cut off at the pane's edges."""
    page = np.full((3000, 740, 3), 255, np.uint8)
    for i in range(90):
        y = 8 + 32 * i
        text(page, 40 + (i * 37) % 200, y + 5, 120 + (i * 53) % 300, 20 + i % 90)
        if i % 3 == 0:
            icon(page, 10, y, 140 + i % 100)
    img = screen()
    img[40:600, 200:940] = page[offset:offset + 560]
    return img


@pytest.mark.parametrize("steps", [[90, -40, 60, -75, 33, 81, -20], [3] * 12, [17] * 10, [-23] * 10])
def test_scrolling_with_lines_cut_at_the_pane_edge_stays_equal_to_full_parses(steps):
    _, inc, *_ = make()
    offset = 600
    inc.parse(scroll_frame(offset))
    for dy in steps:
        offset += dy
        img = scroll_frame(offset)
        r = inc.parse(img)
        assert summary(r) == summary(full_parse(img)), f"offset {offset}"
        assert r.meta["incremental"]["mode"] == "partial"


def test_a_frame_with_icons_and_no_text():
    pipe, inc, *_ = make()
    img = np.full((H, W, 3), 255, np.uint8)
    icon(img, 100, 100, 200)
    assert summary(pipe.parse(img)) == [("icon", (100, 100, 124, 124), None, "icon200", "detector+caption")]
    assert summary(inc.parse(img)) == summary(pipe.parse(img))


def test_sequence_eval_cli(tmp_path, monkeypatch):
    """fastparse-seq-eval on a recorded-sequence folder: per-frame modes, timings and full agreement."""
    from PIL import Image

    from fastparse import pipeline
    from fastparse.eval import sequences

    monkeypatch.setitem(pipeline.PIPELINES, "fake", lambda device="cpu": make()[0])
    seq = tmp_path / "seq"
    (seq / "frames").mkdir(parents=True)
    img = screen()
    for i, change in enumerate([None, lambda: text(img, 52, 165, 200, 12), None, lambda: content(img, 64)]):
        if change:
            change()
        Image.fromarray(img).save(seq / "frames" / f"{i:06d}.png")
    (seq / "meta.json").write_text('{"kind": "mixed"}')

    sequences.main([str(seq), "--pipeline", "fake", "--out", str(tmp_path / "out")])
    out = json.loads(next((tmp_path / "out").glob("fake_cpu_*.json")).read_text())
    assert [f["mode"] for f in out["sequences"][0]["frames"]] == ["full", "partial", "unchanged", "partial"]
    s = out["summary"]
    assert s["modes"] == {"full": 1, "partial": 2, "unchanged": 1}
    assert (s["recall"], s["precision"], s["content"], s["exact"]) == (1.0, 1.0, 1.0, 1.0)
    assert out["settings"]["tile"] == 32
