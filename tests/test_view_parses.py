"""tools/view_parses.py: each part is judged by the right rule, the merge is traced, the page is written."""
import json
import re

import pytest
from PIL import Image

from fastparse.eval import metrics
from fastparse.schema import Element, ParseResult
from tools import view_parses

SEND = [0.10, 0.10, 0.30, 0.20]
CANCEL = [0.40, 0.10, 0.60, 0.20]
TITLE = [0.10, 0.50, 0.30, 0.60]
ICON = [0.80, 0.80, 0.90, 0.90]
PASTE_TEXT = [0.40, 0.60, 0.50, 0.65]   # the label covers only the word
PASTE_BUTTON = [0.38, 0.30, 0.52, 0.66]  # the detector box covers icon + word; its center is above the word
CAP_BOX = [0.79, 0.79, 0.91, 0.91]
BIG = [0.05, 0.05, 0.35, 0.25]           # contains the Send box -> dropped by the merge
TINY = [0.0, 0.0, 0.05, 0.05]


@pytest.fixture
def split(tmp_path):
    (tmp_path / "screens").mkdir()
    Image.new("RGB", (200, 100), "white").save(tmp_path / "screens" / "s1.png")
    label = ParseResult(width=200, height=100, elements=[
        Element(0, "button", SEND, True, text="Send"),
        Element(1, "button", CANCEL, True, text="Cancel"),
        Element(2, "text", TITLE, False, text="Inbox"),
        Element(3, "icon", ICON, True, caption="settings"),
        Element(4, "button", PASTE_TEXT, True, text="Paste")])
    label.save(tmp_path / "labels" / "s1.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": [{"id": "s1", "image": "screens/s1.png", "label": "labels/s1.json",
                                                "split": "test", "app": "Mail", "source": "web"}]}))
    # OCR: Send right, Cancel misread, Inbox missed, a stray "x", Paste right.
    # Merge: Cancal and x stay text; Send and Paste move onto detector boxes; BIG is dropped.
    pred = ParseResult(width=200, height=100, timings_ms={"total": 900.0, "ocr": 700.0, "detector": 50.0}, elements=[
        Element(0, "text", CANCEL, False, text="Cancal", source="ocr"),
        Element(1, "text", TINY, False, text="x", source="ocr"),
        Element(2, "icon", SEND, True, text="Send", source="detector+ocr"),
        Element(3, "icon", PASTE_BUTTON, True, text="Paste", source="detector+ocr"),
        Element(4, "icon", CAP_BOX, True, caption="a gear icon", source="detector+caption")],
        meta={"pipeline": "fake", "stages": {
            "ocr": [{"bbox": SEND, "text": "Send", "score": 0.99}, {"bbox": CANCEL, "text": "Cancal", "score": 0.8},
                    {"bbox": TINY, "text": "x", "score": 0.5}, {"bbox": PASTE_TEXT, "text": "Paste", "score": 0.9}],
            "detector": {"boxes": [SEND, PASTE_BUTTON, CAP_BOX, BIG], "scores": [0.9, 0.8, 0.4, 0.3]},
            "captioned": [4], "merge_iou": 0.1}})
    pred.save(tmp_path / "run" / "parses" / "s1.json")
    return tmp_path, manifest


def _payload(html: str) -> dict:
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1))


def _screen(split, name="viewer.html"):
    tmp, manifest = split
    out = tmp / "run" / name
    view_parses.build(tmp / "run" / "parses", "test", out, manifest)
    (s,) = _payload(out.read_text())["screens"]
    return s


def test_ocr_judged_before_merge(split):
    s = _screen(split)
    st = {k: v["status"] for k, v in s["ocr"]["labels"].items()}
    assert st == {"0": "found", "1": "misread", "2": "missed", "4": "found"}
    assert [o["on_text"] for o in s["ocr"]["items"]] == [True, True, False, True]
    assert s["ocr"]["stats"]["text_found"] == 3 and s["ocr"]["stats"]["on_no_label"] == 1
    assert s["img"] == "../screens/s1.png"  # relative to the HTML file


def test_detector_vs_interactables(split):
    s = _screen(split)
    d = s["detector"]
    assert [b["label"] for b in d["boxes"]] == [0, None, 3, None]
    assert d["missed"] == [1, 4]
    assert d["stats"]["recall"] == pytest.approx(0.5) and d["stats"]["precision"] == pytest.approx(0.5)
    assert d["stats"]["ms"] == {"detector": 50}


def test_merge_is_traced(split):
    s = _screen(split)
    assert [(o["merge"], o["final"]) for o in s["ocr"]["items"]] == [("moved", 2), ("kept", 0), ("kept", 1), ("moved", 3)]
    final = {f["id"]: f for f in s["merge"]["final"]}
    assert final[2]["from_ocr"] == [0] and final[3]["from_ocr"] == [3]
    boxes = s["detector"]["boxes"]
    assert [b["merge"] for b in boxes] == ["kept", "kept", "kept", "dropped"]
    assert boxes[3]["reason"] == "overlaps a smaller detector box"
    # Paste was read right, but its final box's center is outside the label: lost in merge, not an OCR miss.
    post = s["merge"]["labels"]
    assert post["4"]["status"] == "lost_in_merge" and post["4"]["pre_hyp"] == "Paste"
    assert post["2"]["status"] == "missed"  # OCR never read it: stays a plain miss
    m = s["merge"]["stats"]
    assert (m["text_kept"], m["text_moved"], m["lost_in_merge"], m["det_dropped"]) == (2, 2, 1, 1)


def test_merge_numbers_are_the_evals(split):
    tmp, _ = split
    s = _screen(split)
    label, pred = ParseResult.load(tmp / "labels" / "s1.json"), ParseResult.load(tmp / "run" / "parses" / "s1.json")
    ev = metrics.ocr_metrics([(label, pred)])
    assert s["merge"]["stats"]["CER"] == pytest.approx(ev["CER"], abs=1e-4)
    assert s["merge"]["stats"]["text_recall"] == pytest.approx(ev["text_recall"], abs=1e-4)


def test_captions_paired_with_labels(split):
    (c,) = _screen(split)["caption"]["items"]
    assert c["caption"] == "a gear icon" and c["labels"] == [{"id": 3, "type": "icon", "name": "settings"}]


def test_labels_only_and_escaping(split):
    tmp, manifest = split
    lab = ParseResult.load(tmp / "labels" / "s1.json")
    lab.elements[2].text = "</script><b>x"
    lab.save(tmp / "labels" / "s1.json")
    out = tmp / "labels.html"
    data = view_parses.build(None, "test", out, manifest)
    html = out.read_text()
    assert "</script><b>" not in html  # label text can't close the data block
    (s,) = _payload(html)["screens"]
    assert not data["has_pred"] and s["stats"] == {"labels": 5, "text_labels": 4, "interactables": 4}
    assert s["truth"][2]["text"] == "</script><b>x"


def test_old_parse_without_stages_and_combined_runs(split):
    tmp, manifest = split
    p = tmp / "run" / "parses" / "s1.json"
    pred = ParseResult.load(p)
    pred.meta.pop("stages")
    pred.save(tmp / "old" / "parses" / "s1.json")
    out = tmp / "v.html"
    # The first directory wins for an id both have; the old run here has no stages recorded.
    view_parses.build([tmp / "old" / "parses", tmp / "run" / "parses"], "test", out, manifest)
    (s,) = _payload(out.read_text())["screens"]
    assert not s["merge"]["stats"]["stages_recorded"]
    assert len(s["ocr"]["items"]) == 2 and len(s["detector"]["boxes"]) == 3
