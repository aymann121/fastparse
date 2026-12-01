"""A screen parser = Detector + OCR + Captioner + OmniParser's merge step.

Register new configurations at the bottom with ``@register("name")`` so the
eval script can run them by name, e.g. ``--pipeline omniparser_v2``.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from fastparse.components.base import OCR, Captioner, Detections, Detector, TextItem
from fastparse.schema import Element, ParseResult
from fastparse.timing import StageTimer


def to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    return np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else image


def _int_box_area(box, w: int, h: int) -> int:
    x1, y1, x2, y2 = box
    return (int(x2 * w) - int(x1 * w)) * (int(y2 * h) - int(y1 * h))


class Pipeline:
    def __init__(self, name: str, detector: Detector, ocr: OCR, captioner: Captioner | None,
                 device: str = "cpu", merge_iou: float = 0.1, annotate: bool = False):
        self.name, self.detector, self.ocr, self.captioner = name, detector, ocr, captioner
        self.device, self.merge_iou, self.annotate = device, merge_iou, annotate

    def components(self) -> dict[str, object]:
        return {"detector": self.detector, "ocr": self.ocr, "captioner": self.captioner}

    def parse(self, image: Image.Image | np.ndarray) -> ParseResult:
        from fastparse.components.omniparser_v2 import annotate_som

        timer = StageTimer(sync_cuda=self.device.startswith("cuda"))
        with timer.stage("total"):
            with timer.stage("preprocess"):
                image = to_rgb_array(image)
            texts = self.ocr.read(image, timer)
            dets = self.detector.detect(image, timer)
            elements = self.assemble(image, texts, dets, timer)

        if self.annotate:  # set-of-marks overlay for an LLM agent; timed outside "total"
            with timer.stage("annotate"):
                annotate_som(image, np.array([e.bbox for e in elements], dtype=np.float32).reshape(-1, 4))

        h, w = image.shape[:2]
        return ParseResult(elements=elements, width=w, height=h, timings_ms=timer.as_dict(),
                           meta={"pipeline": self.name, "stages": self.stage_outputs(texts, dets, elements)})

    def assemble(self, image: np.ndarray, texts: list[TextItem], dets: Detections, timer: StageTimer,
                 known_caption: Callable[[list[float]], str | None] | None = None) -> list[Element]:
        """OmniParser's merge of OCR text and detector boxes, captions for the boxes left without text, numbering.

        ``known_caption(box)`` returns a caption already known for a detector box, or None; only boxes it returns
        None for go to the captioner. fastparse/incremental.py uses it to skip boxes whose pixels did not change.
        """
        from fastparse.components.omniparser_v2 import remove_overlap_new

        h, w = image.shape[:2]
        with timer.stage("merge"):
            ocr_elems = [{"type": "text", "bbox": t.bbox, "interactivity": False, "content": t.text,
                          "source": "box_ocr_content_ocr"} for t in texts if _int_box_area(t.bbox, w, h) > 0]
            det_elems = [{"type": "icon", "bbox": b, "interactivity": True, "content": None}
                         for b in dets.boxes.tolist() if _int_box_area(b, w, h) > 0]
            merged = remove_overlap_new(boxes=det_elems, iou_threshold=self.merge_iou, ocr_bbox=ocr_elems)
            # With no OCR text, upstream returns the kept detector boxes as bare [x1, y1, x2, y2] lists (and then
            # crashes); they are boxes that still need a caption, as they would be with text elsewhere on screen.
            merged = [e if isinstance(e, dict) else {"type": "icon", "bbox": e, "interactivity": True,
                                                     "content": None, "source": "box_yolo_content_yolo"}
                      for e in merged]
            merged = sorted(merged, key=lambda e: e["content"] is None)  # boxes needing a caption go last
            start = next((i for i, e in enumerate(merged) if e["content"] is None), -1)

        if self.captioner is not None and known_caption is not None:
            todo = []
            for e in merged:
                if e["content"] is None:
                    e["content"] = known_caption(e["bbox"])
                    if e["content"] is None:
                        todo.append(e)
            if todo:
                captions = self.captioner.caption(image, np.array([e["bbox"] for e in todo], np.float32), timer)
                for e, c in zip(todo, captions):
                    e["content"] = c
        elif self.captioner is not None and merged:
            all_boxes = np.array([e["bbox"] for e in merged], dtype=np.float32)
            # Upstream quirk kept for a faithful baseline: when no box needs a caption,
            # start == -1 is truthy and the last box is captioned anyway (result unused).
            to_caption = all_boxes[start:] if start else all_boxes
            captions = self.captioner.caption(image, to_caption, timer)
            for e in merged:
                if e["content"] is None:
                    e["content"] = captions.pop(0)

        with timer.stage("postprocess"):
            elements = []
            for i, e in enumerate(merged):
                if e["type"] == "text":
                    el = Element(i, "text", e["bbox"], False, text=e["content"], source="ocr")
                elif e.get("source") == "box_yolo_content_ocr":
                    el = Element(i, "icon", e["bbox"], True, text=e["content"].strip(), source="detector+ocr")
                else:
                    el = Element(i, "icon", e["bbox"], True, caption=e["content"], source="detector+caption")
                elements.append(el)
        return elements

    def stage_outputs(self, texts: list[TextItem], dets: Detections, elements: list[Element]) -> dict:
        """Every stage's raw output, for tools/view_parses.py. Built after timing, so it costs no measured time."""
        return {"ocr": [{"bbox": [round(float(v), 5) for v in t.bbox], "text": t.text,
                         "score": round(float(t.score), 4)} for t in texts],
                "detector": {"boxes": np.round(dets.boxes.astype(float), 5).tolist(),
                             "scores": np.round(dets.scores.astype(float), 4).tolist()},
                "captioned": [e.id for e in elements if e.source == "detector+caption"],
                "merge_iou": self.merge_iou}

    def model_files(self) -> dict[str, list[Path]]:
        return {k: c.model_files() for k, c in self.components().items() if c is not None}


# --------------------------------------------------------------------------- registry

PIPELINES: dict[str, Callable[..., Pipeline]] = {}


def register(name: str):
    def deco(fn: Callable[..., Pipeline]):
        PIPELINES[name] = fn
        return fn

    return deco


def build_pipeline(name: str, device: str = "cpu", **kwargs) -> Pipeline:
    if name not in PIPELINES:
        raise KeyError(f"unknown pipeline {name!r}; registered: {sorted(PIPELINES)}")
    return PIPELINES[name](device=device, **kwargs)


@register("omniparser_v2")
def _omniparser_v2(device: str = "cpu", **kw) -> Pipeline:
    """Official baseline: upstream's agent server config (util/omniparser.py, used by OmniTool).

    EasyOCR (CRAFT threshold 0.8), YOLO11-m at 1280 px with box threshold 0.05,
    merge IoU 0.7, Florence-2 captions on 64x64 crops on every device.

    Upstream feeds Florence-2 64x64 crops on GPU but upsamples them to 768x768 on
    CPU. The 768 path is ~7x slower per icon and its captions are worse (generic
    descriptions instead of the fine-tuned functional labels; 15% agreement), so
    we treat it as an upstream bug and use the GPU behavior everywhere. See
    experiments/phase1/compare_caption_resize.py and docs/phase1_report.md.
    """
    from fastparse.components.omniparser_v2 import EasyOCRFullScreen, Florence2Captioner, YoloDetector

    return Pipeline("omniparser_v2", YoloDetector(device=device), EasyOCRFullScreen(device=device),
                    Florence2Captioner(device=device, resize_crops=False), device=device, merge_iou=0.7, **kw)


@register("omniparser_v2_gradio")
def _omniparser_v2_gradio(device: str = "cpu", **kw) -> Pipeline:
    """Upstream gradio-demo config: PaddleOCR (rec batch 1024, threshold 0.9, always on CPU), merge IoU 0.1.

    Reference only. On Apple Silicon, Paddle's text reader runs ~105 ms per line,
    and the 1024 batch takes 5-132 s per screen and ~11 GB; see docs/phase1_report.md.
    """
    from fastparse.components.omniparser_v2 import Florence2Captioner, PaddleFullScreenOCR, YoloDetector

    return Pipeline("omniparser_v2_gradio", YoloDetector(device=device), PaddleFullScreenOCR(),
                    Florence2Captioner(device=device, resize_crops=False), device=device, merge_iou=0.1, **kw)


@register("omniparser_v2_upstream_cpu")
def _omniparser_v2_upstream_cpu(device: str = "cpu", **kw) -> Pipeline:
    """Agent server config exactly as shipped, including CPU-only 768x768 crop upsampling. Reference only."""
    from fastparse.components.omniparser_v2 import EasyOCRFullScreen, Florence2Captioner, YoloDetector

    return Pipeline("omniparser_v2_upstream_cpu", YoloDetector(device=device), EasyOCRFullScreen(device=device),
                    Florence2Captioner(device=device), device=device, merge_iou=0.7, **kw)


@register("distilled_yolo")
def _distilled_yolo(device: str = "cpu", **kw) -> Pipeline:
    """Distilled small YOLO detector (training notebook: experiments/distill/) with the baseline OCR and captioner.

    Fetch the weights first: ``python scripts/fetch_weights.py distill``. To evaluate a newer run, change
    DISTILL_WEIGHTS below. An INT8 OpenVINO export folder also works here (it runs on CPU).
    """
    from fastparse import paths
    from fastparse.components.omniparser_v2 import EasyOCRFullScreen, Florence2Captioner, YoloDetector

    # Point to the OpenVINO INT8 folder (not a single file inside it)
    DISTILL_WEIGHTS = paths.WEIGHTS / "distill" / "yolo11s_1280_kd_v1" / "best_int8_openvino_model"
    det = YoloDetector(DISTILL_WEIGHTS, device=device, imgsz=1280, name="distilled_yolo11s_1280_int8")
    return Pipeline("distilled_yolo", det, EasyOCRFullScreen(device=device),
                    Florence2Captioner(device=device, resize_crops=False), device=device, merge_iou=0.7, **kw)


@register("yolo_prune")
def _yolo_prune(device: str = "cpu", **kw) -> Pipeline:
    """YOLO-prune finalist: OmniParser V2's YOLO11-m with 50% of its FLOPs removed by Wanda-sp structured channel
    pruning, recovered by distilling the unpruned model's outputs, then INT8 (ONNX Runtime static PTQ), at 1280 px.
    OCR and captioner exactly as ``omniparser_v2``. Code and results: experiments/YOLO-prune/ (PLAN.md §13).

    Fetch the weights first: ``python scripts/fetch_weights.py yolo_prune``. The detector always runs on CPU
    (ONNX Runtime CPU kernels), whatever ``device`` the rest of the pipeline uses.
    """
    from fastparse import paths
    from fastparse.components.omniparser_v2 import EasyOCRFullScreen, Florence2Captioner, YoloDetector

    w = paths.WEIGHTS / "yolo_prune" / "final" / "wanda_sp_50_ft_int8.onnx"
    det = YoloDetector(w, device="cpu", imgsz=1280, name="yolo11m_wanda50_int8")
    return Pipeline("yolo_prune", det, EasyOCRFullScreen(device=device),
                    Florence2Captioner(device=device, resize_crops=False), device=device, merge_iou=0.7, **kw)


@register("omniparser_v2_onnx")
def _omniparser_v2_onnx(device: str = "cpu", **kw) -> Pipeline:
    """Reference for ``yolo_prune``: the unpruned YOLO11-m exported to ONNX FP32 and run by ONNX Runtime on CPU.
    Separates the speed-up from the runtime switch (PyTorch -> ONNX Runtime) from pruning + INT8.

    Fetch the weights first: ``python scripts/fetch_weights.py yolo_prune``.
    """
    from fastparse import paths
    from fastparse.components.omniparser_v2 import EasyOCRFullScreen, Florence2Captioner, YoloDetector

    w = paths.WEIGHTS / "yolo_prune" / "final" / "baseline_fp32.onnx"
    det = YoloDetector(w, device="cpu", imgsz=1280, name="yolo11m_onnx_fp32")
    return Pipeline("omniparser_v2_onnx", det, EasyOCRFullScreen(device=device),
                    Florence2Captioner(device=device, resize_crops=False), device=device, merge_iou=0.7, **kw)


# --------------------------------------------------------------------------- icon captioners
# Same detector, OCR and merge as omniparser_v2; only the captioner differs. The weights are in the team
# weights repo under icon_captioner/ (see the "Fetch the weights first" line in each docstring below).

def _baseline_parts(device: str):
    from fastparse.components.omniparser_v2 import EasyOCRFullScreen, YoloDetector

    return YoloDetector(device=device), EasyOCRFullScreen(device=device)


def _florence2_variant(level: str, int8: bool):
    # Levels are defined in fastparse/components/florence2_compressed.py (LEVELS); "none" is
    # unpruned, with the vision path still run through ONNX Runtime.
    name = f"florence2_{level}" + ("_int8" if int8 else "")

    @register(name)
    def build(device: str = "cpu", **kw) -> Pipeline:
        """Pruned Florence-2 captioner (level and FP32 or INT8 as in the pipeline name), with the baseline detector,
        OCR and merge. Code and results: experiments/icon_captioner/, docs/icon_captioner_report.md.

        Fetch the weights first: ``python scripts/fetch_weights.py icon_captioner``.
        """
        from fastparse import paths
        from fastparse.components.florence2_compressed import CompressedFlorence2Captioner

        cap = CompressedFlorence2Captioner(paths.WEIGHTS / "icon_captioner" / "florence2" / level,
                                           device=device, int8=int8)
        return Pipeline(name, *_baseline_parts(device), cap, device=device, merge_iou=0.7, **kw)


for _level in ("none", "light", "medium", "heavy"):
    for _int8 in (False, True):
        _florence2_variant(_level, _int8)


def _icon_classifier(name: str, fp32_on_cpu: bool):
    @register(name)
    def build(device: str = "cpu", **kw) -> Pipeline:
        """Icon classifier captioner (INT8 on CPU and MPS, FP32 on CUDA or for ``icon_classifier_fp32``): one label from
        a fixed list plus ``other`` per icon, all icons of a screenshot in one batch, with the baseline detector, OCR
        and merge. Code and results: experiments/icon_captioner/, docs/icon_captioner_report.md.

        Fetch the weights first: ``python scripts/fetch_weights.py icon_captioner/classifier``.
        """
        from fastparse import paths
        from fastparse.components.icon_classifier import IconClassifierCaptioner

        fp32 = fp32_on_cpu or device.startswith("cuda")
        cap = IconClassifierCaptioner(paths.WEIGHTS / "icon_captioner" / "classifier", device=device,
                                      precision="fp32" if fp32 else "int8")
        return Pipeline(name, *_baseline_parts(device), cap, device=device, merge_iou=0.7, **kw)


_icon_classifier("icon_classifier", fp32_on_cpu=False)
_icon_classifier("icon_classifier_fp32", fp32_on_cpu=True)
