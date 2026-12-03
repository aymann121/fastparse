# Icon captioner: notes for each teammate, and disclaimers

Owner: Alex. Status as of 2026-12-01. Branch `alex/icon-captioner`.

This file says what the icon captioner work needs from each of you, what it changes for your
part, and how far its numbers can be trusted. Results and tables are in
[`icon_captioner_report.md`](icon_captioner_report.md); how to run everything is in
[`experiments/icon_captioner/README.md`](../experiments/icon_captioner/README.md).

What changed since the first version of these notes (2026-11-29): the icon models were retrained
without the OS-Atlas Linux screenshots and with 11,431 web screenshots added, and everything was
re-measured. The team's `main` was merged into the branch twice. The first merge (1dea105, `main` as of
2026-11-29 21:14) brought the labeled test split, the icon task in the shared eval and the OCR split.
The second (ee2a020, `main` at a8cffd3, 2026-12-01) brought Hunter's pruned detector (`yolo_prune`, with
the reference `omniparser_v2_onnx`), Landon's distilled detector (`distilled_yolo`, new weights), the parse
viewer, label reviews 8 to 11 and new detector recall metrics. The reviews changed the test labels, so the
icon task was re-run on them (2026-12-01). All other numbers are from the rerun.

Words I use (same as in the report):

- **Baseline** is `omniparser_v2`: Phase 1's configuration with 64 px icon crops (`resize_crops=False`;
  Phase 1 report, section 5).
- **The original captioner** is the baseline's fine-tuned Florence-2. It is the teacher of my models
  (their training captions come from it); everywhere else I write "the original captioner".
- **Label agreement** (my script `experiments/icon_captioner/eval_agreement.py`): a model gives the same
  label as the original captioner. **Label accuracy** (the shared eval's `label_accuracy`): the predicted
  label equals the name in the test labels, which are the true labels. Agreement is the same kind of measure
  as Hunter's detector "fidelity" and the OCR bench's "agreement with the baseline": a comparison with the
  baseline's output, not with true labels. The agreement numbers do not come from `fastparse-eval`, which
  has no agreement task (request in Ayman item 4).

## What exists

Eleven pipelines can be compared with `fastparse-eval`. Only the captioner differs between them;
detector, OCR and merge are the baseline's.

| Pipeline | Captioner |
|-|-|
| `omniparser_v2` | unchanged baseline |
| `florence2_none`, `florence2_none_int8` | original weights, image path in ONNX Runtime (FP32 captions identical to the baseline) |
| `florence2_light`, `_medium`, `_heavy`, each also with `_int8` | pruned and fine-tuned Florence-2 |
| `icon_classifier` (INT8), `icon_classifier_fp32` | image classifier over 389 labels plus `other` |

## Ayman (OCR, evaluation, official runs)

1. **Official numbers.** Everything in the report was measured on my laptop (Apple M5 Pro), not on
   the reference machines, so none of it is official (SPEC, section 5), and five of the eight retrained
   pipelines were timed while the laptop was busy (report, section 5b). All my timings use the 11 dev
   screenshots. Please run the ten new pipelines with the usual command on the M2 Pro and on the GPU
   node, for example `fastparse-eval --pipeline icon_classifier --device cpu --split dev --tasks speed`.
   For the paper table, which takes one split, the command that fills my rows on the reference machine is
   `fastparse-eval --pipeline <p> --device cpu --split test --tasks speed,icons --label-map data/icon_labels/label_map.json`.
   I did not run the speed task on the test split on my laptop; it would not be official.
   The weights are described under "Weights" below.
2. **The overlap with the test set is resolved. No action needed from you.** 26 of the 150 test
   screenshots (every `osatlas_*` file) were pixel-identical to OS-Atlas Linux screenshots in my
   first training data. All OS-Atlas Linux screenshots are now held out (split `held_out`, used for
   nothing) and every model was retrained. A rerun of the pixel check finds the same 26 copies, all
   `held_out`; the list is still in `results/icon_captioner/team_test_overlap.json`. The test
   sources Aria-UI and GUI-360 were never in my data. I checked the other two detector parts: Hunter's
   `PLAN.md` (section 4.2) excludes OS-Atlas Linux, and Landon's notebook uses ScreenParse only, so
   neither needs an OS-Atlas check.
3. **Icon labels exist (reviewed drafts, in SPEC's words), and they do not match my label list.**
   The 150 test screenshots are labeled on `main`; label reviews 8 to 11 changed them. The icon task runs
   for all my pipelines:
   `fastparse-eval --pipeline <p> --device cpu --split test --tasks icons --label-map data/icon_labels/label_map.json`.
   In this task "labeled icons" means any labeled element that carries a caption (`icon_metrics`), not only
   type `icon`: after the reviews 6,631 elements (3,508 `icon`, 1,361 `link`, 930 `button`, 374 `menu`, 209
   `input`, and 249 `image`, `checkbox`, `other` or `text`) with about 2,480 distinct normalized names;
   before the reviews 3,888 (the first version scored 7.3% for the baseline, 5.8% for the classifier, 52.1% matched; the percentages fell because the denominator grew by 71% while the correct counts changed little). Only the prediction side goes through the map, and the labeled names are
   accessible names from the applications ("close window" where my list has `close`, "thunderbird mail"),
   so every pipeline scores low. Matching is IoU 0.5 only. `fastparse/eval/metrics.py` says IoU
   undercounts whole-control boxes and `main` added contained and click-center recall for the detector, but
   the icon task has no such variant, so the share of unmatched labeled icons bounds the accuracy of every
   pipeline: the low values have two causes, unmatched boxes and names that do not map. **Re-run on the revised labels
   (2026-12-01, my laptop, not an official run; `results/icon_captioner/official_icons/`, one repeat each):
   `label_accuracy` is 0.047 (4.7%, 311 of 6,631 icons) for the baseline, 0.047 (4.7%, 311) for `florence2_light`,
   0.045 (4.5%, 300) for `florence2_medium`, 0.048 (4.8%, 317) for `florence2_heavy` and 0.035 (3.5%, 230) for
   `icon_classifier`.** The pruned levels are within 0.2 points of the baseline and the classifier is 1.2 points
   lower; with one run each I do not call differences of 6 or 11 icons significant. `matched` is 0.3663 (2,429 of
   6,631) in every file, so 36.6% is the ceiling for every pipeline and the task measures the detector as much
   as the captioner. Request to you and Regan: map the
   labeled names onto the label list too (a second map applied to the label side, or labels written with
   names from `data/icon_labels/labels.json`); otherwise near-synonyms count as errors for every pipeline.
   `python scripts/make_tables.py compare --split test results/**/*.json` picks the runs up, with two
   limits: it takes one split, and my speed runs are on dev while my icon runs are on test, so my rows show
   `--` in its CPU ms column; and its stage table knows only `caption.generate`, so my `caption.vision` and
   `caption.inference` sub-stages are dropped. It printed, in the `Icon acc.` column (a fraction with
   three decimals) and the `Size MB` column (total over the three stages), 0.047 and 1,223 for the baseline,
   0.048 and 679 for `florence2_heavy`, 0.047 and 1,096 for `florence2_light`, 0.045 and 796 for
   `florence2_medium`, and 0.035 and 143 for `icon_classifier`; the other columns are `--` for these rows.
4. **A request for the shared eval.** An "agreement with a reference pipeline" task would let the
   comparison with the original captioner run on the reference machines. Today it lives in
   `experiments/icon_captioner/eval_agreement.py`, and the top-level `README.md` asks for `fastparse-eval`
   numbers only. I did not touch `fastparse/eval/`.
5. **Phase 1 expected the decoder to dominate; the profile shows the vision tower.** Phase 1
   (`docs/phase1_report.md`, section 4) expected the token-by-token decoding loop to be the likely cost
   and asked me to time the encoder separately; the proposal planned to prune the decoder. Measured: the
   vision tower is 80.9% of the time and the decoder layers 9.6%
   (`results/icon_captioner/florence_profile_cpu.json`).
6. **OCR is now the limit.** With `icon_classifier` the caption stage is 10.4 ms per screen (11 dev screenshots) and OCR
   is about 93% of the total on my laptop (a noisy run; OCR is the noisiest stage). That 189x speedup is
   the caption stage only; the whole parse median is 4,821 ms against 5,648 ms for the baseline. Any further
   CPU speedup has to come from OCR.
7. **If OCR changes, my inputs change.** Icon boxes reach the captioner after the OCR merge. A
   different text finder changes which boxes are treated as icons, so agreement should be
   rechecked on the final OCR. I have not combined my work with the new OCR split.
8. **Shared files I edited:** `requirements.txt` (adds `onnx`, `onnxruntime`,
   `sentence-transformers`, `scikit-learn` and `pyarrow<20`), the bottom of `fastparse/pipeline.py` (ten
   registrations, now with docstrings that say how to fetch the weights; no code change), `fastparse/paths.py`
   (I had pinned `TEAM_WEIGHTS_REV` to my weights upload; after the second merge it is `30f1694`, see
   "Weights"), `.gitignore`, and the repo map in the top-level `README.md`. The baseline component and
   `fastparse/eval/` are unchanged. The branch contains two merges of `main`: the first (1dea105, `main` as
   of 2026-11-29 21:14) left `fastparse/pipeline.py` and the baseline component as they were; the second
   (ee2a020, `main` at a8cffd3) added Hunter's and Landon's registrations above mine in `fastparse/pipeline.py`.
9. **The baseline crashes on a screenshot that has icon boxes but no OCR text.**
   `remove_overlap_new` in `fastparse/components/omniparser_v2.py` (a verbatim upstream copy)
   appends a bare box list instead of a dict when `ocr_bbox` is empty, and `Pipeline.parse`
   (`fastparse/pipeline.py`, the sort on `e["content"]`) then raises `TypeError`. Every pipeline is
   affected, since they share the baseline merge step. It hit 7 of the 11,431 web screenshots I
   added; none of the 150 test screenshots triggers it. I did not change the baseline file; it
   needs your decision.

## Hunter and Landon (detector: pruning and distillation)

1. **The detectors are on `main`; I did not run a combined pipeline.** My classifier and my pruned
   Florence-2 models were trained and measured on boxes from the baseline YOLO11-m. I ran no combined
   pipeline (my captioners with `yolo_prune` or `distilled_yolo`). Hunter's README
   (`experiments/YOLO-prune/README.md`) reports the finalist's fidelity to the baseline detector as 0.878
   (mAP@0.5 against the unpruned model's deployed boxes on 555 held-out screenshots), so its boxes differ
   somewhat from the ones my models saw. What is still open: rerun agreement on the final detector's
   boxes. That needs their weights fetched (`python scripts/fetch_weights.py yolo_prune` or `distill`) and a
   detector option in `eval_agreement.py`, which parses with the baseline detector today. If agreement
   drops, retraining the classifier takes about 12 minutes of training (129,419 train icons, 15 epochs,
   2,640 icons per second in `results/icon_captioner/training/classifier_efficientnet_lite0_metrics.json`),
   plus the INT8 export.
2. **Nothing in my code depends on the detector class.** I only use the boxes the pipeline passes to
   `Captioner.caption`. Landon's 55-class student is used as a drop-in detector (`experiments/distill/README.md`),
   so the captioner receives whatever boxes the merge step leaves for it.
3. **Crop size is fixed at 64x64**, the same crop the baseline captioner uses. Very small elements
   are upscaled to 64x64 before captioning, as in the baseline.
4. **Landon, a check to run: could any training page of your detector come from a test site?**
   Your notebook (`experiments/distill/distillation_training.ipynb`) streams the first 11,000 rows of
   `docling-project/screenparse` (`N_TRAIN` 10,000 and `N_VAL` 1,000) with no test-site filter. The parquet
   files are sorted by host, so those rows are sites whose names start with digits or early letters (I took
   twelve files spread over the alphabet instead; `experiments/icon_captioner/README.md` lists them), and
   the test set has 59 sites. My list, `experiments/icon_captioner/team_test_sites.txt` (words matched against
   the dot-separated labels of each page's URL host, as in `fetch_screens.py`), can check your rows: ScreenParse
   rows have a `url` field. I did not run this on your rows. In my own pages none of the test sites occurred.

## Regan (integration)

1. **Pipeline names** to compose with other parts: `icon_classifier` is the fast path. The
   captioner classes are `IconClassifierCaptioner` (`fastparse/components/icon_classifier.py`) and
   `CompressedFlorence2Captioner` (`fastparse/components/florence2_compressed.py`); both implement
   `Captioner` and `model_files()`. Composition is one line: any registered detector plus
   `IconClassifierCaptioner`, as in the registrations at the bottom of `fastparse/pipeline.py`
   (`Pipeline(name, det, EasyOCRFullScreen(device=device), IconClassifierCaptioner(paths.WEIGHTS / "icon_captioner" / "classifier", device=device, precision="int8"), device=device, merge_iou=0.7)`).
2. **The `caption` field changes meaning with the classifier.** It is one of 389 short label
   strings or the literal string `other` (31.2% of icons on my own test split and 45.1% on the
   150 team test screenshots, `agreement_icon_classifier.json` and
   `agreement_team_test_icon_classifier.json`), not a free sentence. Anything downstream that
   shows or matches captions should expect that. The Florence-2 variants still return sentences.
   The labeled names in your test labels are accessible names, not my labels; see Ayman item 3.
3. **Device behavior.** `icon_classifier` uses the INT8 model on CPU and MPS and the FP32 model on
   CUDA. On CUDA it needs `onnxruntime-gpu`; without it the pipeline raises an error and does not
   fall back to the CPU silently. The compressed Florence-2 runs its image path in ONNX Runtime
   on the CPU and runs everything in FP16 PyTorch on CUDA.
4. **Threads.** ONNX Runtime sessions follow `torch.get_num_threads()`, so `--threads` in
   `fastparse-eval` controls my stage too.

## Weights

Weights are not in git. They are in the team Hugging Face repo (`TEAM_WEIGHTS_REPO` in
`fastparse/paths.py`) under the folder `icon_captioner/`, 50 files, 7.7 GB. `TEAM_WEIGHTS_REV` in this
branch is `30f1694` (full: `30f1694777289e2e74f80a9c01361f59d7bfd8e0`), the team repo's head on
2026-12-01; it also holds `distill/` and `yolo_prune/`. The `icon_captioner/` folder at that revision is
identical to my upload `de93e1e8`: 50 files, 7.7 GB, verified file by file.

```bash
python scripts/fetch_weights.py icon_captioner              # everything, 7.7 GB
python scripts/fetch_weights.py icon_captioner/classifier   # only the classifier, 19.8 MB
```

- `icon_captioner/classifier/`: the installed classifier (`model_int8.onnx`, `model_fp32.onnx`, `labels.json`).
- `icon_captioner/florence2/<level>/`: `none`, `light`, `medium`, `heavy`, each with the FP32 and
  INT8 runtime files and the PyTorch weights used on CUDA.
- `icon_captioner/classifier_runs/`: the three training runs behind the classifier comparison
  (`efficientnet_lite0`, `mobilenetv2_100`, `resnet50`).

The repo also holds the 150 test screenshots. Whoever uploads next should move the pin forward to the
new head, not back.

## Disclaimers about this research

Please read these before quoting any number from my part. The same list, in the same order, is in the
report (section 9).

1. **Label agreement is not accuracy.** "Label agreement" means the model gave the same label as
   the original captioner (the baseline's output). If the original is wrong, a model that copies the mistake
   scores as correct. No human checked the captions. The one number scored against true labels is label
   accuracy in the icon task (Ayman item 3), which is low for every
   pipeline, the baseline included (3.5% to 4.8%). The test labels are "reviewed drafts" in SPEC's words.
2. **The label list is partly hand-edited.** Clusters come from an embedding model plus an
   overrides file I reviewed by hand (114 cluster edits, 45 of them drops to `other`, and 29
   caption pins; reviewed again after the web data arrived). Another person would draw some
   boundaries differently, and several labels are near-synonyms (`next` and `forward`, `rectangle`
   and `square`). One label is named after a degenerate caption of the original captioner
   (`add new project project project`).
3. **About a quarter of icons are `other`.** Part of that is deliberate (junk captions are dropped),
   part is rare captions. The original captioner's `other` rate is 27.3% on my test split and 30.4% on the
   team test; the classifier says `other` 31.2% and 45.1% of the time. An agent gets no information from
   `other`.
4. **The models are 9 to 14 points worse on screenshots unlike their training data.** On the 124
   clean team test screenshots (never in my data), label agreement is 73.8% for `florence2_light`, 64.4%
   for `florence2_heavy` and 65.2% for `icon_classifier`, against 77.7 to 83.0% on my own held-out split;
   on all 150 screenshots it is 70.5%, 59.3% and 58.9% (`results/icon_captioner/agreement_team_test_*.json`).
   On the 11 dev screenshots (521 icons) the trained models lose 8 to 13 points against my split. Heavier
   pruning generalizes worse. Adding 11,431 web screenshots to the training data did not measurably raise
   these numbers (first models against retrained models on the same 124 screenshots: -1.1 to +1.9 points;
   on web no consistent sign), so more web data is not the fix I expected. The retrained numbers for the
   124 are derived from the all-150 and OS-Atlas files (report, section 7b). The headline numbers on my
   own split are an upper bound.
5. **The test set is not blind with respect to one design decision.** I added web data because
   the test set is 63 percent web and because the first models did 11 to 19 points worse on it
   than on my own split. No test image or test caption was trained on, and ScreenParse pages of the
   59 test sites were filtered out by host name (none occurred). But the decision about what to add
   was informed by the test set. The numbers did not rise after the change, so I see no sign it
   inflated them, but treat the team-test numbers as not fully blind.
6. **The label list and the data changed between the two versions of the results.** The retrained
   models use 389 labels plus `other` (the first models used 342 plus `other`), and the training data, test
   split and held-out data changed too, so before and after numbers are not controlled.
7. **The icon task scores against accessible names, with IoU matching only.** The labeled names are
   accessible names, my label list is mapped on the prediction side only, and matching is IoU 0.5 with no
   contained or click variant, so the share of unmatched labeled icons bounds every pipeline (Ayman item 3).
   Use it to compare pipelines, not as icon accuracy. "Labeled icons" there means any labeled element that
   carries a caption (6,631 after reviews 8 to 11; 3,888 before them).
8. **Boxes come from the baseline detector.** My models were trained and measured on the baseline
   YOLO11-m's boxes, and I did not run any combined pipeline with `yolo_prune` or `distilled_yolo`
   (Hunter and Landon item 1). If OCR changes, the crops change as well.
9. **Timings come from one shared laptop, partly measured while it was busy, and are not official.**
   Run-to-run noise is about 10%. Five of the eight retrained pipelines were timed with the unchanged
   detector stage slower than normal (304 to 315 ms against 272 to 286 ms), so their caption times are
   probably a few percent too slow; they are marked in the report, which lists every try. All timings
   use the 11 dev screenshots. Ratios should carry over to the reference machines better than absolute
   milliseconds; neither is official until rerun there. My baseline detector time (283 ms) is not comparable
   with the 220.8 ms in Hunter's README (a different time, set of 50 screenshots and load on the same
   laptop model).
10. **INT8 on Florence-2 is not a speed result.** It halves the file size at almost no agreement
    cost after fine-tuning, but it is not reliably faster on an ARM CPU (faster per screen, by 12.0%
    at `none` and 4.0 to 6.9% at the pruned levels where it is inside the noise, and slower at batch
    128).
11. **CUDA paths were never run.** The code exists and is unit tested on CPU only.
12. **Fine-tuning was short.** Five epochs on 100,000 icons
    (`results/icon_captioner/training/florence2_<level>_finetune.json`); validation exact match
    moved by 0.1 to 0.5 points in the last epoch, so longer training might close a little of the
    gap to the original captioner, not much.
13. **The plan changed from the proposal.** The proposal aimed pruning at the text decoder, and Phase 1
    expected the decoding loop to dominate. After profiling, pruning was aimed at the vision tower, because
    that is where the time is.
14. **Data and model licenses.** The training icons come from five public datasets (OS-Atlas
    macOS screenshots, ServiceNow/ui-vision, macpaw-research/Screen2AX-Tree, Writer/omniact, and
    ScreenParse, CC-BY-4.0) and the original captioner is OmniParser's fine-tuned Florence-2. OS-Atlas Linux
    screenshots were indexed but are held out and not used for anything. Each source has its own
    license. The derived weights are for this course project; check those licenses before any
    other use. The datasets themselves are not in the repo or in the weights repo.
15. **Data and sets are small or partial.** Web is one screenshot per website and 24.9% of used icons,
    and there are few Windows screenshots. 8 screenshots failed, 7 of them because of the baseline crash
    (Ayman item 9). The dev set is small (521 icons, 11 screenshots), and the fine-tune validation uses
    2,000 val icons.
16. **How this was produced.** The code, experiments and report were written with heavy use of an
    AI coding assistant (Claude Code) under my direction. Tests and an independent automated
    review passed, but treat it like any unreviewed teammate code until someone on the team
    has read it.

## Update 2026-12-02: why label accuracy is below 5%

Section 5e of `docs/icon_captioner_report.md` breaks the icon task down element by element for `icon_classifier` (script `experiments/icon_captioner/diagnose_icon_task.py`, summary `results/icon_captioner/icon_task_diagnosis.json`). In short: 4,202 of the 6,631 labeled elements never reach a captioner (1,918 are matched only by an OCR text element, and for 1,531 of those the OCR text already equals the true name; 2,284 match nothing); of the 2,429 that do, only 641 have a name spelled like a label. Of the 2,199 matched elements scored wrong, 1,633 are wording or names outside the label list and 566 are real classifier errors (321 `other`, 245 wrong label).

- **Ayman:** two changes in the shared eval would make the icon task measure the captioner: count a predicted OCR text element whose text equals the true name, and map the true names through the label map as well. I did not touch the eval.
- **Hunter, Landon:** 2,284 labeled elements (34.4%) match no predicted box at IoU 0.5 with the baseline detector and OCR; this number is yours to move, not the captioner's.
