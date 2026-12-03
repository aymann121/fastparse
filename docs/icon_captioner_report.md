# Icon captioner: results report

Owner: Alex. Status as of 2026-12-01. Branch `alex/icon-captioner`. How to reproduce everything here is in [`experiments/icon_captioner/README.md`](../experiments/icon_captioner/README.md); this report only gives results.

**Words used in this report.**

- **Baseline** is `omniparser_v2`: Phase 1's configuration, with 64 px icon crops on every device (`resize_crops=False` in `Florence2Captioner`; Phase 1 report, section 5, the paragraph "Captioner, CPU only" on 64 to 768 px upsampling; SPEC, section 2). The unfixed upstream behavior is `omniparser_v2_upstream_cpu` and is not used here.
- **The original captioner** is the baseline's fine-tuned Florence-2. It is the teacher of my models (their training captions come from it), and I write "the original captioner" everywhere else.
- **Label list** is my list of 389 labels plus `other` (section 2); "icon labels" are its entries.
- **Label agreement** (my script `experiments/icon_captioner/eval_agreement.py`): a model gives the same label as the original captioner, after both captions are mapped through the label list. It is the same kind of measure as Hunter's detector "fidelity" (`experiments/YOLO-prune/README.md`) and the OCR bench's "agreement with the baseline" (`ref_recall/precision@0.5`, top-level `README.md`): a comparison with the baseline's output, not with true labels.
- **Label accuracy** (the shared eval's `label_accuracy`, `fastparse/eval/metrics.py`): the share of labeled icons whose predicted caption, mapped through the label list, equals the name in the test labels, which are the true labels (section 5d).
- The agreement numbers come from `eval_agreement.py`, not from `fastparse-eval`. The top-level `README.md` asks for `fastparse-eval` numbers, but the shared eval has no agreement task; I request one in the team notes (Ayman, item 4). Speed and label accuracy do come from `fastparse-eval`.

This is the second version of the report. Three things changed since the first version (2026-11-29), and all numbers below are from the rerun unless they are marked as first models:

- **The team test set arrived** (150 screenshots uploaded by Regan on 2026-11-29: 94 web screenshots of 59 sites and 56 desktop). It is test data only; nothing from it is trained on. It is now the main generalization result. My own test split stays as the in-distribution number.
- **A leak was found and removed.** 26 of the 150 test screenshots (every `osatlas_*` file) were pixel-identical to OS-Atlas Linux screenshots in my first training data (20 in train, 5 in val, 1 in test), and 100 of my 267 OS-Atlas Linux screenshots were near-identical to test screenshots. All OS-Atlas Linux screenshots are now held out (split `held_out`, used for nothing) and every model was retrained. A rerun of the pixel check finds the same 26 copies, all `held_out`.
- **Web data was added.** The first models were 11 to 19 points worse on the 124 clean test screenshots than on my own split, and my data was about 5 percent web while the test set is 63 percent web. I added 11,431 web screenshots from ScreenParse (section 2) and retrained everything. **This design decision was informed by the composition of the test set and by the first models' results on it.** No test image or test caption was trained on, but the test set is no longer blind with respect to that one decision (section 9).

**The team's `main` was merged into this branch twice.**

- **First merge** (commit 1dea105, `main` as of 2026-11-29 21:14): the 150 test screenshots became labeled on `main` (`data/labels/`, described in `docs/SPEC.md`): 94 web (labels from the DOM), 26 OS-Atlas, 17 Aria-UI and 13 GUI-360 (accessibility labels), all reviewed by eye; SPEC calls them "reviewed drafts, not hand-drawn gold". Icons carry their accessible name in `caption`. It also brought the shared eval's icon task (section 5d), the OCR split into finder and reader, and an mAP fix; none of these changes the caption stage.
- **Second merge** (commit ee2a020, `main` at a8cffd3, 2026-12-01): Hunter's pruned detector (pipeline `yolo_prune`, with the reference `omniparser_v2_onnx`), Landon's distilled detector (pipeline `distilled_yolo`, new weights), the parse viewer, label reviews 8 to 11 and new detector recall metrics. The reviews changed the test labels, so the icon task of section 5d was re-run on them (2026-12-01). Nothing else in this report depends on the labels: agreement is measured against the original captioner.

## 1. Summary

The proposal lists three deliverables for the icon captioning stage. All three exist and were measured on one laptop:

1. **A compressed Florence-2 baseline** (section 4): the original captioner pruned at three levels and quantized to INT8, plus an unpruned level that only changes the runtime. Pipelines `florence2_<level>` and `florence2_<level>_int8`.
2. **An INT8 icon classifier and its label list** (sections 2 and 3): one label out of 389 plus `other` per icon, all icons of a screenshot in one batch. Pipelines `icon_classifier` and `icon_classifier_fp32`.
3. **Accuracy and speed for all three versions** - original, compressed and classifier (section 5). A profile of the original model (section 4) came first and changed where the pruning was aimed: most of its time is the vision tower, not the text decoder.

Most accuracy numbers here are label agreement with the original captioner, not a comparison with true labels. The one exception is label accuracy in the icon task of the shared eval (section 5d), which scores against the test labels; its numbers are from the re-run on the revised labels (2026-12-01). The pipeline names in the first column are the ones registered in `fastparse/pipeline.py`.

| Pipeline | What | Label agreement, my test split (%) | Label agreement, team test, all 150 (%) | Label accuracy, shared eval icon task (%) | `other` rate, team test (%) | Caption stage median (ms/screen) | Speedup, caption stage only | Total median (ms/screen) | Captioner (MB) |
|-|-|-|-|-|-|-|-|-|-|
| `omniparser_v2` | baseline (the original captioner) | 100.0 (reference) | 100.0 (reference) | 4.7 | 30.4 | 1,962 | 1.0x | 5,648 | 1,083.9 |
| `florence2_none` | ONNX Runtime image path, same weights | 100.0 | 100.0 | -- | 30.4 | 1,023 | 1.9x | 4,527 | 927.6 |
| `florence2_light` | light | 83.0 | 70.5 | 4.7 | 22.3 | 771† | 2.5x† | 4,395† | 957.0 |
| `florence2_medium` | medium | 80.2 | 66.1 | 4.5 | 21.6 | 471† | 4.2x† | 4,286† | 656.9 |
| `florence2_heavy` | heavy | 77.9 | 59.3 | 4.8 | 19.9 | 356† | 5.5x† | 4,663† | 539.9 |
| `florence2_heavy_int8` | heavy, INT8 | 77.6 | 59.4 | -- | 20.0 | 341 | 5.7x | 4,985 | 278.8 |
| `icon_classifier` | classifier, INT8 | 77.7 | 58.9 | 3.5 | 45.1 | 10.4 | 189x | 4,821 | 4.3 |

Read from `agreement_<pipeline>.json` (my test split, 15,374 icons), `agreement_team_test_<pipeline>.json` (team test, 5,069 icons) and `speed/<pipeline>_cpu_*.json` (one file per row, listed in section 5b; the 11 dev screenshots, CPU, 8 threads), all under `results/icon_captioner/`. The baseline row has no agreement file of its own; it is the reference, and its `other` rate is the original captioner's rate in `agreement_team_test_florence2_none.json`. `--` means no run exists (`florence2_none` has captions identical to the baseline; `florence2_heavy_int8` has no icon task run). The label accuracy column is from `official_icons/<pipeline>_cpu_20261201-*.json` (section 5d). **Speedup is the caption stage only**: the caption median of the earlier, undisturbed `omniparser_v2` run divided by the row's, not the speedup of the whole parse. The total median is the whole parse per screen, from the same speed file; OCR noise dominates the totals on my laptop (the OCR median is 2,817 to 4,498 ms across the eleven runs), so compare the caption stage across pipelines, not the totals. **† marks a run whose detector median was above 290 ms, so the laptop was busy** (section 5b); those medians are probably a few percent too slow. All ten variants are in section 5.

**Two test conditions, two different answers.** On my own split, which comes from the same public datasets as the training data, the pruned levels and the classifier in the table agree with the original captioner on 77.6 to 83.0 percent of icons. On the team's 150 test screenshots, which the models never saw, agreement is 58.9 to 70.5 percent. On the 124 screenshots that were never in my data it is 64.4 to 73.8 for the same models (section 7b). Adding web data to the training set did not raise the team-test numbers measurably (section 7b).

**The official baseline.** On the reference M2 Pro (Ayman's run, `results/phase1/omniparser_v2_cpu_20261126-135517.json`, 8 threads) the caption stage is 2,345 ms of 8,889 ms total; the detector is 290 ms and OCR 5,508 ms. My timings are from a different laptop (Apple M5 Pro) and are not official: SPEC takes official numbers only from the reference machines.

**Why the caption stage is no longer the limit.** In my baseline run on the 11 dev screenshots the stage medians are detector 283 ms, OCR 2,817 ms, caption 1,962 ms, total 5,648 ms (`speed/omniparser_v2_cpu_20261129-044319.json`; per-stage medians do not add up to the total median). In the `icon_classifier` run the caption stage is 10.4 ms and OCR is 4,498 ms of a 4,821 ms total, 93.3% of it. So the 189x is the caption stage only; the whole parse on my laptop goes from 5,648 ms to 4,821 ms (1.2x, from two runs under different load). That run was timed while the laptop was busy and OCR is the noisiest stage, so read "93%" as "OCR is almost all of the time", not as an exact share. Further caption work cannot help much; OCR is next.

**Checklist against the proposal** (the captioner's items and where each is satisfied):

- (a) Compressed Florence-2 baseline: section 4 (levels and INT8), results in section 5.
- (b) Label list built from Florence-2 captions: section 2.
- (c) Small INT8 classifier trained on those labels, all icons of a screenshot in one batch: section 3, results in section 5.
- (d) Measured: label agreement with Florence-2 in sections 5a, 7 and 7b; `other` rate in sections 2, 5a and 7b; speed in sections 5b and 5c.

## 2. Data and label list

**Icons.** 14,792 public screenshots were indexed: 3,361 desktop screenshots from four datasets plus 11,431 ScreenParse web screenshots. Icons were cropped with the baseline pipeline (YOLO11-m boxes after the OCR merge, the same 64x64 crop the baseline captioner uses) and captioned by the original captioner. That gave 179,003 icons from 12,506 screenshots; the rest had no icon box. Eight screenshots failed: one truncated image file, and 7 web pages that crash the baseline merge step because they have icon boxes but no OCR text (team notes, Ayman item 9).

**Held out and never used:** 18,443 icons from the 267 OS-Atlas Linux screenshots. The team's test set samples OS-Atlas Linux, and the subset is one desktop with many near-identical frames, so all of it is excluded from the label list, training, validation, calibration and my own test split. **Used:** 160,560 icons from 12,239 screenshots.

| Source | Used icons |
|-|-|
| ServiceNow/ui-vision | 76,524 |
| ScreenParse web (9,160 screenshots) | 39,958 |
| macpaw-research/Screen2AX-Tree | 24,444 |
| OS-Atlas macOS | 15,281 |
| Writer/omniact | 4,353 |

Web is 24.9% of the used icons.

**ScreenParse** (`docling-project/screenparse`, CC-BY-4.0, the dataset Landon's detector distillation also uses) is the web source: twelve of its parquet files spread over the alphabet of hosts (the files are sorted by host), 11,431 screenshots, one per website. Pages of the 59 test sites are skipped by host name (`experiments/icon_captioner/team_test_sites.txt`); none occurred.

**Splits** are by screenshot (hash of the screenshot id), so no screenshot is in two splits: train 129,419, val 15,767, test 15,374 icons. Test by source: ui-vision 7,507, ScreenParse 3,947, Screen2AX 2,573, OS-Atlas macOS 975, omniact 372. There are 17,188 distinct raw captions, and 25,288 crops are pixel-identical duplicates of another crop. Of the 15,374 test icons, 11,797 are crops whose pixels do not occur in train (the "unseen" columns below). The test set's desktop sources are OS-Atlas, Aria-UI and GUI-360; my training data never contained Aria-UI or GUI-360, and all OS-Atlas Linux is held out.

**How labels are built** (`build_labels.py`, details in the README): captions are normalized, embedded with all-MiniLM-L6-v2 and grouped by agglomerative clustering (cosine distance, average linkage, threshold 0.3). Captions seen fewer than 8 times, and labels with fewer than 40 train icons, go to `other`. A hand-reviewed overrides file renames, merges or drops clusters (114 entries, 45 of them drops to `other`) and pins single captions to a label (29 entries). It was reviewed again after the web data arrived, with contact sheets of icon crops for doubtful clusters. The result is 389 labels plus `other`. Two examples of what the review caught: the captions "in" and "initiative social hub" are both the LinkedIn logo and were merged into `linkedin`, and country names are flag icons and became `flag`.

| Split | `other` rate (%) |
|-|-|
| train | 27.4 |
| val | 27.0 |
| test | 27.3 |

From `label_stats.json`. One garbage caption that looks like an SVG path ("m00l05 455z") is 4.1% of the used icons and goes to `other`. So `other` is a mix of junk, rare captions and ambiguous icons, and a large `other` rate is partly by design. In test, 6.7% of icons carry a caption never seen in train, and 78.3% of those map to `other`.

| Label | Train icons | Raw captions merged into it (first three) |
|-|-|-|
| `next` | 5,551 | next; next help; next up |
| `close` | 4,184 | close; close or cancel action; cancel |
| `search` | 3,634 | search; find; search function |
| `calendar` | 3,464 | 1 september 2014; 2 september 2014; a calendar date |
| `blank` | 2,157 | a blank space for text or image; empty; a blank space for entering or exiting a document |
| `mail` | 1,950 | mail; email or mail; mailbox |
| `list` | 1,315 | a menu or list option; list; a dropdown menu |
| `minimize` | 1,309 | minimize; minimize the window; minimize window |

From `label_stats.json` (`top_labels`). The labels are the original captioner's words, so some are odd: `next` includes "next up", `calendar` is mostly dates, `blank` is many "a blank space for..." captions.

**Why this cut.** The grid in `label_stats.json` (`coverage_grid`) shows the share of train icons that get a real label (not `other`):

| Minimum train icons per label | Maximum labels | Labels kept | Train coverage (%) |
|-|-|-|-|
| 20 | 400 | 400 | 72.9 |
| 20 | 800 | 654 | 78.3 |
| 40 | 100 | 100 | 52.9 |
| 40 | 200 | 200 | 64.1 |
| 40 | 400 | 389 | 72.6 |
| 80 | 400 | 214 | 65.0 |
| 160 | 400 | 138 | 58.4 |

The chosen setting (40 and 400) keeps 389 labels and covers 72.6% of train; the label cap of 400 was not reached. Going to 20 icons per label would add 265 classes (654 labels) for +5.7 points of coverage, each with under 40 examples to learn from. Going to 100 labels loses a lot of coverage.

## 3. Icon classifier

Setup: timm backbones pretrained on ImageNet, 64x64 input, normalization inside the graph, 15 epochs, exported to ONNX (opset 17), static INT8 with ONNX Runtime (QDQ, per-channel) calibrated on train crops. One batch holds all icons of a screenshot. Accuracy below is val top-1 against the original captioner's label on the 15,767 val icons.

| Architecture | Best epoch | Val top-1 FP32 (%) | Macro accuracy (%) | Predicted `other` (%) | Val top-1 INT8 (%) | FP32 vs INT8 same prediction (%) | Size FP32 / INT8 (MB) | ONNX Runtime batch 128 FP32 / INT8 (ms) |
|-|-|-|-|-|-|-|-|-|
| `efficientnet_lite0` | 15 | 76.7 | 59.5 | 31.6 | 76.3 | 96.4 | 15.4 / 4.3 | 59.7 / 17.3 |
| `mobilenetv2_100` | 14 | 76.4 | 58.7 | 32.1 | 75.9 | 95.9 | 10.9 / 3.1 | 26.8 / 15.2 |
| `resnet50` | 15 | 77.5 | 60.6 | 31.6 | -- | -- | -- | -- |

From `training/classifier_<architecture>_metrics.json` and `training/classifier_<architecture>_quant_check.json` (6 threads; `resnet50` was never quantized, so it has no INT8 values). The original captioner's `other` rate on val is 27.0%; every model predicts `other` somewhat more often than that (31.6 to 32.1%).

- **`efficientnet_lite0` is the installed classifier.** `mobilenetv2_100` is an equal alternative: EfficientNet is ahead by 0.3 points in FP32 and 0.4 in INT8, and one standard error on 15,767 icons is about 0.3 points. In exchange MobileNet is smaller (3.1 against 4.3 MB in INT8) and faster in ONNX Runtime.
- **INT8 costs 0.4 points on val** for `efficientnet_lite0` (76.7% to 76.3%) and 0.3 points on my test split (78.0% to 77.7%, `agreement_icon_classifier_fp32.json` and `agreement_icon_classifier.json`). The file shrinks from 15.4 to 4.3 MB, and the caption median goes from 27.9 to 10.4 ms per screen on the 11 dev screenshots (2.7x; `speed/icon_classifier_fp32_cpu_20261130-033851.json` and `speed/icon_classifier_cpu_20261130-033451.json`). Per icon at batch 128 it is 0.51 ms in FP32 and 0.19 ms in INT8 (`ms_per_icon`; measured while the laptop was busy, so indicative).
- **Capacity check.** `resnet50` (about 6 times larger, never quantized) reaches 77.5% against 76.7%, a gain of 0.8 points, a bit over two standard errors. So capacity is not worth nothing, but a model 6 times larger buys less than one point; most of the remaining gap to the original captioner is label noise and the label list. The first version of this report found a gain of 0.2 points; with the larger and more varied data it is now 0.8.

## 4. Compressed Florence-2

**What the profile shows.** Phase 1 (`docs/phase1_report.md`, section 4) expected the roughly 20-step token-by-token decoding loop to be the likely cost of the captioner, with the vision encoder cheap on 64 px crops, and the proposal planned to prune the text decoder. The profile shows a different split, although Phase 1's observation that nearly all the time is in `generate()` holds, because the vision tower runs inside it. Profile of the original model on CPU, 128 icons in one batch, 15 decode steps, total 2,845 ms:

| Part | Time (ms) | Share (%) |
|-|-|-|
| DaViT vision tower | 2,301 | 80.9 |
| Text encoder | 107 | 3.8 |
| Decoder layers | 272 | 9.6 |
| Output layer | 113 | 4.0 |
| Other generate overhead | 52.0 | 1.8 |

From `florence_profile_cpu.json` (PyTorch, 8 threads; not rerun, because the original model did not change). Inside the vision tower, the window size is 12 at every stage, but the feature maps are only 16x16, 8x8, 4x4 and 2x2 at a 64x64 input, so most window tokens are zero padding:

| Stage | Feature map | Window tokens real / padded | Padding share (%) | Blocks (ms) | Patch embed (ms) |
|-|-|-|-|-|-|
| 0 | 16x16 | 256 / 576 | 55.6 | 797 | 19.4 |
| 1 | 8x8 | 64 / 144 | 55.6 | 50.2 | 75.6 |
| 2 | 4x4 | 16 / 144 | 88.9 | 597 | 209 |
| 3 | 2x2 | 4 / 144 | 97.2 | 192 | 360 |

Same file. By operation the tower time is depthwise convolution with position encoding 31.8%, spatial attention 28.1%, patch embedding 28.9%, MLP 7.9%, channel attention 3.3%. So padded window attention is a large part of the cost but not all of it. Most of the depthwise-convolution time is in stage 0 (710 of 732 ms in `block_ops_ms_by_stage`) and is PyTorch CPU convolution cost, not padding. The ONNX Runtime result below is consistent with that, but it was not broken down by operation. Pruning was aimed at the vision tower first.

**Levels.** All compressed levels keep the baseline generation settings (prompt `<CAPTION>`, greedy, at most 20 new tokens).

- `none`: original weights; only the runtime changes (image path in ONNX Runtime, language side in PyTorch). Captions are identical.
- `light`: window sizes [8, 8, 4, 2] (no padded tokens at 64x64) and the output vocabulary trimmed to the tokens that occur in train captions.
- `medium`: `light` plus 5 of 9 blocks in the third vision stage and 3 of 6 text encoder and decoder layers.
- `heavy`: `light` plus 3 of 9 blocks and 2 of 6 layers.
- `_int8`: ONNX Runtime dynamic quantization of the vision MatMul weights plus PyTorch dynamic quantization of the language model Linear layers (qnnpack).

`light`, `medium` and `heavy` were fine-tuned 5 epochs on 100,000 train icons with the original captioner's captions (next-token cross-entropy on the given captions, AdamW, lr 2e-5, batch 128, laptop GPU via MPS).

| Level | Vision tower (M params) | Text encoder + decoder (M) | Output layer (M) | Total (M) | Vocabulary kept | Captioner FP32 (MB) | Captioner INT8 (MB) |
|-|-|-|-|-|-|-|-|
| `none` | 90.4 | 100.8 | 39.4 | 231.4 | 51,289 | 927.6 | 417.0 |
| `light` | 90.4 | 100.8 | 7.3 | 238.8 | 9,554 | 957.0 | 384.8 |
| `medium` | 65.1 | 51.2 | 7.3 | 163.8 | 9,554 | 656.9 | 308.6 |
| `heavy` | 52.4 | 34.7 | 7.3 | 134.6 | 9,554 | 539.9 | 278.8 |

From `training/florence2_<level>_finetune.json` (`params_after`) and `model_size_mb.captioner` in `speed/`. **Parameter count.** My 231.4 M for the original is `params_after.total` in `training/florence2_none_finetune.json`, which `param_counts` in `prune_florence.py` computes as the sum of `numel` over `model.parameters()`, so each parameter counts once and the token embedding table that the output layer ties is counted once. `docs/SPEC.md` gives a rounder 271M for the captioner, which differs. Counting the tied table (39.4 M) a second time would give 270.8 M, which may be the reason, but SPEC does not say how it counted, so I do not claim it. The `light` total (238.8 M) is higher than the original because the trimmed output layer (7.3 M) is counted on top of the full token embedding table, which every level keeps; the original ties the two. The file size follows: `light` is slightly bigger than `none`. The kept vocabulary is 9,554 tokens (8,240 in the first version).

Validation exact match with the original captioner's caption, on 2,000 val icons, after each epoch (epoch 0 is before fine-tuning):

| Epoch | `light` (%) | `medium` (%) | `heavy` (%) |
|-|-|-|-|
| 0 | 46.0 | 0.0 | 0.0 |
| 1 | 59.7 | 54.8 | 51.1 |
| 2 | 64.1 | 61.0 | 59.0 |
| 3 | 67.0 | 63.7 | 60.9 |
| 4 | 70.2 | 66.6 | 64.5 |
| 5 | 70.3 | 67.1 | 64.7 |

From `training/florence2_<level>_finetune.json`. Best epoch is 5 for all three. `medium` and `heavy` produce no matching caption before fine-tuning; `light` already matches 46.0% because only windows and vocabulary changed. From epoch 4 to 5 the three curves moved by 0.1 to 0.5 points, after gaining about 3 points from epoch 3 to 4, so they are close to flat; more epochs might help a little, and this was not tried.

**INT8 on Florence-2.** Agreement lost by INT8, my test split, label agreement with the original captioner:

| Level | FP32 (%) | INT8 (%) | Change (points) |
|-|-|-|-|
| `none` | 100.0 | 85.6 | -14.4 |
| `light` | 83.0 | 82.6 | -0.4 |
| `medium` | 80.2 | 80.1 | -0.1 |
| `heavy` | 77.9 | 77.6 | -0.3 |

From `agreement_florence2_<level>.json` and `agreement_florence2_<level>_int8.json`. After fine-tuning, INT8 costs under half a point. On the `none` level, which was not fine-tuned, it costs 14.4 points. Why the fine-tuned levels are so much more robust to quantization was not investigated; they differ from `none` in the trimmed vocabulary and in having been trained on exactly this caption distribution. Static INT8 of the whole vision tower was tried and rejected. In the spike on 224 val crops (`vision_tower_runtime.json`, 6 and 6 threads) the INT8 image path matched 0.4% of captions (cosine 0.42), and INT8 on the convolutions only matched 16.5%. Dynamic INT8 of the language side matched 77.7% of captions before any fine-tuning, and at batch 128 it took 815 ms against 530 ms in FP32.

**ONNX Runtime alone.** For the image path of the unchanged model, ONNX Runtime FP32 took 1,003 ms against 1,637 ms in PyTorch for 128 icons, a speedup of 1.6x with cosine 1.0 and 100.0% identical captions (`vision_tower_runtime.json`, equal thread counts). Whole caption stage on the 11 dev screenshots: `omniparser_v2` 1,962 ms against `florence2_none` 1,023 ms (1.9x), with identical captions (`speed/`; both runs are undisturbed).

## 5. Results

### 5a. Agreement with the original captioner (all three test conditions)

My own test split (in distribution), 15,374 icons:

| Variant | Exact caption match (%) | Label agreement (%) | Label agreement, original captioner not `other` (%) | Variant `other` rate (%) | Unseen crops: exact (%) | Unseen crops: label (%) |
|-|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | 100.0 | 27.3 | 100.0 | 100.0 |
| `florence2_light` | 72.4 | 83.0 | 84.4 | 25.3 | 67.2 | 79.8 |
| `florence2_medium` | 69.1 | 80.2 | 82.4 | 24.3 | 63.7 | 76.6 |
| `florence2_heavy` | 66.7 | 77.9 | 80.8 | 23.2 | 60.9 | 73.8 |
| `florence2_none_int8` | 72.6 | 85.6 | 84.2 | 29.9 | 72.7 | 85.8 |
| `florence2_light_int8` | 71.8 | 82.6 | 84.1 | 25.2 | 66.6 | 79.4 |
| `florence2_medium_int8` | 68.8 | 80.1 | 82.2 | 24.4 | 63.5 | 76.5 |
| `florence2_heavy_int8` | 66.3 | 77.6 | 80.5 | 23.2 | 60.6 | 73.5 |
| `icon_classifier` | 38.3 | 77.7 | 75.5 | 31.2 | 37.0 | 74.3 |
| `icon_classifier_fp32` | 38.4 | 78.0 | 75.7 | 31.4 | 37.0 | 74.7 |

From `agreement_<variant>.json`, where `<variant>` is the name in the first column (for example `agreement_florence2_light.json`, `agreement_icon_classifier_fp32.json`): 15,374 test icons, 11,797 of them unseen crops. The original captioner's own `other` rate is 27.3% (27.1% on unseen crops). `exact_match` is the same caption string; `label_agreement` maps both captions through the label list. The classifier can only produce label strings, so its exact match is low by construction and label agreement is the fair column. Unseen crops are harder for every trained model (for example `icon_classifier` -3.4 points), and not for `none_int8`, which was never trained on this data.

All three test conditions side by side (label agreement):

| Variant | My test split, 15,374 icons (%) | Team test, all 150 screenshots, 5,069 icons (%) | Dev, 11 screenshots, 521 icons (%) |
|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | 100.0 |
| `florence2_light` | 83.0 | 70.5 | 73.5 |
| `florence2_medium` | 80.2 | 66.1 | 67.2 |
| `florence2_heavy` | 77.9 | 59.3 | 68.1 |
| `florence2_none_int8` | 85.6 | 86.8 | 89.1 |
| `florence2_light_int8` | 82.6 | 70.6 | 74.3 |
| `florence2_medium_int8` | 80.1 | 65.7 | 67.2 |
| `florence2_heavy_int8` | 77.6 | 59.4 | 67.6 |
| `icon_classifier` | 77.7 | 58.9 | 66.0 |
| `icon_classifier_fp32` | 78.0 | 59.5 | 65.8 |

From `agreement_<variant>.json`, `agreement_team_test_<variant>.json` and `agreement_dev_<variant>.json`, with `<variant>` as the first column (for example `agreement_team_test_florence2_light.json`). Details and discussion: dev in section 7, team test in section 7b. The numbers on my own split fell compared with the first version (for example `light` 86.2 to 83.0). The test split and the label list both changed, so the two sets of numbers are not on the same icons and not against the same labels.

### 5b. Speed per screen (same protocol as the official runs; not official, my laptop)

`fastparse-eval` speed task, CPU, **11 dev screenshots**, warmup 2, repeats 3, 8 torch threads: the protocol of the official runs (SPEC, section 5), but run on my laptop, so the numbers are not official. SPEC takes official numbers only from the reference machines. The 11 dev screenshots are OmniParser's own sample screenshots (Phase 1, section 1): desktop screenshots, 4 simple, 4 medium and 3 busy by the baseline's element count, unlabeled. Medians over screenshots, in ms. Vision and generate are the Florence-2 sub-stages (`caption.vision`, `caption.generate`); the classifier has one (`caption.inference`). For `omniparser_v2` the vision part is inside generate.

| Pipeline | Caption median | Caption p90 | Vision / generate (median) | Speedup, caption stage only | Captioner (MB) | Detector median (control) | Disturbed (detector above 290 ms) | OCR median | Total median | Result file in `speed/` |
|-|-|-|-|-|-|-|-|-|-|-|
| `omniparser_v2` | 1,962 | 3,100 | -- / 1,957 | 1.0x | 1,083.9 | 283 | no | 2,817 | 5,648 | `omniparser_v2_cpu_20261129-044319.json` |
| `florence2_none` | 1,023 | 1,514 | 495 / 529 | 1.9x | 927.6 | 275 | no | 3,072 | 4,527 | `florence2_none_cpu_20261129-050053.json` |
| `florence2_light` | 771 | 1,044 | 234 / 529 | 2.5x | 957.0 | 304 | yes | 3,605 | 4,395 | `florence2_light_cpu_20261130-034244.json` |
| `florence2_medium` | 471 | 603 | 184 / 293 | 4.2x | 656.9 | 310 | yes | 3,591 | 4,286 | `florence2_medium_cpu_20261130-040325.json` |
| `florence2_heavy` | 356 | 514 | 141 / 207 | 5.5x | 539.9 | 315 | yes | 3,919 | 4,663 | `florence2_heavy_cpu_20261130-040729.json` |
| `florence2_none_int8` | 900 | 1,531 | 397 / 495 | 2.2x | 417.0 | 283 | no | 3,460 | 4,880 | `florence2_none_int8_cpu_20261129-051602.json` |
| `florence2_light_int8` | 718 | 1,079 | 180 / 526 | 2.7x | 384.8 | 312 | yes | 3,863 | 4,669 | `florence2_light_int8_cpu_20261130-042822.json` |
| `florence2_medium_int8` | 440 | 667 | 142 / 288 | 4.5x | 308.6 | 311 | yes | 3,804 | 4,507 | `florence2_medium_int8_cpu_20261130-043242.json` |
| `florence2_heavy_int8` | 341 | 484 | 117 / 220 | 5.7x | 278.8 | 284 | no | 4,277 | 4,985 | `florence2_heavy_int8_cpu_20261130-044950.json` |
| `icon_classifier` | 10.4 | 17.5 | inference 9.7 | 189x | 4.3 | 286 | no | 4,498 | 4,821 | `icon_classifier_cpu_20261130-033451.json` |
| `icon_classifier_fp32` | 27.9 | 50.4 | inference 27.2 | 70.4x | 15.4 | 272 | no | 3,820 | 4,119 | `icon_classifier_fp32_cpu_20261130-033851.json` |

Speedup is the baseline caption median divided by the row's, and covers the caption stage only. The totals are the whole parse; they are not a speedup of the whole parse, because OCR is the noisiest stage (2,817 to 4,498 ms) and decides the totals.

**Timing conditions, and what to trust.** `omniparser_v2`, `florence2_none` and `florence2_none_int8` are the earlier runs from 2026-11-29 (their weights did not change; their detector medians are under 290 ms). The other eight pipelines were rerun with the retrained weights on the night of 2026-11-30, while other, unrelated work was running on the laptop the whole time, so waiting for a quiet machine was dropped. Each of the eight was timed up to three times and the try with the lowest detector median was kept (all tries are listed below); the JSON files of the other tries were not kept. The detector stage is identical in every pipeline, so its median is the control: 272 to 286 ms in the runs that were not disturbed, against 304 to 315 ms in the five rows marked disturbed. In those five the detector ran 7 to 11 percent slower than normal, so their caption medians are probably a few percent too slow, and their speedups too small. Caption medians varied by under 4 percent between the three tries of each pipeline. Run-to-run noise is roughly 10 percent. The OCR median varies much more, so compare the caption stage, not `total`, across pipelines. The speedups use the undisturbed baseline run, so they are conservative for the disturbed rows. The official numbers come from the same `fastparse-eval` speed command on the reference machines (team notes, Ayman item 1).

**Detector milliseconds are not comparable across our sections.** Hunter's README reports the baseline detector at 220.8 ms (PyTorch FP32, Apple M5 Pro CPU, median over a 50-screen timing set; `experiments/YOLO-prune/README.md`). My baseline run has 283 ms for the same detector on the 11 dev screenshots, on the same laptop model at a different time. The screenshot sets and the load differ, so neither detector value should be read against the other.

**All speed tries of the retrained pipelines** (`results/icon_captioner/speed_tries_20261130.txt`; 2026-11-30, 03:38 to 04:53, Apple M5 Pro, CPU, 8 threads, dev split; one line per try of `fastparse-eval --pipeline <name> --device cpu --split dev --tasks speed`). Medians in ms. "Other CPU" is the summed CPU percent of non-python processes at the end of the try. The kept try is the one with the lowest detector median, and its JSON file is the one in the table above.

| Pipeline | Try | Detector median (ms) | Caption median (ms) | Other CPU (%) | Time | Kept |
|-|-|-|-|-|-|-|
| `icon_classifier` | 1 | 286 | 10.4 | 125 | 03:38 | kept |
| `icon_classifier_fp32` | 1 | 272 | 27.9 | 149 | 03:42 | kept |
| `florence2_light` | 1 | 304 | 771 | 286 | 03:46 | kept |
| `florence2_light` | 2 | 317 | 759 | 104 | 03:50 | -- |
| `florence2_light` | 3 | 318 | 783 | 106 | 03:54 | -- |
| `florence2_medium` | 1 | 323 | 481 | 123 | 03:58 | -- |
| `florence2_medium` | 2 | 318 | 478 | 104 | 04:02 | -- |
| `florence2_medium` | 3 | 310 | 471 | 143 | 04:07 | kept |
| `florence2_heavy` | 1 | 315 | 356 | 115 | 04:11 | kept |
| `florence2_heavy` | 2 | 322 | 358 | 124 | 04:15 | -- |
| `florence2_heavy` | 3 | 326 | 368 | 119 | 04:19 | -- |
| `florence2_light_int8` | 1 | 313 | 744 | 102 | 04:23 | -- |
| `florence2_light_int8` | 2 | 314 | 735 | 116 | 04:27 | -- |
| `florence2_light_int8` | 3 | 312 | 718 | 107 | 04:32 | kept |
| `florence2_medium_int8` | 1 | 311 | 440 | 110 | 04:36 | kept |
| `florence2_medium_int8` | 2 | 316 | 447 | 109 | 04:40 | -- |
| `florence2_medium_int8` | 3 | 317 | 444 | 113 | 04:45 | -- |
| `florence2_heavy_int8` | 1 | 321 | 344 | 104 | 04:49 | -- |
| `florence2_heavy_int8` | 2 | 284 | 341 | 106 | 04:53 | kept |

The classifiers were timed once and `florence2_heavy_int8` twice, because timing stopped at the first try with a detector median of 290 ms or less: the classifiers' first try, and the second try of `florence2_heavy_int8` (284 ms, after a first try at 321 ms).

### 5c. Throughput per icon, and the two INT8 regimes

| Level | Per screen FP32 (ms) | Per screen INT8 (ms) | INT8 vs FP32 (%) | Per icon FP32 (ms) | Per icon INT8 (ms) |
|-|-|-|-|-|-|
| `none` | 1,023 | 900 | -12.0 | 13.93 | 14.62 |
| `light` | 771† | 718† | -6.9 | 8.26 | 9.68 |
| `medium` | 471† | 440† | -6.6 | 5.26 | 6.28 |
| `heavy` | 356† | 341 | -4.0 | 4.29 | 5.07 |
| `icon_classifier` | 27.9 | 10.4 | -62.8 | 0.51 | 0.19 |

Per screen from `speed/` (the files of section 5b; 11 dev screenshots, 8 threads, a screenshot's icons in one batch; † marks a disturbed run); per icon from `ms_per_icon` in `agreement_<variant>.json` (batch 128, 6 threads, measured under the same load, so indicative). For the classifier the pair is FP32 then INT8. The two regimes disagree for Florence-2, and both are reported without picking one:

- **Per screen**, the INT8 caption median is lower than FP32 at every level, by 12.0% at `none` (1,023 to 900 ms), 6.9% at `light`, 6.6% at `medium` and 4.0% at `heavy`. Only `none` is outside the roughly 10% run-to-run noise, and it is one pair of runs, both undisturbed. The other three pairs are inside the noise and are not clean comparisons: the `light` and `medium` runs were all disturbed, and at `heavy` the FP32 run was disturbed (detector 315 ms) while the INT8 run was not (284 ms). The INT8 p90 is higher than the FP32 p90 at `none`, `light` and `medium` and lower at `heavy` (484 against 514 ms).
- **At batch 128** (`ms_per_icon`, one measurement per variant, taken under load), INT8 is slower than FP32 at every level: by 5% at `none` (13.93 to 14.62 ms, inside the noise) and by 17 to 19% at `light`, `medium` and `heavy`.
- **Size** is the solid INT8 benefit: the captioner shrinks from 927.6 to 417.0 MB at `none` and from 539.9 to 278.8 MB at `heavy`.

Per icon the original takes 13.93 ms (`florence2_none`, the unpruned weights), `heavy` 4.29 ms, and the INT8 classifier 0.19 ms. There is no batch-128 number for `omniparser_v2` itself; it has no agreement file.

### 5d. Icon task of the shared eval (labeled test split)

The shared eval's icon task scores label accuracy against the true labels (the test labels on `main`), on the 150 labeled team test screenshots. It is the only number in my part scored against labels not produced by Florence-2. I ran it on my laptop with one repeat, so it is not an official run (official numbers come only from the reference machines):

```bash
fastparse-eval --pipeline <p> --device cpu --split test --tasks icons --label-map data/icon_labels/label_map.json --out results/icon_captioner/official_icons
```

(The output folder is called `official_icons` from the first version; the runs in it are not official. The files are `official_icons/<pipeline>_cpu_20261201-*.json`, one per pipeline: `omniparser_v2_cpu_20261201-163839.json`, `florence2_light_cpu_20261201-173120.json`, `florence2_medium_cpu_20261201-180535.json`, `florence2_heavy_cpu_20261201-171446.json` and `icon_classifier_cpu_20261201-163838.json`.)

**Which labels, and what changed.** "Labeled icons" in this task means any labeled element that carries a caption (`icon_metrics` in `fastparse/eval/metrics.py`), not only elements of type `icon`. After label reviews 8 to 11 on `main`, the test labels hold 6,631 such elements (`icons.labeled_icons` in the result files, which agrees with my recount from `data/labels/` with the same rule): 3,508 of type `icon`, 1,361 `link`, 930 `button`, 374 `menu` and 209 `input` (249 more are `image`, `checkbox`, `other` and `text`), with about 2,480 distinct normalized names. Before the reviews there were 3,888. **The numbers in the first version of this section were scored on the labels before reviews 8 to 11; the five pipelines were re-run on the revised labels on 2026-12-01 (one repeat each), and the table below is the re-run.** The old files are in git history (commit 4ce51fa), not in the tree.

| Pipeline | Labeled icons | Matched to a predicted box at IoU 0.5 (%) | `label_accuracy`, shared eval (fraction) | Label accuracy, all labeled icons (%) | Correct icons (derived) | Correct among matched icons (derived, %) |
|-|-|-|-|-|-|-|
| `omniparser_v2` | 6,631 | 36.6 | 0.047 | 4.7 | 311 | 12.8 |
| `florence2_none` | -- | -- | -- | -- | -- | -- |
| `florence2_light` | 6,631 | 36.6 | 0.047 | 4.7 | 311 | 12.8 |
| `florence2_medium` | 6,631 | 36.6 | 0.045 | 4.5 | 300 | 12.4 |
| `florence2_heavy` | 6,631 | 36.6 | 0.048 | 4.8 | 317 | 13.1 |
| `icon_classifier` | 6,631 | 36.6 | 0.035 | 3.5 | 230 | 9.5 |

From `icons.labeled_icons`, `icons.matched` and `icons.label_accuracy` in the five files. `matched` is 0.3663 (2,429 of 6,631) in every file, because detector and OCR are identical in all five pipelines. The `label_accuracy` fraction is what `scripts/make_tables.py` prints, with three decimals (it lets these rows be matched to the paper table). The last two columns are derived: correct icons = `label_accuracy` x 6,631, and correct among matched = correct icons / 2,429. The files hold no per-source breakdown, so none is given. `florence2_none` has captions identical to the baseline and was not run (`--`).

**How a labeled icon is scored.** It counts as correct when a predicted element overlaps it at IoU 0.5 and the prediction's caption, passed through the caption-to-label map, equals the labeled name after normalization. Unmatched labeled icons count as wrong. Only the prediction side is mapped. The labeled names are accessible names from the applications ("close window" where my list has `close`, application names such as "thunderbird mail"), so absolute values are low for every pipeline, the unchanged baseline included. **Read the column as a comparison between pipelines on equal terms, not as absolute icon accuracy.**

**Two causes of low values.** Matching is IoU 0.5 only. The top docstring of `fastparse/eval/metrics.py` says IoU undercounts a detector that boxes a whole control (a pill tab, a toolbar button) whose label boxes only its text or glyph, and `main` added `recall_contained` and `recall_click` for the detector for that reason. The icon task has no contained or click variant, so the share of labeled icons that no predicted box matches at IoU 0.5 bounds the accuracy of every pipeline: no caption can score on an unmatched icon. All pipelines share the detector and OCR, so that share is the same for all of them and only the captions differ. The low label accuracy therefore has two causes: unmatched boxes, and names that do not map onto my label list. The matched share is 36.6%, so the ceiling for every pipeline here is 36.6%, and the best pipeline reaches 4.8%: the task measures the detector as much as the captioner. How the remaining gap splits between boxes the captioner could not have scored and names that do not map, I did not measure.

**What the files show.** The pruned Florence-2 levels are within 0.2 points of the baseline: 4.5% (`medium`) to 4.8% (`heavy`) against 4.7%. `light` ties the baseline exactly at 311 correct icons, `heavy` is 6 icons above it (317) and `medium` 11 below (300). The classifier is 1.2 points below the baseline, 81 icons fewer (230 against 311). There are no repeated runs, so I do not call the differences of 6 or 11 icons significant, and I would read no order into the four Florence-2 based pipelines. The classifier gap is the only one I would call clear, and only in the sense that it is much larger than the other differences. Absolute values stay low for the reasons above (accessible names, only the prediction side mapped), and only 36.6% of labeled elements are matched to any predicted box.

**The first version (old labels, before reviews 8 to 11).** On 3,888 labeled elements the same pipelines scored 7.3% (284 correct icons) for the baseline, 7.5% (290) for `light`, 7.0% (273) for `medium`, 7.4% (288) for `heavy` and 5.8% (227) for the classifier, with 52.1% matched. The revised labels add names to links (0 to 1,361 named elements) and menus (3 to 374), and many elements moved from `button` (2,560 to 930) to `icon` (1,009 to 3,508), so the denominator grew by 71% (3,888 to 6,631) while the count of correct icons changed little (284 to 311 for the baseline), which is why the percentages fell. The order is nearly the same: the classifier is last and `medium` is below the baseline in both versions. What changed is that `light` and `heavy` swapped places by a few icons, and that the baseline was 6 icons below `light` and 4 below `heavy` before, and is now level with `light` and 6 below `heavy`. Agreement with the original captioner (5a) and this task measure different things.

**Paper table rows.** `python scripts/make_tables.py compare --split test results/**/*.json` takes one split. My speed runs are on dev (as in Phase 1) and my icon runs are on test, so my rows get `--` in its CPU ms column. Its stage table (`stages`) knows only `caption.generate`, so my `caption.vision` and `caption.inference` sub-stages are dropped from it. The command that fills these rows on the reference machine is `fastparse-eval --pipeline <p> --device cpu --split test --tasks speed,icons --label-map data/icon_labels/label_map.json`. I did not run the speed task on the test split on my laptop, because it would not be official.

What `.venv/bin/python -I scripts/make_tables.py compare --split test results/**/*.json` prints for my rows (the table also has columns for mAP, small recall and OCR CER, which are `--` for these rows because I ran only the icon task; sizes are the total over the three stages, rounded to whole MB):

```
omniparser\_v2 & -- & -- & -- & -- & -- & 0.047 & 1,223 \\
florence2\_heavy & -- & -- & -- & -- & -- & 0.048 & 679 \\
florence2\_light & -- & -- & -- & -- & -- & 0.047 & 1,096 \\
florence2\_medium & -- & -- & -- & -- & -- & 0.045 & 796 \\
icon\_classifier & -- & -- & -- & -- & -- & 0.035 & 143 \\
```

The columns are Version, CPU ms, GPU ms, mAP@0.5, Small recall, OCR CER, Icon acc. and Size MB.

### 5e. Where the label accuracy is lost (added 2026-12-02)

Label accuracy in the shared eval is below 5% for every pipeline. To see why, `experiments/icon_captioner/diagnose_icon_task.py` re-runs the `icon_classifier` pipeline on the 150 test screenshots (main at e9ffb4e), reproduces the shared eval exactly (6,631 labeled elements, 2,429 matched, 230 correct) and records every labeled element. Summary: `results/icon_captioner/icon_task_diagnosis.json`. The original captioner was not re-run for this breakdown (no time before the deadline); its shared eval count is 311.

**1. Most labeled elements never reach the captioner (the boxes, not my part).**

| Labeled elements | Count | Share (%) |
|-|-|-|
| Matched to a predicted element with a caption (an icon box) | 2,429 | 36.6 |
| Matched only to an OCR text element | 1,918 | 28.9 |
| Matched to nothing at IoU 0.5 | 2,284 | 34.4 |

For 1,531 of the 1,918 elements matched only to OCR text (79.8%), the OCR text equals the true name: the pipeline output already carries the right name for these links, buttons and menus, but the icon task only scores predictions that have a caption, so they count as wrong.

**2. Most true names cannot be written with the label list (the scoring rule and the label list).** Of the 2,429 matched elements, 641 have a true name that is spelled like one of the 390 label names, 228 more map to a real label through the caption-to-label map ("close window" to `close`), 236 map to `other`, and 1,324 are not in the map at all (application names such as "thunderbird mail", proper nouns, long phrases). The shared rule maps only the prediction, so 641 (9.7% of all 6,631) is the most any label-list captioner can score on these boxes. With both sides mapped the most is 869.

**3. What the classifier does on the 869 elements it could get right.** Same label as the true name: 295 (33.9%). `other`: 321 (36.9%). A different real label: 253 (29.1%).

**Kinds of the 2,199 matched elements scored wrong**, each element in one kind:

| Kind | Count | Is it a classifier error? |
|-|-|-|
| True name and prediction both map to `other` | 797 | No: the name is outside the label list |
| True name cannot be mapped, prediction is a real label ("ubuntu software" against `app store`) | 675 | No under this label list; a free-text name is needed |
| Same label once the true name is mapped too ("close window" against `close`, "reload" against `refresh`) | 65 | No: wording only |
| Prediction is a word of the true name ("align center" against `center`, "firefox web browser" against `firefox`) | 90 | No: wording only |
| True name is the element's visible text | 6 | No |
| Classifier says `other`, true name maps to a real label | 321 | Yes |
| Wrong real label ("print" against `search`, "table" against `grid`) | 245 | Yes |

So 1,633 of the 2,199 (74.3%) are not mistakes of the classifier in a useful sense, and 566 (25.7%) are: too many `other` answers and confusions between labels. The wrong-label pairs were not sorted into near-synonyms and real confusions; the 40 most frequent pairs are in the summary file for a person to judge.

**What follows.** The low number is mainly a property of the task: boxes (item 1), free-text names scored against a fixed label list (item 2). It is the same for the original captioner, which scores 311. The real weakness of the classifier is its `other` rate on unfamiliar screenshots (321 of 869), which matches the 45.1% `other` rate in section 5a. Three changes would raise the score and were not made: counting OCR text elements in the icon task and mapping the true names (both in the shared eval, Ayman's part); and training the classifier on true names, which needs the datasets' annotation files (only ScreenParse's are still on disk, and they name about 9.5% of its icons). No model was retrained for this section.

## 6. Error analysis of the classifier

Test split, `icon_classifier` (INT8), label agreement 77.7% (`errors_icon_classifier.json`). The 22.3% of errors split into:

| Error type | Share of all test icons (%) |
|-|-|
| Original captioner gave a label, classifier said `other` | 8.4 |
| Original captioner said `other`, classifier gave a label | 4.5 |
| Both gave labels, but different ones | 9.4 |

More than half of the errors (57.9% of them) involve `other` on one side. `other` is the least well defined class, so many of these are probably boundary cases and not wrong icons; they were not inspected one by one.

| Dataset | Test icons | Label agreement (%) |
|-|-|-|
| omniact | 372 | 74.5 |
| OS-Atlas macOS | 975 | 79.4 |
| Screen2AX | 2,573 | 82.0 |
| ScreenParse (web) | 3,947 | 68.4 |
| ui-vision | 7,507 | 81.1 |

| Original captioner's label frequency (train) | Test icons | Label agreement (%) |
|-|-|-|
| 1,000 plus | 3,356 | 87.5 |
| 300 to 999 | 4,052 | 78.7 |
| 100 to 299 | 2,368 | 66.3 |
| under 100 | 1,407 | 53.2 |
| other | 4,191 | 83.6 |

Both from `errors_icon_classifier.json`. ScreenParse (web) is now the hardest source: 68.4% against 74.5 to 82.0% for the desktop sources, on the largest group after ui-vision. Rare labels are clearly harder, as before.

Most frequent confusions (the original captioner's label, then the classifier's label, count). Three kinds show up:

- **Near-synonyms, so the classifier is arguably right:** `next` as `forward` (18) and `forward` as `next` (16), `blank` as `empty screen` (13) and `empty screen` as `blank` (10), `rectangle` as `square` (12) and `square` as `rectangle` (11). The list has separate labels for words the original captioner uses almost interchangeably.
- **Real visual mistakes:** `close` as `mail` (20), `create a new document or file` as `close` (16), `next` as `back` (11), `table` as `window` (11). Some of these are small glyphs that look alike at 64x64.
- **Boundary with `other`:** the largest confusions are `other` predicted as `blank` (41), `close` as `other` (39), `blank` as `other` (32), `calendar` as `other` (31) and `other` as `close` (31).

One flaw of the label list shows up here: the original captioner's `add` is predicted as the label `add new project project project` (17 times). That label is named after a degenerate caption, and the clustering put it next to `add`. I did not clean it up.

The seven labels with the lowest agreement (the first seven entries of `worst_labels`): `create a new document or file` 18.2% (n=44), `a painting or painting tool` 28.1% (n=32), `music app` 29.2% (n=24), `design` 36.4% (n=22), `a horizontal orientation` 36.7% (n=30), `a horizontal bar of text` 37.1% (n=35), `create new item` 41.7% (n=36). These are mostly vague captions from the original captioner that a human would also struggle to reproduce.

## 7. Dev screenshots

| Variant | My test split (%) | Dev (%) | Dev minus my split (points) | Dev, first models (%) | Dev `other` rate (%) | Dev exact match (%) |
|-|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | +0.0 | 100.0 | 30.3 | 100.0 |
| `florence2_light` | 83.0 | 73.5 | -9.5 | 71.6 | 21.9 | 58.5 |
| `florence2_medium` | 80.2 | 67.2 | -13.0 | 69.1 | 21.9 | 51.3 |
| `florence2_heavy` | 77.9 | 68.1 | -9.8 | 66.6 | 20.7 | 53.7 |
| `florence2_none_int8` | 85.6 | 89.1 | +3.5 | 88.5 | 30.3 | 74.7 |
| `florence2_light_int8` | 82.6 | 74.3 | -8.3 | 72.9 | 24.0 | 57.2 |
| `florence2_medium_int8` | 80.1 | 67.2 | -12.9 | 70.3 | 21.7 | 51.6 |
| `florence2_heavy_int8` | 77.6 | 67.6 | -10.1 | 65.8 | 20.9 | 52.4 |
| `icon_classifier` | 77.7 | 66.0 | -11.7 | 65.6 | 45.7 | 29.9 |
| `icon_classifier_fp32` | 78.0 | 65.8 | -12.1 | 67.8 | 45.7 | 29.2 |

From `agreement_<variant>.json`, `agreement_dev_<variant>.json` and, for the first models, `git show d5ff86b:results/icon_captioner/agreement_dev_<variant>.json`. The dev set is the 11 OmniParser sample screenshots of Phase 1 (desktop, 4 simple, 4 medium, 3 busy, unlabeled): Excel, Word, OneNote, VS Code with Teams, Edge pages and Windows desktops (`data/manifest.json`). It has 521 icons, so one standard error is about 2 points near 70% agreement; treat single cells loosely. The original captioner's `other` rate is 30.3% on dev against 27.3% on my test split.

**Did the gap to my own split shrink?** Yes, on paper: the trained models lose 8.3 to 13.0 points on dev now, against 13.2 to 17.2 points before (`light` -9.5 against -14.7, `heavy` -9.8 against -16.8, `icon_classifier` -11.7 against -15.5). But dev agreement itself barely moved: `light` 71.6 to 73.5, `medium` 69.1 to 67.2, `heavy` 66.6 to 68.1, `icon_classifier` 65.6 to 66.0, all inside the noise of 521 icons. The gap shrank mainly because the in-distribution numbers fell (for example `light` 86.2 to 83.0), not because dev got better. `florence2_none_int8`, which was not trained on this data, still does not lose anything (+3.5).

The likely reading is still domain shift: the dev screenshots are Windows and Office screenshots, and my training data comes from five other public datasets (section 2). One visible symptom: on dev `icon_classifier` says `other` 45.7% of the time against the original captioner's 30.3%, while the pruned Florence-2 levels say it less often than the original captioner. This is a reading of the numbers, not a tested cause.

### 7b. Team test set

150 screenshots uploaded by Regan on 2026-11-29: 94 web (59 sites) and 56 desktop (26 OS-Atlas, 17 Aria-UI, 13 GUI-360). The run is `eval_agreement.py --screens`, so these are again agreements with the original captioner, in 5,069 icons: 993 web and 4,076 desktop, of which 2,534 are in the 26 OS-Atlas screenshots.

**Retrained models, all 150, web, desktop and OS-Atlas:**

| Variant | All 150 (%) | Web, 94 screenshots (%) | Desktop, 56 screenshots (%) | The 26 OS-Atlas screenshots (%) | Variant `other` rate, all 150 (%) | Variant `other` rate, web (%) |
|-|-|-|-|-|-|-|
| original captioner (`omniparser_v2`) | -- | -- | -- | -- | 30.4 | 34.9 |
| `florence2_none` | 100.0 | 100.0 | 100.0 | 100.0 | 30.4 | 34.9 |
| `florence2_light` | 70.5 | 75.6 | 69.2 | 67.2 | 22.3 | 27.6 |
| `florence2_medium` | 66.1 | 69.9 | 65.1 | 63.2 | 21.6 | 27.2 |
| `florence2_heavy` | 59.3 | 66.8 | 57.5 | 54.1 | 19.9 | 24.6 |
| `florence2_none_int8` | 86.8 | 88.6 | 86.3 | 86.8 | 30.7 | 34.0 |
| `florence2_light_int8` | 70.6 | 74.6 | 69.6 | 67.2 | 22.4 | 27.5 |
| `florence2_medium_int8` | 65.7 | 69.5 | 64.7 | 63.3 | 21.0 | 26.8 |
| `florence2_heavy_int8` | 59.4 | 66.6 | 57.7 | 54.5 | 20.0 | 24.5 |
| `icon_classifier` | 58.9 | 66.6 | 57.0 | 52.5 | 45.1 | 45.6 |
| `icon_classifier_fp32` | 59.5 | 67.9 | 57.5 | 53.4 | 45.8 | 45.8 |

From `agreement_team_test_<variant>.json` (all 150, with `by_group`) and `agreement_team_test_osatlas_<variant>.json` (the 26 OS-Atlas screenshots, 2,534 icons; its `excluded` field is 124), with `<variant>` as the first column. The original captioner's `other` rate is 30.4% over all 150 and 34.9% on web. The pruned Florence-2 levels say `other` less often than the original captioner (19.9 to 22.4% against 30.4%); the classifier says it far more often (45.1% INT8, 45.8% FP32). The `none_int8` row never saw my data and scores 86.8% on the 150; it is the control for the others.

**Before and after, on the same screenshots.** The first models (commit d5ff86b) were scored on the 124 screenshots that were not in my training data: 2,535 icons, 1,542 desktop and 993 web (`git show d5ff86b:results/icon_captioner/agreement_team_test_<variant>.json`; its `n` is 2,535 and `excluded` is 26). The retrained models were scored on all 150. To compare like with like, **the "retrained" columns for the 124 are derived**, as (n_all x label_all - n_os x label_os) / (n_all - n_os), from the all-150 file and the OS-Atlas file; the desktop part of the 124 is derived the same way from the `desktop` group. The web group is the same 993 icons in both versions, so its retrained numbers are read directly.

| Variant | 124 clean: first models (%) | 124 clean: retrained, derived (%) | Change (points) | Web: first (%) | Web: retrained (%) | Change (points) | Desktop of the 124: first (%) | Desktop of the 124: retrained, derived (%) | Change (points) |
|-|-|-|-|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | +0.0 | 100.0 | 100.0 | +0.0 | 100.0 | 100.0 | +0.0 |
| `florence2_light` | 74.9 | 73.8 | -1.1 | 76.6 | 75.6 | -1.0 | 73.8 | 72.6 | -1.2 |
| `florence2_medium` | 69.6 | 68.9 | -0.7 | 69.7 | 69.9 | +0.2 | 69.5 | 68.2 | -1.3 |
| `florence2_heavy` | 64.0 | 64.4 | +0.4 | 64.4 | 66.8 | +2.4 | 63.8 | 62.9 | -0.9 |
| `florence2_none_int8` | 87.2 | 86.7 | -0.4 | 89.3 | 88.6 | -0.7 | 85.8 | 85.5 | -0.3 |
| `florence2_light_int8` | 75.0 | 74.0 | -1.0 | 76.4 | 74.6 | -1.8 | 74.1 | 73.5 | -0.5 |
| `florence2_medium_int8` | 69.0 | 68.0 | -1.0 | 69.6 | 69.5 | -0.1 | 68.7 | 67.1 | -1.6 |
| `florence2_heavy_int8` | 64.5 | 64.4 | -0.1 | 65.1 | 66.6 | +1.5 | 64.1 | 63.0 | -1.1 |
| `icon_classifier` | 63.3 | 65.2 | +1.9 | 68.4 | 66.6 | -1.8 | 60.0 | 64.3 | +4.3 |
| `icon_classifier_fp32` | 64.8 | 65.6 | +0.8 | 69.0 | 67.9 | -1.1 | 62.1 | 64.2 | +2.1 |

**What the comparison shows.** Adding web data did not help measurably on the 124 clean screenshots, and it did not help on web:

- **On the 124 clean screenshots**, the change is between -1.1 and +1.9 points. Three of the ten variants are higher: `heavy` (+0.4), `icon_classifier` (+1.9) and `icon_classifier_fp32` (+0.8). Six are lower, by 0.1 to 1.1 points: `light`, `medium`, `light_int8`, `medium_int8`, `heavy_int8` and `none_int8` (-0.4, never trained on my data). `none` is unchanged at 100. One standard error on 2,535 icons near 65% is about 1 point, more once icons from the same screenshot are counted as correlated, so most of these changes are noise.
- **On web**, the same 993 icons, the change is -1.8 to +2.4 points with no consistent sign: `heavy` +2.4 and `heavy_int8` +1.5, but the classifier -1.8, `light_int8` -1.8 and `light` -1.0. Web grew from about 5% to 24.9% of the training icons, and web agreement did not rise.
- **On the desktop part of the 124**, the classifier gained (+4.3 INT8, +2.1 FP32) and the trained Florence-2 variants lost 0.5 to 1.6 points (`none_int8`, which never trained on my data, lost 0.3). The classifier's gain on desktop is the largest single change in the table. I did not test why.
- The label list changed as well (342 labels plus `other` in the first version, 389 plus `other` now), so the two columns agree with the original captioner on different label sets. The comparison is a fair reading of "did the retrained system agree with the original captioner more", not a controlled test of the web data alone, which would need the old label list with the new data.

So the headline: **the web data brought no measurable gain on the team's clean screenshots.** The gap between my own split and the team test did shrink, from 11 to 19 points to about 9 to 14 points on the 124 (for example `light` 83.0 against 73.8, `heavy` 77.9 against 64.4), but that is because my own split numbers fell, not because the team test numbers rose. The other findings of the first version hold: heavier pruning generalizes worse (`light` 73.8, `medium` 68.9, `heavy` 64.4 on the 124, a spread of 9.4 points between `light` and `heavy`, against 5.1 points on my split), and the classifier retreats to `other`.

**What happened on the 26 OS-Atlas screenshots.** In the first models these 26 were in the training data, and the models scored 89.0 to 94.2% on them. Now they are held out:

| Variant | First models, trained on these 26 (%) | Retrained, held out (%) | Change (points) | Retrained, other 124 (%) | 26 minus 124 (points) |
|-|-|-|-|-|-|
| `florence2_none` | 100.0 | 100.0 | +0.0 | 100.0 | +0.0 |
| `florence2_light` | 94.2 | 67.2 | -27.0 | 73.8 | -6.6 |
| `florence2_medium` | 92.1 | 63.2 | -28.9 | 68.9 | -5.7 |
| `florence2_heavy` | 90.9 | 54.1 | -36.8 | 64.4 | -10.3 |
| `florence2_none_int8` | 86.4 | 86.8 | +0.4 | 86.7 | +0.0 |
| `florence2_light_int8` | 93.8 | 67.2 | -26.6 | 74.0 | -6.8 |
| `florence2_medium_int8` | 91.8 | 63.3 | -28.5 | 68.0 | -4.8 |
| `florence2_heavy_int8` | 91.0 | 54.5 | -36.5 | 64.4 | -9.9 |
| `icon_classifier` | 89.0 | 52.5 | -36.5 | 65.2 | -12.7 |
| `icon_classifier_fp32` | 89.9 | 53.4 | -36.5 | 65.6 | -12.3 |

From `agreement_team_test_osatlas_<variant>.json` against `git show d5ff86b:results/icon_captioner/agreement_team_test_seen_<variant>.json`. Every trained variant lost 27 to 37 points on these 26 screenshots, and they are now the hardest part of the test set: 5 to 13 points below the same model's score on the other 124. The first numbers (89 to 94%) were what training on the test screenshots looks like, and any icon number that included them was inflated. The control `none_int8`, which never trained on these screenshots, is unchanged (86.4 to 86.8%).

## 8. Findings

All timings in this section are on the 11 dev screenshots, on my laptop, and not official.

1. **The vision tower dominates**, not the decoder: 80.9% of generate time in the profile against 9.6% for the decoder layers (section 4). Phase 1 expected the decoding loop to dominate; the profile shows otherwise.
2. **A runtime change alone about halves the baseline caption stage with identical captions.** `omniparser_v2` 1,962 ms, `florence2_none` 1,023 ms (1.9x), and the image path alone is 1.6x in ONNX Runtime at equal threads.
3. **Pruning plus fine-tuning buys a further speedup at a measured agreement cost.** Against `none`: `light` about 1.3x faster for -17.0 points of label agreement on my split, `medium` 2.2x for -19.8, `heavy` 2.9x for -22.1. Over the baseline, `heavy` is 5.5x and `heavy_int8` 5.7x (caption stage only). The `light`, `medium` and `heavy` timings are from disturbed runs, so the speedups are probably a few percent too small.
4. **INT8 on Florence-2 costs almost no agreement after fine-tuning, and is not reliably faster on this CPU.** Agreement change -0.1 to -0.4 points at the three trained levels, -14.4 at `none`. Per screen the INT8 caption median is lower than FP32 at every level (12.0% at `none`, 4.0 to 6.9% at the three pruned levels, where it is inside the noise and the runs were disturbed unequally); at batch 128 it is slower at every level (section 5c). The solid benefit is size, 278.8 MB at `heavy`.
5. **The classifier is two orders of magnitude faster than the baseline in the caption stage** (10.4 ms against 1,962 ms, 189x; 34x faster than `heavy`) at 4.3 MB. This is the caption stage only: the whole parse takes 4,821 ms against 5,648 ms, because OCR is almost all of what is left. Its label agreement on my split (77.7%) is 0.2 points below `heavy`, 2.5 below `medium` and 5.3 below `light`; on the team test it is 58.9% against 59.3 for `heavy` and 70.5 for `light`. It outputs only label strings and `other`. Its label accuracy in the shared eval's icon task is 3.5% against 4.7% for the baseline, 1.2 points lower (230 against 311 correct icons of 6,631; section 5d).
6. **About 78% is close to the ceiling for this original captioner and label list at 64x64.** `resnet50` is 0.8 points better than `efficientnet_lite0` and the largest error group involves `other`.
7. **Web data did not measurably improve agreement on the team's clean test screenshots** (section 7b): -1.1 to +1.9 points on the 124, no consistent sign on web, even though web is now 24.9% of the training icons. The first version of this report said more varied training data was the likely fix for the generalization gap; this test did not support that.
8. **Generalization gap.** On screenshots the models never saw, every trained variant is 9 to 14 points below its number on my own split (124 clean team screenshots), and about 8 to 13 points below on the 11 dev screenshots. Domain shift is the likely cause, but adding web data did not close it. `heavy` falls to the classifier's level.
9. **The first numbers on the 26 OS-Atlas screenshots were inflated by training on them**: 89 to 94% then, 52.5 to 67.2% now that they are held out (section 7b).
10. **After the classifier, OCR limits the pipeline** (section 1): further speedup has to come from OCR.
11. **On the icon task of the shared eval the pruned Florence-2 levels are within 0.2 points of the baseline, and the classifier is 1.2 points lower** (section 5d): baseline 4.7% (0.047), `light` 4.7% (ties it at 311 icons), `medium` 4.5% (11 icons below), `heavy` 4.8% (6 above), classifier 3.5% (81 fewer icons). With one run each, I do not call the 6-icon and 11-icon differences significant. Only 36.6% of the 6,631 labeled elements are matched to any predicted box at IoU 0.5, so that is the ceiling for every pipeline, and the task measures the detector as much as the captioner. The values are low because the labels are accessible names and only the prediction side is mapped. The first version (3,888 labeled elements, 52.1% matched) had 7.3% for the baseline; the revised labels added names, so the percentages fell while the correct counts changed little.

## 9. Limitations and disclaimers

Please read these before quoting any number from my part. The same list, in the same order, is in the team notes.

1. **Label agreement is not accuracy.** Most numbers here are agreement with the original captioner (the baseline's output), not with true labels. If the original captioner is wrong, a variant that copies it scores well. No human checked its captions. The only number scored against true labels is label accuracy in the icon task of the shared eval (section 5d), which is low for every pipeline, the baseline included (3.5% to 4.8%; section 5d). The test labels themselves are "reviewed drafts" in SPEC's words.
2. **The label list is partly hand-edited.** Clusters come from an embedding model plus an overrides file I reviewed by hand (114 cluster edits, 45 of them drops to `other`, and 29 caption pins; reviewed again after the web data arrived). Another person would draw some boundaries differently, and several labels are near-synonyms (`next` and `forward`, `rectangle` and `square`). One label is named after a degenerate caption of the original captioner (`add new project project project`).
3. **About a quarter of icons are `other`.** Part of that is deliberate (junk captions are dropped), part is rare captions. The original captioner's `other` rate is 27.3% on my test split and 30.4% on the team test; the classifier says `other` 31.2% and 45.1% of the time. An agent gets no information from `other`. Agreement on `other` is easy to score and hard to interpret; the column "original captioner not `other`" in 5a removes it.
4. **The models are 9 to 14 points worse on screenshots unlike their training data.** On the 124 clean team test screenshots (never in my data), label agreement is 73.8% for `florence2_light`, 64.4% for `florence2_heavy` and 65.2% for `icon_classifier`, against 77.7 to 83.0% on my own held-out split; on all 150 screenshots it is 70.5%, 59.3% and 58.9% (`agreement_team_test_<variant>.json`). On the 11 dev screenshots (521 icons) the trained models lose 8 to 13 points against my split. Heavier pruning generalizes worse. Adding 11,431 web screenshots to the training data did not measurably raise these numbers (first models against retrained models on the same 124 screenshots: -1.1 to +1.9 points; on web no consistent sign). The retrained numbers for the 124 are derived from the all-150 and OS-Atlas files (section 7b). The headline numbers on my own split are an upper bound.
5. **The test set is not blind with respect to one design decision.** I decided to add web data because the test set is 63 percent web and because the first models scored 11 to 19 points lower on it than on my own split. No test image or test caption was trained on, and pages of the 59 test sites were filtered out of the web data by host name (none occurred). But the choice of what to add was informed by the test set, so the team-test numbers are not those of a fully blind test. They did not rise after the change (section 7b), so I see no sign that the decision inflated them, but the disclosure stands.
6. **The label list and the data changed between the two versions of the results, so before and after are not controlled.** The retrained models differ from the first ones in training data, label list (342 labels plus `other`, now 389 plus `other`), test split and held-out data all at once. Section 7b's comparison is for the same screenshots, not for the same labels.
7. **The icon task scores against accessible names, with IoU matching only.** The labeled names are accessible names, my label list is mapped on the prediction side only, and matching is IoU 0.5 with no contained or click variant, so the share of unmatched labeled icons bounds every pipeline (section 5d). Use it to compare pipelines, not as icon accuracy. "Labeled icons" there means any labeled element that carries a caption (6,631 after reviews 8 to 11; 3,888 before them).
8. **Boxes come from the baseline detector.** Icons were cropped by the baseline YOLO11-m and OCR merge, and my models were trained and measured on those boxes. I did not run any combined pipeline (my captioners with `yolo_prune` or `distilled_yolo`). Hunter's README reports the finalist's fidelity to the baseline detector as 0.878 (mAP@0.5 against the unpruned model's deployed boxes on 555 held-out screenshots; `experiments/YOLO-prune/README.md`), so its boxes differ somewhat from the ones my models saw. Rerunning agreement on the final detector's boxes is still open (section 10). If OCR changes, the crops change as well. The merged OCR split does not change the boxes this work trained on.
9. **Timings come from one shared laptop, partly measured while it was busy, and are not official.** Apple M5 Pro, 18 cores, 24 GB, CPU only, torch 2.15.0, ONNX Runtime 1.32.0, Python 3.12.16. Run-to-run noise is about 10%. Five of the eight retrained pipelines were timed with the unchanged detector stage slower than normal (304 to 315 ms against 272 to 286 ms), so their caption times are probably a few percent too slow; they are marked in section 5b, and every try is listed there. All timings use the 11 dev screenshots. Ratios should carry over to the reference machines (M2 Pro, GPU node) better than absolute milliseconds; neither is official until rerun there with the same `fastparse-eval` command. The baseline detector's milliseconds are not comparable with Hunter's (section 5b).
10. **INT8 on Florence-2 is not a speed result.** It halves the file size at almost no agreement cost after fine-tuning, but it is not reliably faster on an ARM CPU (faster per screen, by 12.0% at `none` and 4.0 to 6.9% at the pruned levels where it is inside the noise, and slower at batch 128; section 5c).
11. **CUDA paths exist but were never run.** The code is unit tested on CPU only.
12. **Fine-tuning was short.** Five epochs on 100,000 icons (`training/florence2_<level>_finetune.json`); validation exact match moved by 0.1 to 0.5 points in the last epoch, so longer training might close a little of the gap to the original captioner, not much.
13. **The plan changed from the proposal.** The proposal aimed pruning at the text decoder, and Phase 1 expected the decoding loop to dominate. After profiling, pruning was aimed at the vision tower, because that is where the time is (section 4).
14. **Data and model licenses.** The training icons come from five public datasets (OS-Atlas macOS screenshots, ServiceNow/ui-vision, macpaw-research/Screen2AX-Tree, Writer/omniact, and ScreenParse, CC-BY-4.0) and the original captioner is OmniParser's fine-tuned Florence-2. OS-Atlas Linux screenshots were indexed but are held out and not used for anything. Each source has its own license. The derived weights are for this course project; check those licenses before any other use. The datasets themselves are not in the repo or in the weights repo.
15. **Data and sets are small or partial.** 14,792 screenshots were indexed; web is one screenshot per website and 24.9% of used icons, and there are few Windows screenshots. 8 screenshots failed, 7 of them because of the baseline crash described in the team notes; the crash needs a decision from Ayman. The dev set is small (521 icons, 11 screenshots), and the fine-tune validation uses 2,000 val icons. Weights are not in git. They are in the team weights repo under `icon_captioner/`; `TEAM_WEIGHTS_REV` is `30f1694` (full: 30f1694777289e2e74f80a9c01361f59d7bfd8e0), the team repo's head on 2026-12-01, which also holds `distill/` and `yolo_prune/`. The `icon_captioner/` folder at that revision is identical to my upload `de93e1e8`: 50 files, 7.7 GB, verified file by file (see the team notes). The committed evidence is the JSON under `results/icon_captioner/`, including copies of the training outputs in `results/icon_captioner/training/`.
16. **How this was produced.** The code, experiments and report were written with heavy use of an AI coding assistant (Claude Code) under my direction. Tests and an independent automated review passed, but treat it like any unreviewed teammate code until someone on the team has read it.

## 10. Integration notes for the team

The message to each teammate, and the same disclaimers as in section 9, are in [`icon_captioner_team_notes.md`](icon_captioner_team_notes.md). In short:

- **Pipeline names:** `florence2_none`, `florence2_light`, `florence2_medium`, `florence2_heavy`, each with an `_int8` twin, plus `icon_classifier` and `icon_classifier_fp32`. The baseline stays `omniparser_v2`.
- **Captions are label strings.** `icon_classifier` returns one of the 389 labels or the literal `other`. Downstream code that expects a sentence should expect short phrases such as `close` or `more options`.
- **The detectors are on `main` now; I did not run a combined pipeline.** Hunter's `yolo_prune` and Landon's `distilled_yolo` are registered. My models were trained and measured on the baseline YOLO11-m's boxes (section 9, item 8). Composition is one line for Regan: any registered detector plus `IconClassifierCaptioner`, for example `Pipeline("name", det, EasyOCRFullScreen(device=device), IconClassifierCaptioner(paths.WEIGHTS / "icon_captioner" / "classifier", device=device, precision="int8"), device=device, merge_iou=0.7)`. What is still open: rerun agreement on the final detector's boxes, which needs their weights fetched and a detector option in `eval_agreement.py` (it parses with the baseline today).
- **The shared eval's icon task** runs for all my pipelines with `--label-map data/icon_labels/label_map.json`, and `python scripts/make_tables.py compare --split test results/**/*.json` picks the runs up for the paper's comparison table (section 5d). Only the prediction side is mapped, and the labeled names are accessible names, so near-synonyms count as errors for every pipeline. Request to Ayman and Regan: map the labeled names onto the label list too (a second map for the label side, or labels written with names from `data/icon_labels/labels.json`).
- **An agreement-with-reference task in the shared eval** would let the Florence-2 comparison run on the reference machines. Today the agreement numbers come from `experiments/icon_captioner/eval_agreement.py`.
- **CUDA:** the classifier needs `onnxruntime-gpu`; without it the pipeline raises an error instead of running on the CPU. The `_int8` Florence-2 pipelines run the FP16 PyTorch model on CUDA.

## 11. Contribution statement and paper summary

Paste-ready block for the team's paper (the paper is not in the repo).

**Contribution statement**

Alex built the whole icon captioner part: the icon dataset (public screenshots, baseline crops, captions from the original Florence-2 captioner), the fixed label list, the INT8 icon classifier, the pruned and quantized Florence-2 levels, the agreement and error analysis scripts, the tests, the leak check against the test set, and this report.
It uses Ayman's baseline pipeline, eval harness and official baseline run; Regan's 150 labeled test screenshots; and the ScreenParse dataset that Landon's distillation also uses.
Hunter's pruned detector and Landon's distilled detector are on `main`; I did not run any combined pipeline with them or with Ayman's new OCR split, and my models were trained and measured on the baseline detector's boxes.

**Paper summary**

The icon captioner replaces OmniParser's Florence-2 captioner with two cheaper options: pruned and INT8 Florence-2 levels, and a 64x64 INT8 classifier over 389 labels plus `other`, trained on 129,419 train icons captioned by the original captioner. On a laptop CPU the `heavy` level cuts the caption stage about 5.5x and the classifier 189x (10.4 ms per screen); the whole parse gets only about 1.2x faster, because OCR dominates. Label agreement with the original is 77.9 and 77.7 percent on our own split, but 59.3 and 58.9 percent on the team's 150 test screenshots. Label accuracy against the test labels is low for all of them, 3.5 to 4.8 percent, and only 36.6 percent of labeled elements are matched to any box. Web data did not measurably help.

| Pipeline | Agreement with original, my split (%) | Agreement with original, team test (%) | Label accuracy, shared eval icon task (%) | `label_accuracy`, shared eval (fraction) | Caption stage median (ms/screen) | Speedup, caption stage only | Total median (ms/screen) | Captioner only (MB) | All stages (MB) |
|-|-|-|-|-|-|-|-|-|-|
| `omniparser_v2` | 100.0 (reference) | 100.0 (reference) | 4.7 | 0.047 | 1,962 | 1.0x | 5,648 | 1,083.9 | 1,222.8 |
| `florence2_none` | 100.0 | 100.0 | -- | -- | 1,023 | 1.9x | 4,527 | 927.6 | 1,066.5 |
| `florence2_light` | 83.0 | 70.5 | 4.7 | 0.047 | 771† | 2.5x† | 4,395† | 957.0 | 1,095.9 |
| `florence2_heavy` | 77.9 | 59.3 | 4.8 | 0.048 | 356† | 5.5x† | 4,663† | 539.9 | 678.8 |
| `icon_classifier` | 77.7 | 58.9 | 3.5 | 0.035 | 10.4 | 189x | 4,821 | 4.3 | 143.2 |

Numbers from `agreement_<pipeline>.json` and `agreement_team_test_<pipeline>.json` (my split and team test; `<pipeline>` is the first column), and from the `speed/` files of section 5b (the 11 dev screenshots, CPU, 8 threads, not official: my laptop), all under `results/icon_captioner/`; the baseline row is the reference. "Captioner only" and "All stages" are `model_size_mb.captioner` and `model_size_mb.total` in the speed files (detector, OCR and captioner); `scripts/make_tables.py` prints the second one, rounded to whole MB. † marks a run whose detector stage was slower than normal. `--` means no run exists (`florence2_none` has captions identical to the baseline). The speedup is the caption stage only; the totals are dominated by OCR noise.

Caveats:

1. Agreement is with the original Florence-2 captioner, not with true labels; label accuracy in the icon task of the shared eval is the only number scored against true labels, and it is low for every pipeline (3.5 to 4.8 percent on the revised labels, with only 36.6 percent of labeled elements matched to any box).
2. Adding web data was decided after seeing how the first models did on the team test set; no test data was trained on, but the test set is not fully blind for that one decision.
3. Timings are from one shared laptop (Apple M5 Pro), partly taken while it was busy, and are not official.
