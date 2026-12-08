# Decisions

Each entry: the context, what was chosen, what was rejected, and the trade-off in one or two sentences I could say in an interview. Status is **Proposed** until approved, then **Accepted**.

---

## D-001 · Problem framing: civil UAV perception
**Status:** Accepted (2026-12-07)
**Context:** Aerial imagery from small drones for search and rescue, traffic monitoring and agriculture. The hard part is not the detector, it is the image: objects are tiny, dense and seen from above, and the compute sits on a battery-powered device.
**Decision:** Frame the project as "real-time small-object detection under an edge budget". Every experiment reports accuracy *and* cost (latency, size, memory).
**Why:** Edge roles hire for the trade-off, not for a leaderboard number. An mAP without a latency next to it says nothing about whether it ships.

## D-002 · Dataset: VisDrone2019-DET
**Status:** Accepted (2026-12-07)
**Context:** Need a public, well-known aerial benchmark with official splits so results are comparable.
**Decision:** VisDrone2019-DET. Train on train, report on the official **val** split (548 images per the toolkit README). test-dev is reported only once, at the end, to avoid tuning on it. test-challenge has no public labels and is not used.
**Rejected:** UAVDT (fewer classes, vehicles only), DOTA (satellite/aerial, oriented boxes; different problem), xView (satellite, heavier licensing).
**Trade-off:** VisDrone has no explicit license (see docs/LICENSING.md). I accept that for a non-commercial portfolio project, and I mitigate it by never redistributing data and not publishing weights by default.

## D-003 · Detector family: Ultralytics YOLO, nano size
**Status:** Accepted (2026-12-07)
**Context:** One person, free GPUs, a few hours a week. The path from training to ONNX, TFLite FP16/INT8 and Android/Pi has to be short, or the edge phases never happen.
**Decision:** Ultralytics YOLO nano, using the newest detect family available at the start of Phase 1 (today the README lists YOLO26 as current). The exact version is pinned in Phase 1 and recorded here.
**Rejected / fallbacks:**
- **YOLOX-Nano (Apache-2.0):** permissive and well understood, but the export-to-TFLite-INT8 path is manual and the repo is less actively maintained. This is the fallback if a commercial-friendly license matters.
- **RF-DETR Nano (Apache-2.0):** strong accuracy story, but transformer models are harder to quantize to INT8 and to run fast on a phone CPU or Pi. Good candidate for a later comparison, not the baseline.
- **RT-DETR:** no nano size; too heavy for the target budget.
- **MMDetection RTMDet:** permissive, but a much heavier framework for one person on Colab.
**Trade-off:** Ultralytics is AGPL-3.0, and Ultralytics states that models trained with it are AGPL too. For a public, open-source portfolio this costs nothing. For a company product it would mean open-sourcing the service or buying an Enterprise license. I am choosing iteration speed now and documenting that YOLOX is the swap if licensing changes. Keeping the data, evaluation and benchmarking code framework-agnostic makes that swap cheap.

## D-004 · Repository license and what gets published
**Status:** Accepted (2026-12-07)
**Decision:** License the repo **AGPL-3.0** (compatible with D-003). Publish code, configs, metrics and plots. Do **not** publish dataset files. Do **not** publish fine-tuned weights by default; the release decision is revisited after Phase 3.
**Trade-off:** Without weights, a reviewer cannot run the demo without training. I accept that because the data terms do not clearly allow redistribution of derived models. The reproduce scripts and a fixed seed are how reviewers check the numbers instead.

## D-005 · Metrics and honesty rules
**Status:** Accepted (2026-12-07)
**Decision:** mAP50 and mAP50-95 (COCO-style), per-class AP, plus AP split by object size. Latency is median and p90 over N runs after warm-up, with device, threads, input size and runtime version stated next to every number. No number appears in the README unless a script in the repo produced it, and the script path is linked.
**Why:** VisDrone's own evaluation (MATLAB toolkit) and Ultralytics' COCO-style evaluator do not give identical numbers. I report the Ultralytics evaluator consistently and say so, rather than mixing sources.

## D-006 · Class handling
**Status:** Accepted (2026-12-07)
**Decision:** Train on the 10 evaluated classes (1–10). Drop "ignored regions" (0) and "others" (11), and drop boxes whose ground-truth `score` is 0.
**Trade-off:** Dropping ignored regions means a correct detection inside one can count as a false positive in our evaluator, while the official toolkit would ignore it. Masking those regions in the image is a possible later fix; the effect is noted rather than hidden.

## D-007 · Target hardware
**Status:** Accepted (2026-12-07)
**Options considered:** Android phone (Kotlin + LiteRT, matches mobile/edge app roles) or Raspberry Pi 5 (Python + ONNX Runtime/LiteRT, closer to a drone companion computer).
**Decision:** Raspberry Pi 5, benchmarked on its CPU (an accelerator add-on is out of scope unless one becomes available), running a Python script with ONNX Runtime and LiteRT.
**Why:** A Pi-class board is what a small civil drone would realistically carry as a companion computer, so its latency is the number that matters for the use case. Python on the Pi also reuses the evaluation code from Phases 1–3, so the device benchmark measures the same model the same way.
**Trade-off:** I give up the Android/Kotlin app story that mobile-focused roles look for. A Pi CPU is also slower than a recent phone's NPU, which pushes the project harder toward small inputs and INT8; that pressure is the point of the edge budget. The Pi's RAM size and cooling get recorded next to every benchmark, because both change the numbers.

## D-008 · Training compute: Kaggle free GPU
**Status:** Accepted (2026-12-07)
**Decision:** Train on Kaggle notebooks. Notebooks are thin launchers that call the repo's scripts; checkpoints are saved to the notebook output so a run can resume across sessions.
**Trade-off:** A free quota limits how many configurations I can train, so Phase 2 compares inference-time options (input size, tiling) on one trained model where possible, instead of training a model per option. The GPU type and the run time are logged with every training run so the numbers can be reproduced.

## D-009 · Phase 1 data pipeline and baseline setup
**Status:** Proposed (Phase 1)
**Decisions:**
- **Labels next to images, no copies.** The converter writes `labels/` beside each split's `images/`, which is the layout Ultralytics expects. The disk usage of the image set does not double on Kaggle's limited working disk.
- **Clip, then filter.** Boxes are clipped to the image; a box with no area left is dropped and counted as `outside_image`. Every drop reason is counted, so the conversion is auditable rather than silent.
- **Empty label files are kept.** An image whose boxes were all filtered becomes a background image instead of disappearing from the split.
- **Object size measured twice.** Statistics report COCO size buckets on the original pixels *and* after the resize to the 640 input. The second view is the one that predicts detector difficulty, and it motivates Phase 2.
- **Baseline config:** YOLO26 nano, 640 input, Ultralytics default augmentations, fixed seed with deterministic mode. 100 epochs, batch 16 and patience 20 are starting choices, not tuned values; they get revisited once the first run measures time per epoch.
- **Pinned versions:** Ultralytics 8.4.230 (latest on PyPI on 2026-12-07). torch is not pinned for Kaggle so it stays matched to the preinstalled CUDA build; its version is logged with every run instead.
**Trade-off:** Defaults first, tuning later. A baseline with stock hyperparameters is a fair reference point for Phase 2's comparisons; tuning it first would mix two effects.

## D-010 · Detection cap per image (max_det)
**Status:** Proposed (Phase 1)
**Evidence:** The first Kaggle training log (2026-12-07) warned that VisDrone images contain up to 902 objects in train and 317 in val, while Ultralytics keeps at most 300 detections per image by default. A cap below the number of objects in an image makes some recall impossible, so it lowers mAP for a reason that has nothing to do with the model.
**Decision:** Evaluate with `max_det=1000`, which is above the largest count in either split, and record it in every metrics file. Validation during training uses the same value from the next run on.
**Known gap:** The first baseline run validated during training with the default 300, so its choice of `best.pt` was made under the lower cap. Its final numbers are still computed with 1000 by `scripts/evaluate.py`. I judged retraining only for checkpoint selection not worth the quota, and I state the gap instead.
**Edge trade-off:** More kept boxes means more work in non-maximum suppression and post-processing on the device. Phase 4 measures that cost on the Pi rather than assuming it is negligible.

## D-011 · Dataset download source and integrity check
**Status:** Proposed (Phase 1)
**Context:** On 2026-12-07 the official Google Drive link refused the train split ("Too many users have viewed or downloaded this file recently"; Drive says this can last up to 24 hours). A training run cannot depend on a link that fails like that.
**Decision:** Try the official Google Drive link first, then fall back to the copy Ultralytics hosts in its GitHub `assets` release (the copy its own VisDrone config downloads). Record which source each split came from in `download_manifest.json`, which is saved with the results.
**Integrity:** A mirror is only acceptable if it is the same data. Two checks:
1. Byte size: the mirror's val zip is 81,638,851 bytes, the same 81.6 MB gdown reported for the official file in run 1; the train sizes also agree at 1.55 GB.
2. Content: `convert_visdrone.py --expect configs/expected_counts.json` compares image and box counts per drop reason with the counts from the official copy (run 1) and stops the pipeline on any difference. The mirror's val split matched exactly when tested locally: 548 images, 38,759 boxes kept, 1,378 ignored-region and 32 "others" boxes.
**Trade-off:** The mirror is a third-party copy, so it adds a dependency on Ultralytics keeping that release up. The counts check turns a silent risk (different data) into a loud failure, and the official link stays the first choice.
