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
**Status:** Open. Waiting on your answer.
**Options:** Android phone (Kotlin + LiteRT, matches mobile/edge app roles) or Raspberry Pi 5 (Python + ONNX Runtime/LiteRT, closer to a drone companion computer). Phases 1–3 do not depend on this choice; Phase 4 does.
