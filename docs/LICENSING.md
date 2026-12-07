# Licensing and usage terms

Checked on 2026-12-07 from the primary sources linked below. Where a source says nothing, this file says "not stated" rather than guessing. Re-check before any commercial use: terms can change.

## 1. Dataset: VisDrone2019-DET

| Item | Finding | Source |
|---|---|---|
| License file | None. The dataset repo contains only a README; the DET toolkit repo has no LICENSE file either. | [VisDrone-Dataset](https://github.com/VisDrone/VisDrone-Dataset), [DET toolkit](https://github.com/VisDrone/VisDrone2018-DET-toolkit) |
| Terms of use for the data | Not stated in either README. Download is obtained by registering at aiskyeye.com, per the toolkit README. | toolkit README |
| Research-only clause | Stated for the **toolkit code** ("for research purpose only"). Not stated explicitly for the images. | toolkit README |
| Collector | AISKYEYE team, Lab of Machine Learning and Data Mining, Tianjin University, China. No copyright line. | dataset README |
| Citation | Zhu et al., "Detection and Tracking Meet Drones Challenge", IEEE TPAMI 44(11), 2021. The toolkit also asks to cite "Vision Meets Drones: A Challenge" (arXiv:1804.07437). | both READMEs |
| Test splits | test-dev has public ground truth and may be used for papers; test-challenge annotations are not released. | dataset README |

**Splits stated in the toolkit README (images):** train 6,471 · val 548 · test-challenge 1,580. The test-dev image count is not stated there; it will be counted from the downloaded files in Phase 1.

**Categories (toolkit):** ignored regions (0), pedestrian (1), people (2), bicycle (3), car (4), van (5), truck (6), tricycle (7), awning-tricycle (8), bus (9), motor (10), others (11). Boxes in ignored regions or labelled "others" are not considered in evaluation.

**Annotation line:** `bbox_left, bbox_top, bbox_width, bbox_height, score, object_category, truncation, occlusion`. In ground truth, `score` 1/0 marks whether the box counts in evaluation.

### How this project handles it (conservative reading)
- Absence of a license is **not** permission. We treat the data as **research / non-commercial use only**.
- The repo **never redistributes** images or annotations. Scripts download from the official links; users register themselves.
- Fine-tuned weights are derived from the data. Their redistribution status is unclear, so they are **not published by default** (see DECISIONS.md D-004).
- Every results table cites the dataset papers.

## 2. Software

| Component | Code license | Weights | Implication for this repo | Source |
|---|---|---|---|---|
| Ultralytics (YOLO26 / YOLO11 / YOLOv8) | AGPL-3.0 | Ultralytics states trained and fine-tuned models fall under AGPL-3.0 by default | A public repo using it must be AGPL-compatible. Closed-source or commercial deployment needs an Ultralytics Enterprise License. | [repo](https://github.com/ultralytics/ultralytics), [license page](https://www.ultralytics.com/license) |
| YOLOX (incl. YOLOX-Nano) | Apache-2.0 | No separate weights license found | Permissive; the commercial-friendly fallback. | [repo](https://github.com/Megvii-BaseDetection/YOLOX) |
| RF-DETR | Apache-2.0 | Nano and Small: Apache-2.0. Atto/Femto/Pico, XL, 2XL: Roboflow PML 1.0 | Nano/Small usable permissively; smallest sizes are not. | [repo](https://github.com/roboflow/rf-detr) |
| RT-DETR | Apache-2.0 | No separate weights license found | Smallest variant is R18; no nano size. | [repo](https://github.com/lyuwenyu/RT-DETR) |
| MMDetection (RTMDet) | Apache-2.0 | RTMDet weights license not checked | Permissive, heavier framework. | [repo](https://github.com/open-mmlab/mmdetection) |
| SAHI (sliced inference) | MIT | n/a | No constraint. | [repo](https://github.com/obss/sahi) |
| ByteTrack | MIT | No separate weights license found | No constraint; upstream code it borrows from was not checked. | [repo](https://github.com/ifzhang/ByteTrack) |
