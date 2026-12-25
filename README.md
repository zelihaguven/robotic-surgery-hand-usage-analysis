# Robotic Surgery Hand Usage Analysis

**Deep Learning-Based Image Segmentation for Surgeon Hand Usage Analysis in Robotic Surgery**

Department of Computer Engineering, Faculty of Engineering, Bursa Uludağ University (2026–2027 Fall Semester, design project).

## Overview

Performance assessment in robotic surgery training relies largely on observation. Objective metrics come from the robot or the simulator itself, so nothing is measured in a dry-lab box. This project measures how much each hand moves **from video only**: SAM 2 segments and tracks the left and right instruments, and path length, left/right usage ratio and contact are computed from the masks. The path length is validated in absolute terms against the da Vinci SimNow 2 simulator, and the same pipeline is then run on dry-lab recordings.

```
Video ─► frame extraction (5 fps, UI cropped) ─► SAM 2.1 tracking ─► left / right masks
      ─► instrument tip per frame ─► path length, usage ratio, contact ─► comparison with SimNow 2
```

## Results

| Question | Result |
|---|---|
| Per-hand path length vs. SimNow 2 (3 participants, 6 hands) | MAE **0.085 m** (3.3 %); baseline without video 1.62 m |
| Usage ratio vs. SimNow 2 | MAE 1.57 percentage points; only slightly better than always guessing 50 % |
| Left/right assignment on 59 labelled SimNow 2 frames | 59/59 after manual correction, 42 % without any correction, 67 % with the automatic left/right rule |
| Effect of tracking errors if left uncorrected | path −13 to −44 %, usage ratio up to 7.8 points |
| Left/right assignment on 40 labelled dry-lab frames (4 Peg Transfer recordings, 15 min) | 40/40 after manual correction, 85.5 % without it |
| Usage ratio in the dry lab vs. a hand-tracking glove (4 recordings) | MAE **0.96 percentage points**; always guessing 50 % gives 4.64 |
| Mask quality in the dry lab | precision 0.92, tip error 1.9 % of image width; Dice 0.27 because SAM 2 mostly leaves out the shaft |
| Sensitivity to frame rate and smoothing | path MAE between 0.085 and 0.335 m; the reported setting is the best of those tried |

The pilot covers one exercise and three participants, and the tracking needs manual correction, so the results should not be generalised. In the dry lab the glove measures the surgeon's hand, not the instrument, so it checks the usage ratio but not the absolute path. Labels were drawn by an AI tool, not by independent human annotators.

## Repository

| Folder | Contents |
|---|---|
| [`endovis_on_calisma/`](endovis_on_calisma) | Preliminary study on EndoVis 2017: segmentation, identity assignment, metric errors |
| [`simsurgskill/`](simsurgskill) | Replication of one SimSurgSkill 2021 method |
| [`simnow_veri_hazirlama/`](simnow_veri_hazirlama) | Splits SimNow 2 recordings into exercises and reads score reports with OCR |
| [`simnow_pilot/`](simnow_pilot) | SimNow 2 pilot: segmentation, per-hand metrics, validation, labelled frames |
| [`drylab/`](drylab) | Dry-lab application: tracking, metrics, label validation, one-page feedback reports, comparison with the hand-tracking glove |
| [`matlab/`](matlab) | MATLAB scripts and figures used in the report |
| [`docs/`](docs) | Literature matrix (27 sources) and review protocol |
| [`sekiller/`](sekiller) | Editable diagrams (Visio, draw.io) and example images |

Each folder has its own README (in Turkish) that explains every file and the order in which to run them.

## How to run

The segmentation notebooks were written for Kaggle (GPU T4 × 2) and `endovis_on_calisma` for Google Colab. All notebooks are stored with their outputs, so the results can be read here without running anything. The first cell of every notebook lists the inputs it needs; the input is usually the output of the previous notebook. `requirements.txt` covers the scripts that run locally.

## Data

Source videos, raw glove recordings and participant records are **not** in this repository. They belong to the training centre and contain personal data. The repository only holds derived tables (participant codes such as `p1042`), instrument tip positions and the labelled frames, in which no person is visible.

## Author

**Zeliha Ilgın Güven**, Computer Engineering, Bursa Uludağ University

**Advisor:** Assoc. Prof. Dr. Murtaza Cicioğlu

AI assistance (Claude, Anthropic) was used for code, frame labelling and drafting; details are in the ethics statement of the final report.
