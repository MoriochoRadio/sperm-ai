<img src="docs/readme/banner_en.png" width="100%" alt="sperm-ai — AI-CASA sperm microscope video analysis. Solo research, April–May 2026, KKITS 2026 first-author paper, base of team project SEED. Detections 99.3% kept after video normalization, normal rate on real microscope video 0.5% to 16.3%, motility error 6.9%p">

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white) ![YOLO11](https://img.shields.io/badge/YOLO11-ByteTrack-111F68) ![Flask](https://img.shields.io/badge/Flask-web_demo-000000?logo=flask&logoColor=white) ![Paper](https://img.shields.io/badge/paper-KKITS_2026_first_author-555555)

[한국어](README.md) | **English**

</div>

> [!IMPORTANT]
> Solo personal research. This is not a medical diagnostic tool but an assistive analysis for reference before a hospital visit, trained and checked on public data only. The trained model files are not in this repository.

## At a glance

<table>
<tr><th width="130" align="left">Intent</th><td>Without dedicated equipment, analyze sperm motility and morphology from a single microscope video and explain the judgment and its basis against WHO criteria</td></tr>
<tr><th align="left">Period · Team</th><td>Apr – May 2026 · solo · the morphology research was presented as a paper at the KKITS conference in Jul 2026 (first author)</td></tr>
<tr><th align="left">Stack</th><td>Python · PyTorch · YOLO11 · ByteTrack · EfficientNet-B3 · scikit-learn · OpenCV · Flask</td></tr>
<tr><th align="left">My role</th><td><b>Everything (detection · tracking · motility · morphology · WHO interpretation · web demo), plus the domain-gap research on morphology and the paper</b></td></tr>
<tr><th align="left">Key results</th><td><b>99.3% of detections kept</b> after video normalization (adding color correction drops it to 71.4%)<br>Normal rate on real microscope video <b>0.5% → 16.3%</b> (into the WHO range of 4% or more)<br>Motility prediction error <b>6.9%p</b> — lower than a prior paper on the same public data (7.31%p)<br>Team project <a href="https://github.com/MoriochoRadio/seed-project">SEED</a> continued from this code</td></tr>
</table>

<p align="center">
<a href="#1-why-we-built-it">Why we built it</a> ·
<a href="#2-what-it-does">What it does</a> ·
<a href="#3-how-we-built-it">How we built it</a> ·
<a href="#4-results-and-limits">Results and limits</a> ·
<a href="#5-review">Review</a> ·
<a href="#code-and-running-it">Code and running it</a>
</p>

## 1. Why we built it

CASA, which measures sperm motility automatically, needs dedicated equipment and trained staff, and morphology is tested separately. Results are mostly numbers, so the person tested finds them hard to read.

| Problem | Today | This project |
|---|---|---|
| **Equipment** | Requires a dedicated CASA system | Analyzes a single ordinary microscope video |
| **Scope** | Mostly motility; morphology tested separately | Motility · movement patterns · morphology at once |
| **Reading&nbsp;results** | Numbers only, hard to interpret | Judgment and reasons in sentences per WHO criteria, with lay and expert views |

## 2. What it does

After a video is uploaded, it first checks the video quality (grades S – F; F is rejected) and unifies the specs, then finds and follows sperm, analyzes motility and morphology, and produces a judgment report.

<img src="docs/readme/screens_en.png" width="100%" alt="Web demo screens (Korean UI). Left: the first screen (AI analyzes sperm microscope video automatically) and the analysis steps (detection, tracking, motility, morphology, report). Right: the analysis-in-progress screen with progress bar and five steps">

The report contains the overall judgment (normal · some caution · see a specialist · retest needed), three motility groups with a WHO check, 7 movement-pattern metrics (VCL · VSL, etc.), abnormality rates for 4 parts of the sperm, and the limits of each model.

| User | What they can do |
|---|---|
| **Someone checking before a hospital visit** | See the judgment and reasons in plain words in the lay view |
| **Lab · research staff** | See motility figures and movement-pattern metrics in the expert view |

## 3. How we built it

```mermaid
flowchart LR
    U[Upload video] --> Q[Quality check · spec unification<br/>grades S – F]
    Q --> D[Sperm detection<br/>YOLO11]
    D --> T[Sperm tracking<br/>ByteTrack]
    T --> M1[Motility prediction<br/>Ridge + RF]
    T --> K[7 movement metrics<br/>VCL · VSL, etc.]
    D --> M2[Morphology classification<br/>EfficientNet-B3 + quality augmentation]
    M1 --> W[WHO 6th ed. interpretation<br/>judgment · reasons · confidence]
    K --> W
    M2 --> W
    W --> R[Web report<br/>lay · expert views]
    classDef mine fill:#FFFFFF,stroke:#C8322B,stroke-width:3px,color:#C8322B
    classDef plain fill:#FFFFFF,stroke:#9AA0A8,stroke-width:1px,color:#2B3038
    class Q,M2 mine
    class U,D,T,M1,K,W,R plain
```

<p align="center"><sub>I built every step alone; the thick red borders mark the two parts written up in the paper</sub></p>

### What I did

- **Trained three models**: sperm detection (VISEM-Tracking, 20 participants), motility prediction (VISEM, 85 participants' videos and motility records), morphology classification (MHSMA, 1,540 images)
- **Connected the analysis**: computed movement metrics from detection and tracking, and combined the three models' results against WHO 6th edition criteria into a judgment with reasons
- **Web demo**: Flask upload validation, background analysis jobs, a status API and the report screen

<img src="docs/readme/paper_en.png" width="100%" alt="Paper results. Left: detections kept after normalization — spec only 99.3%, adding grayscale 85.1%, adding CLAHE contrast 71.4%. Right: still-photo test AUC and real-video normal rate per morphology model — v1 0.752 and 0.5%, v2 0.800 and 0.5%, v3 (adopted) 0.727 and 16.3%, v4 0.714 and 18.2%, with a WHO 4% line">

<table>
<tr><th width="90" align="left">Situation</th><td>The morphology model that scored best on still training photos (MHSMA, AUC 0.800) judged only <b>0.5%</b> of sperm normal on real microscope video (VISEM), calling almost all of them abnormal (the WHO threshold is 4% or more).</td></tr>
<tr><th align="left">Action</th><td>① I unified only the video resolution, frame rate and length, leaving colors untouched, because color correction made the video differ from what the detector learned and cut detections.<br>② I retrained after making the training photos look like real video (blur, noise, low resolution, etc.). I compared five methods; one reached 28.4% but made analysis 11 times slower, so I did not choose it.</td></tr>
<tr><th align="left">Result</th><td><b>99.3% of detections kept</b> and a normal rate of <b>16.3%</b> (about 32×), with no added analysis time. I presented this as a first-author paper at the KKITS 2026 conference.</td></tr>
</table>

## 4. Results and limits

| Item | Result |
|---|---|
| Motility | Prediction error (MAE) **6.9%p**, 5-fold cross-validation — lower than a prior paper on the same public data (VISEM), 7.31%p |
| Morphology | Still-photo test AUC 0.727 · normal rate on real video **0.5% → 16.3%** |
| Video&nbsp;normalization | **99.3% of detections kept** (71.4% with CLAHE added, 85.1% with grayscale) |
| Sperm detection | YOLO11 mAP@50 0.677 |

> [!WARNING]
> **Limits** — 16.3% is not an accuracy measured against ground-truth labels; it means a value that was unrealistic under WHO criteria moved into a realistic range. It was checked only on public data (VISEM), not on other microscopes or hospital videos. Videos with very few sperm (under 10) give low-confidence results.

## 5. Review

The model with the best test score can be the most wrong on real video, so I learned that **a model must be checked on the data it will actually be used on**. This code became the starting point of the team project SEED, where the team split it into stages and refined it.

**If I did it again**, I would first gather videos and expert judgments from several hospitals to check whether the normal rate is actually right.

## Code and running it

| Location | Contents |
|---|---|
| [`src/`](src/) | Detection · tracking · motility · morphology · WHO interpretation · quality check · normalization, and the full flow (`pipeline.py`) |
| [`webapp/`](webapp/) · [`app.py`](app.py) | Flask web demo (upload · analysis jobs · status · report) |
| [`notebooks/`](notebooks/) | Experiment notebooks from data preparation to model training (01 – 16) |
| [`docs/`](docs/) | Design · performance · user guide · admin guide · screen flows |

```bash
pip install -r requirements.txt   # install PyTorch separately for your CUDA version
python app.py                     # http://localhost:5000
```

The trained model files (`models/`) are not in this repository, so analysis cannot be run right after cloning.

## More

| Document | Contents |
|---|---|
| [Full&nbsp;project&nbsp;notes](docs/project-notes.en.md) | The entire previous README (architecture diagram · report example · development phases · references) |
| [Design](docs/architecture.md) · [Performance](docs/performance.md) | System structure and per-model performance |
| [User&nbsp;guide](docs/USER_GUIDE.md) · [Admin&nbsp;guide](docs/ADMIN_GUIDE.md) · [Screen&nbsp;flows](docs/SCENARIOS.md) | How to use and operate it |
| [SEED](https://github.com/MoriochoRadio/seed-project) | The 5-person team project that continued from this code |

<sub>Paper: Taekyoung Kim, Yong-Do Her, "Practical Domain Adaptation for Computer-Aided Sperm Analysis: Quality-Aware Video Normalization and Augmentation-Based Morphology Classification," KKITS 2026, Vol. 20, No. 1<br>Data: VISEM · VISEM-Tracking (Thambawita et al., 2023), MHSMA (Javadi & Mirroshandel, 2019) · Criteria: WHO laboratory manual, 6th edition (2021) · MIT License</sub>
