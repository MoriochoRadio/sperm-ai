<img src="docs/readme/banner.png" width="100%" alt="sperm-ai — AI-CASA 정자 현미경 영상 종합 분석. 1인 개인 연구, 2026년 4~5월, KKITS 2026 제1저자 논문, 팀 프로젝트 SEED의 바탕. 영상 정규화 뒤 검출 99.3% 유지, 실제 현미경 영상 정상 판정 0.5%에서 16.3%로, 운동성 오차 6.9%p">

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white) ![YOLO11](https://img.shields.io/badge/YOLO11-ByteTrack-111F68) ![Flask](https://img.shields.io/badge/Flask-웹_데모-000000?logo=flask&logoColor=white) ![Paper](https://img.shields.io/badge/논문-KKITS_2026_제1저자-555555)

**한국어** | [English](README.en.md)

</div>

> [!IMPORTANT]
> 혼자 진행한 개인 연구입니다. 의학적 진단 도구가 아니라 병원에 가기 전 참고용 보조 분석이며, 공개 데이터로만 학습하고 확인했습니다. 학습한 모델 파일은 저장소에 없습니다.

## 한눈에 보기

<table>
<tr><th width="130" align="left">기획 의도</th><td>전용 장비 없이 현미경 영상 하나로 정자의 운동성 · 형태를 분석하고, WHO 기준에 따라 판정 근거와 함께 설명해 주자</td></tr>
<tr><th align="left">기간 · 인원</th><td>2026.04 ~ 05 · 1인 · 형태 분석 연구는 2026.07 KKITS 학술대회 논문으로 발표 (제1저자)</td></tr>
<tr><th align="left">기술</th><td>Python · PyTorch · YOLO11 · ByteTrack · EfficientNet-B3 · scikit-learn · OpenCV · Flask</td></tr>
<tr><th align="left">내 역할</th><td><b>전체 (탐지 · 추적 · 운동성 · 형태 · WHO 해석 · 웹 데모), 형태 분석의 도메인 차이 연구와 논문</b></td></tr>
<tr><th align="left">주요 결과</th><td>영상 정규화 뒤 검출 <b>99.3% 유지</b> (색 보정을 더하면 71.4%로 떨어짐)<br>실제 현미경 영상의 정상 판정 비율 <b>0.5% → 16.3%</b> (WHO 기준 4% 이상 범위로)<br>운동성 예측 오차 <b>6.9%p</b> — 같은 공개 데이터를 쓴 기존 논문(7.31%p)보다 낮음<br>이 코드를 바탕으로 팀 프로젝트 <a href="https://github.com/MoriochoRadio/seed-project">SEED</a>를 이어 감</td></tr>
</table>

<p align="center">
<a href="#1-왜-만들었나">왜 만들었나</a> ·
<a href="#2-무엇을-하나">무엇을 하나</a> ·
<a href="#3-어떻게-만들었나">어떻게 만들었나</a> ·
<a href="#4-결과와-한계">결과와 한계</a> ·
<a href="#5-리뷰">리뷰</a> ·
<a href="#코드와-실행">코드와 실행</a>
</p>

## 1. 왜 만들었나

정자 검사에서 운동성을 자동으로 재는 CASA는 전용 장비와 검사 인력이 필요하고, 형태는 따로 검사합니다. 결과도 수치 위주라 검사를 받은 사람이 읽기 어렵습니다.

| 문제 | 지금은 | 이 프로젝트는 |
|---|---|---|
| **장비** | 전용 CASA 장비가 있어야 함 | 일반 현미경 영상 하나로 분석 |
| **분석&nbsp;항목** | 운동성 위주, 형태는 따로 검사 | 운동성 · 운동 패턴 · 형태를 한 번에 |
| **결과&nbsp;읽기** | 수치만 있어 해석이 어려움 | WHO 기준에 따른 판정과 근거를 문장으로, 일반인용 · 전문가용 전환 |

## 2. 무엇을 하나

영상을 올리면 먼저 화질을 검사해(S ~ F 등급, F는 분석 거부) 사양을 맞춘 뒤, 정자를 찾아 따라가며 운동성과 형태를 분석하고 판정 보고서를 만듭니다.

<img src="docs/readme/screens.png" width="100%" alt="웹 데모 화면. 왼쪽은 첫 화면(정자 현미경 영상을 AI가 자동으로 분석합니다)과 분석 단계(정자 탐지, 정자 추적, 운동성 분석, 형태 분석, 보고서). 오른쪽은 분석 진행 화면(진행률과 다섯 단계)">

보고서에는 종합 판정(정상 · 일부 주의 · 전문의 상담 권고 · 재검사 필요), 운동성 세 구분 비율과 WHO 기준 검토, 운동 패턴 지표 7개(VCL · VSL 등), 형태 4부위 이상 비율, 각 모델의 한계가 들어갑니다.

| 쓰는 사람 | 할 수 있는 일 |
|---|---|
| **병원에 가기 전 참고하려는 사람** | 일반인용 화면에서 쉬운 말로 된 판정과 근거를 봄 |
| **검사 · 연구 담당** | 전문가용 화면에서 운동성 수치와 운동 패턴 지표를 봄 |

## 3. 어떻게 만들었나

```mermaid
flowchart LR
    U[영상 올리기] --> Q[화질 검사 · 사양 통일<br/>S ~ F 등급]
    Q --> D[정자 탐지<br/>YOLO11]
    D --> T[정자 추적<br/>ByteTrack]
    T --> M1[운동성 예측<br/>Ridge + RF]
    T --> K[운동 패턴 지표 7개<br/>VCL · VSL 등]
    D --> M2[형태 분류<br/>EfficientNet-B3 + 화질 증강]
    M1 --> W[WHO 6판 기준 해석<br/>판정 · 근거 · 신뢰도]
    K --> W
    M2 --> W
    W --> R[웹 보고서<br/>일반인용 · 전문가용]
    classDef mine fill:#FFFFFF,stroke:#C8322B,stroke-width:3px,color:#C8322B
    classDef plain fill:#FFFFFF,stroke:#9AA0A8,stroke-width:1px,color:#2B3038
    class Q,M2 mine
    class U,D,T,M1,K,W,R plain
```

<p align="center"><sub>모든 단계를 혼자 만들었고, 빨간 굵은 테두리는 논문으로 정리한 두 부분입니다</sub></p>

### 내가 한 일

- **모델 세 가지 학습**: 정자 탐지(VISEM-Tracking 20명), 운동성 예측(VISEM 85명 영상 · 운동성 기록), 형태 분류(MHSMA 1,540장)
- **분석 흐름 연결**: 탐지 · 추적 결과로 운동 패턴 지표를 계산하고, 세 모델의 결과를 WHO 6판 기준으로 묶어 판정과 근거를 만듦
- **웹 데모**: Flask로 영상 업로드 검증, 백그라운드 분석 작업, 진행 상태 조회 API, 결과 보고서 화면

<img src="docs/readme/paper.png" width="100%" alt="논문 결과. 왼쪽: 정규화 뒤 남은 검출 수는 사양 통일만 99.3%, 그레이스케일 추가 85.1%, CLAHE 대비 보정 추가 71.4%. 오른쪽: 형태 모델별 학습 사진 시험 AUC와 실제 영상 정상 판정 비율. v1 0.752와 0.5%, v2 0.800과 0.5%, v3(채택) 0.727과 16.3%, v4 0.714와 18.2%, WHO 기준선 4%">

<table>
<tr><th width="70" align="left">상황</th><td>학습용 사진(MHSMA) 시험에서 AUC 0.800으로 가장 좋던 형태 모델이 실제 현미경 영상(VISEM)에서는 정상 판정 비율 <b>0.5%</b>로, 거의 모든 정자를 비정상으로 봤습니다(WHO 기준은 4% 이상).</td></tr>
<tr><th align="left">한 일</th><td>① 영상은 해상도 · 프레임 · 길이만 맞추고 화면 색은 건드리지 않았습니다. 색을 보정하면 탐지 모델이 배운 화면과 달라져 검출이 줄었기 때문입니다.<br>② 학습 사진을 실제 영상 화질처럼(흐림 · 잡음 · 낮은 해상도 등) 바꿔 다시 학습했습니다. 다섯 가지 방법을 견줬고, 28.4%가 나온 방법은 분석이 11배 느려져 고르지 않았습니다.</td></tr>
<tr><th align="left">결과</th><td>검출 <b>99.3% 유지</b>, 정상 판정 비율 <b>16.3%</b>(약 32배)로 분석 시간은 늘지 않았습니다. 이 과정을 KKITS 2026 학술대회에서 제1저자 논문으로 발표했습니다.</td></tr>
</table>

## 4. 결과와 한계

| 항목 | 결과 |
|---|---|
| 운동성 | 예측 오차(MAE) **6.9%p**, 5-Fold 교차검증 — 같은 공개 데이터(VISEM)를 쓴 기존 논문 7.31%p보다 낮음 |
| 형태 | 학습 사진 시험 AUC 0.727 · 실제 영상 정상 판정 비율 **0.5% → 16.3%** |
| 영상&nbsp;정규화 | 검출 **99.3% 유지** (CLAHE를 더하면 71.4%, 그레이스케일은 85.1%) |
| 정자 탐지 | YOLO11 mAP@50 0.677 |

> [!WARNING]
> **한계** — 16.3%는 정답 라벨로 잰 정확도가 아니라, WHO 기준에 비춰 비현실적이던 값이 현실 범위로 들어왔다는 뜻입니다. 공개 데이터(VISEM)로만 확인했고, 다른 현미경이나 병원 영상은 검증하지 않았습니다. 정자가 아주 적은 영상(10개 미만)은 분석 신뢰도가 낮습니다.

## 5. 리뷰

시험 점수가 가장 높은 모델이 실제 영상에서는 가장 틀릴 수 있어서, **모델은 실제로 쓰일 데이터로 확인해야 한다**는 것을 배웠습니다. 이 코드는 팀 프로젝트 SEED의 출발점이 되어, 팀이 단계별로 나눠 다시 다듬었습니다.

**다시 한다면** 여러 병원의 영상과 전문가 판정을 구해, 정상 판정 비율이 실제로 맞는지부터 확인하겠습니다.

## 코드와 실행

| 위치 | 내용 |
|---|---|
| [`src/`](src/) | 탐지 · 추적 · 운동성 · 형태 · WHO 해석 · 화질 검사 · 정규화, 전체 흐름(`pipeline.py`) |
| [`webapp/`](webapp/) · [`app.py`](app.py) | Flask 웹 데모 (업로드 · 분석 작업 · 상태 조회 · 보고서) |
| [`notebooks/`](notebooks/) | 데이터 준비부터 모델 학습까지 실험 기록 (01 ~ 16) |
| [`docs/`](docs/) | 설계 · 성능 · 사용자 안내 · 운영 안내 · 화면 흐름 |

```bash
pip install -r requirements.txt   # PyTorch는 CUDA 버전에 맞게 따로 설치
python app.py                     # http://localhost:5000
```

학습한 모델 파일(`models/`)은 저장소에 없어, 받아서 바로 분석을 돌릴 수는 없습니다.

## 더 보기

| 문서 | 내용 |
|---|---|
| [프로젝트 기록 전체](docs/프로젝트_기록.md) | 이전 README 전체 (구조 그림 · 보고서 예시 · 개발 단계 · 참고 문헌) |
| [설계](docs/architecture.md) · [성능](docs/performance.md) | 시스템 구조와 모델별 성능 |
| [사용자 안내](docs/USER_GUIDE.md) · [운영 안내](docs/ADMIN_GUIDE.md) · [화면 흐름](docs/SCENARIOS.md) | 쓰는 법과 운영 방법 |
| [SEED](https://github.com/MoriochoRadio/seed-project) | 이 코드를 바탕으로 이어 간 5인 팀 프로젝트 |

<sub>논문: 김태경, 허용도, 「컴퓨터 보조 정자 분석을 위한 실용적 도메인 적응: 품질 인식 영상 정규화 및 증강 기반 형태 분류」, KKITS 2026, Vol. 20, No. 1<br>데이터: VISEM · VISEM-Tracking (Thambawita 외, 2023), MHSMA (Javadi & Mirroshandel, 2019) · 기준: WHO 정액 검사 매뉴얼 6판 (2021) · MIT License</sub>
