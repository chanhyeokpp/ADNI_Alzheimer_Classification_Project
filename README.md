# ADNI Baseline MRI Progression Prediction

ADNI baseline T1 MRI를 이용해, **baseline 시점에 MCI(경도인지장애) 상태인 환자가
이후 알츠하이머로 진행할지 여부를 예측**하는 프로젝트입니다.

- **sMCI** (Stable MCI) : 증상 유지
- **pMCI** (Progressive MCI) : 알츠하이머로 진행

> 현재 진단(CN/MCI/AD) 분류가 아니라 **미래 진행 예측(progression prediction)** 과제입니다.
> Follow-up MRI는 입력으로 사용하지 않으며, baseline MRI만 사용합니다.

---

## 결과 (Patient-level)

| Model | Accuracy | ROC-AUC | F1 |
|---|---|---|---|
| MRI only (2D CNN) | 0.583 | 0.600 | 0.737 |
| Clinical only (MLP) | 0.708 | 0.750 | 0.759 |
| MRI + Clinical | 0.667 | 0.657 | 0.733 |

→ MRI 단독으로는 진행 예측에 한계가 있으며, 인지기능 점수(Clinical)가
   더 강한 예측 신호임을 실험으로 확인.

---

## 데이터셋

- 출처: ADNI1, baseline T1 MRI
- 구성: pMCI 93 / sMCI 67 (total 160)
- 라벨링: DXSUM 진단 타임라인 기반으로 sMCI/pMCI 직접 분류
- **patient-level split** 적용 (같은 환자가 train/val/test에 섞이지 않음)

> ADNI 데이터 사용 정책상 원본 MRI 및 파생 데이터는 저장소에 포함하지 않습니다.

---

## 파이프라인

두 파이프라인이 독립적으로 동작합니다.

| | 입력 | 모델 | 특징 |
|---|---|---|---|
| **3D** | 전체 MRI 볼륨 | 3D CNN | 공간 정보 보존, 계산량 큼 |
| **2D** | coronal slice 추출 | ResNet18 | 가볍고 빠름, 3D 정보 일부 손실 |

2D 파이프라인은 해마·내측두엽을 근사하기 위해 coronal 중앙부 slice(40~60%)를 사용하며,
patient-level 확률 평균으로 환자 단위 예측을 계산합니다.

---

## 프로젝트 구조

\`\`\`
shared/        # 공통: config, 데이터 확인, split, EDA
pipeline_3d/   # 3D CNN 파이프라인 (data_loader ~ gradcam)
pipeline_2d/   # 2D ResNet18 파이프라인 (extract_slices ~ gradcam)
\`\`\`

---

## 실행

\`\`\`bash
pip install -r requirements.txt

# 공통 전처리
python shared/check_data.py      # 데이터 무결성 검사
python shared/make_split.py      # patient-level train/val/test 분할
python shared/eda_report.py      # MRI shape·voxel spacing 통계

# 2D 파이프라인
python pipeline_2d/extract_slices.py --overwrite
python pipeline_2d/train.py --epochs 20 --batch-size 16 --image-size 224
python pipeline_2d/evaluate.py
python pipeline_2d/gradcam.py --input <slice.png>

# 3D 파이프라인
python pipeline_3d/train.py --epochs 30 --target-shape 96,96,96 --batch-size 1
python pipeline_3d/evaluate.py
python pipeline_3d/gradcam.py --input <volume.nii>
\`\`\`

---

## 필요한 외부 파일

ADNI에서 직접 받아야 하는 파일 (저장소 미포함):

- `DXSUM.rda` — 진단 타임라인 (sMCI/pMCI 라벨링용)
- `idaSearch.csv` — MRI 메타데이터
- `ADNI/` — 원본 MRI DICOM 폴더
