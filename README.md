ADNI Baseline MRI Progression Prediction

ADNI baseline T1 MRI 데이터를 이용해
MCI(Mild Cognitive Impairment) 환자의 향후 진행 여부를 예측하는 프로젝트입니다.

모든 대상자는 baseline 시점에서 MCI 상태이며,
모델은 이후 임상 경과를 기준으로 다음 두 클래스를 분류합니다.

sMCI : Stable MCI (증상 유지)
pMCI : Progressive MCI (알츠하이머 진행)
프로젝트 구조
ADNI_Project/
├── shared/
│   ├── config.py
│   ├── check_data.py
│   ├── make_split.py
│   ├── eda_report.py
│   └── utils.py
│
├── pipeline_3d/
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── gradcam.py
│
├── pipeline_2d/
│   ├── extract_slices.py
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── gradcam.py
│
├── Clean_Nifti_Dataset/
├── ADNI_2D_Slices/
└── outputs/
pipeline_3d/
전체 3D MRI 볼륨을 사용하는 CNN 파이프라인
pipeline_2d/
MRI 슬라이스 이미지를 사용하는 ResNet18 기반 파이프라인

두 파이프라인은 독립적으로 동작하며 함께 사용되지 않습니다.

데이터셋 구조
Clean_Nifti_Dataset/
├── pMCI/
└── sMCI/

현재 데이터셋 구성:

pMCI: 93
sMCI: 67
total: 160
필수 외부 파일

ADNI 데이터 사용 제한 정책 때문에
원본 MRI 데이터 및 파생 영상 파일은 저장소에 포함되어 있지 않습니다.

별도로 다음 파일들을 준비해야 합니다.

필수 파일
DXSUM.rda
ADNI 진단 타임라인 파일
baseline MCI 환자를 sMCI / pMCI 로 라벨링할 때 사용
idaSearch.csv
ADNI 이미지 메타데이터 CSV
사용할 MRI 목록 생성에 사용
ADNI/
ADNI에서 다운로드한 원본 MRI DICOM 폴더
NIfTI 변환 시 사용

예상 구조:

ADNI_Project/
├── ADNI/
├── DXSUM.rda
└── idaSearch.csv
선택 파일
Chunks_5_22_2026.csv
ADNI 다운로드 chunk 메타데이터 파일
conversion pipeline 사용 시 필요할 수 있음
fs_license/license.txt
FastSurfer 실행 시 필요
FreeSurfer license 파일
GitHub 업로드 금지
생성되는 결과 파일

아래 파일들은 실행 시 자동 생성되므로 GitHub에 포함할 필요가 없습니다.

pmci_smci_labels.csv
final_cohort.csv
Clean_Nifti_Dataset/
ADNI_2D_Slices/
outputs/
fastsurfer_output/
설치
/Library/Developer/CommandLineTools/usr/bin/python3 -m pip install -r requirements.txt
공통 전처리 단계
1. 데이터 확인
/Library/Developer/CommandLineTools/usr/bin/python3 shared/check_data.py

데이터셋 무결성 및 파일 구조를 검사합니다.

2. Train / Validation / Test 분할
/Library/Developer/CommandLineTools/usr/bin/python3 shared/make_split.py

환자 단위(patient-level)로 데이터셋을 분할합니다.

생성 파일:

outputs/split_manifest.csv

같은 환자의 데이터가 서로 다른 split에 섞이지 않도록 보장합니다.

3. EDA 실행
/Library/Developer/CommandLineTools/usr/bin/python3 shared/eda_report.py

MRI shape 및 voxel spacing 통계를 생성합니다.

3D CNN Pipeline

전체 MRI 볼륨(NIfTI)을 입력으로 사용하는 방식입니다.

Smoke Test
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/train.py \
  --epochs 2 --target-shape 64,64,64 --batch-size 1
본 학습
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/train.py \
  --epochs 30 --target-shape 96,96,96 --batch-size 1
평가
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/evaluate.py
단일 환자 추론
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/inference.py \
  --input Clean_Nifti_Dataset/pMCI/023_S_0030_I7526.nii
Grad-CAM 시각화
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/gradcam.py \
  --input Clean_Nifti_Dataset/pMCI/023_S_0030_I7526.nii
2D ResNet18 Slice Pipeline

MRI에서 일부 2D slice를 추출해 분류하는 방식입니다.

기본 Slice 전략
axis: coronal
relative positions:
40%, 45%, 50%, 55%, 60%

중앙 coronal slice 근처를 사용해
해마(hippocampus) 및 medial temporal lobe 영역을 근사적으로 반영합니다.

※ 실제 hippocampus segmentation은 아닙니다.

Slice 추출
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/extract_slices.py --overwrite

생성 구조:

ADNI_2D_Slices/
├── train/
├── val/
└── test/

split_manifest.csv 기반으로 추출되므로
같은 환자의 slice가 서로 다른 split에 섞이지 않습니다.

Smoke Test
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/train.py \
  --epochs 1 --batch-size 8 --image-size 64 --no-pretrained
본 학습
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/train.py \
  --epochs 20 --batch-size 16 --image-size 224
pretrained weight 다운로드 실패 시
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/train.py \
  --epochs 20 --batch-size 16 --image-size 224 --no-pretrained
평가
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/evaluate.py

2D pipeline은:

slice-level metric
patient-level metric

둘 다 저장합니다.

patient-level prediction은
같은 환자의 여러 slice prediction probability 평균으로 계산됩니다.

단일 Slice 추론
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/inference.py \
  --input ADNI_2D_Slices/test/pMCI/035_S_0997_coronal_096.png
Grad-CAM 시각화
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/gradcam.py \
  --input ADNI_2D_Slices/test/pMCI/035_S_0997_coronal_096.png
참고 사항
본 프로젝트는 현재 진단(CN/MCI/AD) 분류가 아니라
미래 progression prediction task입니다.
Follow-up MRI는 입력으로 사용하지 않습니다.
Patient-level split은 필수입니다.
2D pipeline은 가볍고 빠르지만 3D 공간 정보를 일부 잃습니다.
3D pipeline은 MRI 구조 정보를 더 잘 보존하지만 계산량이 큽니다.
