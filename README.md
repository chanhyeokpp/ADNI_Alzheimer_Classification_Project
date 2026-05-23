# ADNI Baseline MRI Progression Prediction

This project predicts future MCI progression from ADNI baseline T1 MRI.

All subjects in the cleaned dataset were MCI at baseline. The label is the future clinical trajectory:

- `sMCI`: stable MCI
- `pMCI`: progressive MCI

## Project Structure

```text
ADNI_Project/
├── shared/
│   ├── config.py          # global paths and settings
│   ├── check_data.py      # dataset sanity check
│   ├── make_split.py      # patient-level train/val/test split
│   ├── eda_report.py      # NIfTI shape/spacing report
│   └── utils.py
├── pipeline_3d/
│   ├── data_loader.py     # NIfTI volume loader
│   ├── model.py           # lightweight 3D CNN
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── gradcam.py
├── pipeline_2d/
│   ├── extract_slices.py  # NIfTI -> PNG slices using patient split
│   ├── data_loader.py     # PNG slice loader
│   ├── model.py           # ResNet18 classifier
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── gradcam.py
├── Clean_Nifti_Dataset/
├── ADNI_2D_Slices/
└── outputs/
```

The 3D and 2D pipelines are separate alternatives. A single input does not pass through both models.

## Dataset

```text
Clean_Nifti_Dataset/
├── pMCI/
└── sMCI/
```

Current measured dataset:

```text
pMCI: 93
sMCI: 67
total: 160
```

## Install

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 -m pip install -r requirements.txt
```

## Shared Steps

Check data:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 shared/check_data.py
```

Create the patient-level split:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 shared/make_split.py
```

This creates:

```text
outputs/split_manifest.csv
```

Run EDA:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 shared/eda_report.py
```

## 3D CNN Pipeline

This pipeline uses each full 3D NIfTI volume.

Smoke test:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/train.py \
  --epochs 2 --target-shape 64,64,64 --batch-size 1
```

Main training:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/train.py \
  --epochs 30 --target-shape 96,96,96 --batch-size 1
```

Evaluate:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/evaluate.py
```

Single-patient inference:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/inference.py \
  --input Clean_Nifti_Dataset/pMCI/023_S_0030_I7526.nii
```

3D Grad-CAM:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/gradcam.py \
  --input Clean_Nifti_Dataset/pMCI/023_S_0030_I7526.nii
```

## 2D ResNet18 Slice Pipeline

This pipeline extracts 2D slices from each NIfTI volume and trains a ResNet18 classifier.

Default slice strategy:

```text
axis: coronal
relative positions: 40%, 45%, 50%, 55%, 60%
```

Coronal central-neighborhood slices are used as a lightweight hippocampus/medial-temporal-lobe-aware approximation. This is not a true hippocampus segmentation.

Extract slices:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/extract_slices.py --overwrite
```

This creates:

```text
ADNI_2D_Slices/
├── train/
├── val/
└── test/
```

Because extraction uses `outputs/split_manifest.csv`, slices from the same patient stay inside the same split.

Smoke test:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/train.py \
  --epochs 1 --batch-size 8 --image-size 64 --no-pretrained
```

Main training:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/train.py \
  --epochs 20 --batch-size 16 --image-size 224
```

If pretrained weight download fails:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/train.py \
  --epochs 20 --batch-size 16 --image-size 224 --no-pretrained
```

Evaluate:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/evaluate.py
```

2D evaluation saves both slice-level and patient-level metrics. Patient-level prediction averages probabilities across that patient's extracted slices.

Single-slice inference:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/inference.py \
  --input ADNI_2D_Slices/test/pMCI/035_S_0997_coronal_096.png
```

2D Grad-CAM:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/gradcam.py \
  --input ADNI_2D_Slices/test/pMCI/035_S_0997_coronal_096.png
```

## Notes

- This is a progression prediction task, not CN/MCI/AD current-diagnosis classification.
- Follow-up MRI volumes are not used as model inputs.
- Patient-level split is mandatory.
- The 2D pipeline is easier and faster, but loses full 3D spatial information.
- The 3D pipeline is more faithful to the volume data, but heavier on MacBook hardware.
