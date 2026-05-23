import os
import dicom2nifti
import pandas as pd
import warnings

# DICOM 변환 시 발생하는 자잘한 경고문 숨기기
warnings.filterwarnings("ignore")

# =========================================================================
# [사용자 설정 경로] 찬혁님의 실제 맥북 경로에 맞게 지정되어 있습니다.
# =========================================================================
SRC_DICOM_DIR = "/Users/chanhyeok/Desktop/ADNI_Project/ADNI" 
OUTPUT_NII_DIR = "/Users/chanhyeok/Desktop/ADNI_Project/Clean_Nifti_Dataset"
# =========================================================================

print("1. 메타데이터 분석 및 청정 Baseline 리스트 추출 중...")
chunks_df = pd.read_csv("Chunks_5_22_2026.csv")
cohort_df = pd.read_csv("final_cohort.csv")

# 컬럼 공백 제거
chunks_df.columns = [c.strip() for c in chunks_df.columns]
cohort_df.columns = [c.strip() for c in cohort_df.columns]

# 미래 개월 수 노이즈 필터링 (sc, bl만 살리기)
baseline_rows = chunks_df[chunks_df["Visit"].isin(["sc", "bl"])].copy()

# 중복 환자는 날짜 기준 최초 촬영본 딱 1장만 선택
baseline_rows["Acq Date"] = pd.to_datetime(baseline_rows["Acq Date"])
baseline_rows = baseline_rows.sort_values("Acq Date").drop_duplicates(subset=["Subject"], keep="first")

# 마스터 정답지와 합쳐서 pMCI / sMCI 라벨 연동
final_master = baseline_rows.merge(cohort_df, left_on="Subject", right_on="Subject ID", how="inner")
print(f"🎯 최종 변환 목표 대상 환자 수: {len(final_master)}명")

# 결과물 저장할 클린 폴더 자동 생성
os.makedirs(os.path.join(OUTPUT_NII_DIR, "pMCI"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_NII_DIR, "sMCI"), exist_ok=True)


print("\n2. [지옥의 폴더 탐색] 모든 하위 디렉토리 스캔 및 NIfTI 변환 가동...")
success_count = 0
fail_count = 0

for idx, row in final_master.iterrows():
    image_id = str(row["Image Data ID"])  # 예: I20087
    subject_id = row["Subject ID"]        # 예: 002_S_0729
    label = row["label"]                  # pMCI 또는 sMCI
    
    target_dicom_folder = None
    
    # 🌟 핵심: 파일 경로가 다 달라도 os.walk가 맨 밑바닥까지 샅샅이 뒤집니다.
    for root, dirs, files in os.walk(SRC_DICOM_DIR):
        # 현재 탐색 중인 폴더 경로에 Image ID가 포함되어 있고, 진짜 .dcm 파일들이 들어있는 폴더 찾기
        if f"_{image_id}" in root or root.endswith(image_id):
            if any(f.lower().endswith('.dcm') for f in files):
                target_dicom_folder = root
                break
                
    # 만약 위 조건으로 안 잡힐 경우를 대비한 2차 백업 탐색
    if not target_dicom_folder:
        for root, dirs, files in os.walk(SRC_DICOM_DIR):
            if subject_id in root and any(image_id in f for f in files if f.lower().endswith('.dcm')):
                target_dicom_folder = root
                break

    # 진짜 DICOM 폴더를 찾았다면 변환 수행
    if target_dicom_folder:
        try:
            output_filename = f"{subject_id}_{image_id}.nii"
            output_file_path = os.path.join(OUTPUT_NII_DIR, label, output_filename)
            
            # 🌟 수백 개의 .dcm 파일을 단 1개의 깔끔한 3D .nii 파일로 변환 및 3차원 정렬
            dicom2nifti.dicom_series_to_nifti(target_dicom_folder, output_file_path, reorient_nifti=True)
            print(f"✅ [성공] {subject_id} ({image_id}) ➔ {label} 폴더로 변환 완료")
            success_count += 1
        except Exception as e:
            print(f"❌ [에러] {subject_id} ({image_id}) 변환 실패: {e}")
            fail_count += 1
    else:
        print(f"⚠️ [경고] {subject_id} (이미지 ID: {image_id}) 의 DICOM 폴더를 원본에서 찾지 못했습니다. (노이즈 필터링 탈락 또는 경로 불일치)")
        fail_count += 1

print("\n=======================================================")
print(f"🎉 3D NIfTI 정제 파이프라인 완료!")
print(f"📁 성공: {success_count}명 / 📁 실패 및 제외: {fail_count}명")
print(f"📍 최종 정제된 데이터셋 경로: {OUTPUT_NII_DIR}")
print("=======================================================")