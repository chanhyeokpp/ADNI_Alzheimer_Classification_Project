import os
import pandas as pd

# 절대 경로 기준 설정을 위해 현재 스크립트가 있는 디렉토리 파악
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
labels_path = os.path.join(BASE_DIR, "pmci_smci_labels.csv")
mri_path = os.path.join(BASE_DIR, "idaSearch.csv")

print("1. 데이터 파일 로드 중...")

# pmci_smci_labels.csv 체크
if not os.path.exists(labels_path):
    print(f"\n[오류] '{labels_path}' 파일을 찾을 수 없습니다.")
    print("-> readDXA.py를 먼저 실행하여 라벨 파일을 먼저 생성해 주셔야 합니다.")
    exit()

# idaSearch.csv 체크
if not os.path.exists(mri_path):
    print(f"\n[오류] '{mri_path}' 파일이 없습니다.")
    print(f"-> 다운로드받으신 CSV 파일 이름을 'idaSearch.csv'로 변경하여 다음 폴더에 넣어주세요: {BASE_DIR}")
    exit()

mri = pd.read_csv(mri_path)
labels = pd.read_csv(labels_path)

# 2. 컬럼명 유연하게 자동 매핑 (대소문자, 공백 무시)
# idaSearch.csv의 실제 컬럼명 구조 분석
mri.columns = mri.columns.str.strip()
labels.columns = labels.columns.str.strip()

subject_col = None
for col in ["Subject ID", "Subject", "PTID"]:
    if col in mri.columns:
        subject_col = col
        break

if not subject_col:
    print(f"[오류] idaSearch.csv에서 환자 ID 컬럼을 찾을 수 없습니다. 현재 컬럼들: {list(mri.columns)}")
    exit()

# 3. 만약 새로 다운로드받은 파일에 'Visit' 컬럼이 있다면 'bl'만 필터링
# Advanced Search에서 애초에 'Baseline'만 켜고 받으셨다면 이 과정은 통과됩니다.
visit_col = None
for col in ["Visit", "Visit Code"]:
    if col in mri.columns:
        visit_col = col
        break

if visit_col:
    mri = mri[mri[visit_col].astype(str).str.lower().str.strip() == "bl"]
    print("- Visit 'bl' (Baseline) 필터링 적용 완료")

# 4. Description 기반 필터링 (3D Structural T1 영상을 넓게 포괄)
if "Description" in mri.columns:
    desc = mri["Description"].astype(str)
    keep = desc.str.contains("MPRAGE|MP-RAGE|SPGR|T1", case=False, na=False)
    remove = desc.str.contains("Calibration|B1|Field|DTI|T2|FLAIR|SmartBrain", case=False, na=False)
    mri = mri[keep & ~remove]
    print("- Description (3D T1 시퀀스) 필터링 적용 완료")

# 5. 한 환자가 당일 여러 번 찍은 스캔 중복 제거
mri_unique = mri.drop_duplicates(subset=[subject_col], keep="first")

# 6. Label 정답지와 Merge (조인)
merged = mri_unique.merge(
    labels,
    left_on=subject_col,
    right_on="PTID",
    how="inner"
)

# pMCI와 sMCI 환자만 최종 추출
final_cohort = merged[merged["label"].isin(["pMCI", "sMCI"])]

print("\n========================================")
print("          최종 코호트 매칭 완료")
print("========================================")
print(f"최종 사용할 Unique 환자(MRI) 수: {final_cohort[subject_col].nunique()} 명")
print("----------------------------------------")
print(final_cohort["label"].value_counts())
print("========================================")

# 최종 결과 저장
output_path = os.path.join(BASE_DIR, "final_cohort.csv")
final_cohort.to_csv(output_path, index=False)
print(f"-> 최종 마스터 리스트가 성공적으로 생성되었습니다!\n경로: {output_path}")