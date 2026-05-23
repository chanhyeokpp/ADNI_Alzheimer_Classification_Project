"""
이 파일은 ADNI에서 final_cohorts들의 이미지 ID가 아닌 SubjectID를 추출하는 코드
"""
import pandas as pd

# 1. 파일 로드
final_cohort = pd.read_csv("final_cohort.csv")
ida_search = pd.read_csv("idaSearch.csv")

# 2. idaSearch.csv에는 원래 Image ID가 없으므로, 
# 이전에 28명 매칭할 때 썼던 원본 이미지 데이터셋(test_5_19_2026.csv 등)이 있다면 
# 거기서 진짜 'Image Data ID'를 긁어와야 합니다.
try:
    mri_original = pd.read_csv("test_5_19_2026.csv")
    
    # Baseline이면서 우리 335명 명단에 포함된 진짜 Image ID만 쏙 골라내기
    mri_bl = mri_original[mri_original["Visit"] == "bl"]
    
    # 335명 환자 정보만 필터링
    final_subjects = final_cohort["Subject ID"].unique()
    matched_mri = mri_bl[mri_bl["Subject"].isin(final_subjects)]
    
    # 중복 스캔 제거 (환자당 딱 1개 스캔)
    matched_mri = matched_mri.drop_duplicates(subset=["Subject"], keep="first")
    
    image_ids = matched_mri["Image Data ID"].dropna().astype(str).tolist()
    
    print("\n====================================================")
    print(f"🎉 성공! 총 {len(image_ids)}개의 정확한 Baseline Image ID를 추출했습니다.")
    print("====================================================")
    print("아래 텍스트를 드래그해서 통째로 복사한 뒤,")
    print("LONI 사이트의 'Id Search' 창에 그대로 붙여넣으세요!")
    print("----------------------------------------------------")
    print(", ".join(image_ids))
    print("====================================================")

except FileNotFoundError:
    print("[안내] test_5_19_2026.csv 파일이 없어서 Image ID 직접 추출이 어렵습니다.")
    print("그렇다면 아까 말씀드린 '방법 1(고급 검색창에 환자번호 넣기)'을 쓰시는 것이 훨씬 쉽습니다!")