import pyreadr
import pandas as pd

print("1. DXSUM.rda 파일을 불러오는 중...")
result = pyreadr.read_r("DXSUM.rda")
df = list(result.values())[0]

# 필요한 컬럼만 깔끔하게 정리
dx = df[["PTID", "RID", "VISCODE", "EXAMDATE", "DIAGNOSIS"]].copy()

# ADNI1 연구의 주요 추적 시점 필터링
valid_visits = ["bl", "m06", "m12", "m18", "m24", "m36"]
dx = dx[dx["VISCODE"].isin(valid_visits)]

# 1단계: Baseline(bl) 시점에 진단이 'MCI'인 환자들의 고유 ID(RID) 추출
baseline_mci = dx[(dx["VISCODE"] == "bl") & (dx["DIAGNOSIS"] == "MCI")]
target_rids = baseline_mci["RID"].unique()

labels = []

print(f"2. Baseline이 MCI인 환자 {len(target_rids)}명의 타임라인 분석 시작...")

for rid in target_rids:
    # 해당 환자의 기록만 모아서 시간 순서대로 정렬
    sub = dx[dx["RID"] == rid].sort_values("EXAMDATE")
    ptid = sub["PTID"].iloc[0]
    
    # baseline 이후의 미래 방문 기록들
    future = sub[sub["VISCODE"] != "bl"]
    future_diagnoses = future["DIAGNOSIS"].dropna().tolist()
    future_viscodes = future["VISCODE"].dropna().tolist()
    
    # [조건 1] pMCI: 미래에 단 한 번이라도 Dementia(알츠하이머 치매) 진단을 받은 경우
    if "Dementia" in future_diagnoses:
        label = "pMCI"
        
    # [조건 2] sMCI: 미래에 치매로 진행되지 않았고, 최소 m24 또는 m36까지 안정적으로 MCI 상태가 관찰된 경우
    elif ("m24" in future_viscodes or "m36" in future_viscodes) and ("Dementia" not in future_diagnoses):
        label = "sMCI"
        
    # [조건 3] exclude: 추적 기간이 너무 짧아(예: m06까지만 오고 중단) 안정성을 증명할 수 없는 환자
    else:
        label = "exclude"
        
    labels.append({
        "RID": rid,
        "PTID": ptid,
        "label": label
    })

# 결과 저장
labels_df = pd.DataFrame(labels)
labels_df.to_csv("pmci_smci_labels.csv", index=False)

print("\n========================================")
print("             라벨링 완료 결과")
print("========================================")
print(labels_df["label"].value_counts())
print("========================================")
print("-> 'pmci_smci_labels.csv' 파일이 성공적으로 생성되었습니다.")