# CSV 파일을 표 형태로 다루기 위해 pandas를 불러옵니다.
import pandas as pd

# 같은 폴더의 train.csv 파일을 읽어 데이터프레임으로 저장합니다.
train = pd.read_csv("train.csv")

# shape는 (행 수, 열 수)를 반환하므로 각각 변수에 담습니다.
rows, columns = train.shape
# 데이터의 행과 열 개수를 출력합니다.
print(f"행: {rows}, 열: {columns}")

# Age 열에서 비어 있는 값(NaN)의 개수를 세어 출력합니다.
print("Age 결측치 개수:", train["Age"].isna().sum())
# 각 열에 결측치가 하나 이상 있는지 확인하고 해당 열 이름을 목록으로 만듭니다.
missing_columns = train.columns[train.isna().any()].tolist()
# 결측치가 있는 열 이름을 출력합니다.
print("결측치가 있는 열:", missing_columns)

# Pclass의 결측치를 제외하고 중복 없는 객실 등급을 오름차순으로 출력합니다.
print(sorted(train["Pclass"].dropna().unique().tolist()))
# Sex 열에서 성별별 승객 수를 세어 딕셔너리처럼 사용할 수 있는 결과를 저장합니다.
sex_counts = train["Sex"].value_counts()
# 남성 승객 수를 출력하며, 해당 항목이 없으면 0명을 사용합니다.
print("남성:", sex_counts.get("male", 0), "명")
# 여성 승객 수를 출력하며, 해당 항목이 없으면 0명을 사용합니다.
print("여성:", sex_counts.get("female", 0), "명")

# 성별별 생존 인원수와 생존율을 계산한 뒤, 생존율을 백분율로 출력합니다.
summary = train.groupby("Sex")["Survived"].agg(생존인원="sum", 생존율="mean").rename(index={"female": "여성", "male": "남성"})
print(summary.assign(생존율=summary["생존율"].map("{:.1%}".format)))

# 생존자 중 나이가 기록된 승객만 골라 결측 나이를 제외합니다.
survivor_ages = train.loc[train["Survived"] == 1, "Age"].dropna()
# 생존자 중 가장 나이가 많은 승객과 가장 어린 승객의 나이를 출력합니다.
print(f"생존자 최고령: {survivor_ages.max():g}세, 최연소: {survivor_ages.min():g}세")
