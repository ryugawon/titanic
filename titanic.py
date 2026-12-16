from pathlib import Path

import pandas as pd
import streamlit as st


DATA_FILE = Path(__file__).resolve().parent / "train.csv"
REQUIRED_COLUMNS = {
    "PassengerId",
    "Survived",
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Cabin",
    "Embarked",
}
SEX_LABELS = {"female": "여성", "male": "남성"}
PORT_LABELS = {"C": "셰르부르", "Q": "퀸스타운", "S": "사우샘프턴"}


@st.cache_data
def load_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


st.set_page_config(page_title="타이타닉 데이터 분석", page_icon="🚢", layout="wide")
st.title("타이타닉 승객 생존 분석")
st.caption("승객 정보를 필터링하고, 여러 그룹의 생존율을 비교해 보세요.")

if not DATA_FILE.is_file():
    st.error(f"데이터 파일을 찾을 수 없습니다: {DATA_FILE}")
    st.stop()

df = load_data(str(DATA_FILE))
missing_columns = REQUIRED_COLUMNS.difference(df.columns)
if missing_columns:
    st.error(f"필수 열이 없습니다: {', '.join(sorted(missing_columns))}")
    st.stop()

df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 10, 20, 30, 40, 50, 60, 100],
    labels=["0-9세", "10-19세", "20-29세", "30-39세", "40-49세", "50-59세", "60세 이상"],
    right=False,
)
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["EmbarkedLabel"] = df["Embarked"].map(PORT_LABELS).fillna("미상")

with st.sidebar:
    st.header("필터")
    selected_sexes = st.multiselect(
        "성별",
        options=list(SEX_LABELS),
        default=list(SEX_LABELS),
        format_func=lambda value: SEX_LABELS[value],
    )
    selected_classes = st.multiselect(
        "객실 등급",
        options=sorted(df["Pclass"].dropna().unique().tolist()),
        default=sorted(df["Pclass"].dropna().unique().tolist()),
        format_func=lambda value: f"{value}등석",
    )
    selected_ports = st.multiselect(
        "승선 항구",
        options=[*PORT_LABELS.values(), "미상"],
        default=[*PORT_LABELS.values(), "미상"],
    )
    group_choice = st.selectbox(
        "생존율을 나눠 볼 기준",
        options=["성별", "객실 등급", "승선 항구", "나이대", "가족 규모"],
    )

filtered = df[
    df["Sex"].isin(selected_sexes)
    & df["Pclass"].isin(selected_classes)
    & df["EmbarkedLabel"].isin(selected_ports)
].copy()

total_passengers = len(filtered)
survivors = int(filtered["Survived"].sum())
survival_rate = filtered["Survived"].mean() if total_passengers else None
recorded_ages = filtered["Age"].notna().sum()

metric_columns = st.columns(4)
metric_columns[0].metric("승객 수", f"{total_passengers:,}명", border=True)
metric_columns[1].metric("생존자", f"{survivors:,}명", border=True)
metric_columns[2].metric(
    "생존율", f"{survival_rate:.1%}" if survival_rate is not None else "—", border=True
)
metric_columns[3].metric(
    "나이 기록 비율",
    f"{recorded_ages / total_passengers:.1%}" if total_passengers else "—",
    border=True,
)

if filtered.empty:
    st.info("선택한 필터에 해당하는 승객이 없습니다. 필터를 다시 선택해 주세요.")
else:
    sex_summary = (
        filtered.groupby("Sex", observed=True)["Survived"]
        .agg(survivors="sum", passengers="size", survival_rate="mean")
        .reset_index()
    )
    sex_summary["Sex"] = sex_summary["Sex"].map(SEX_LABELS)

    st.subheader("성별별 생존 현황")
    st.dataframe(
        sex_summary.rename(
            columns={
                "Sex": "성별",
                "survivors": "생존 인원",
                "passengers": "승객 수",
                "survival_rate": "생존율",
            }
        ),
        hide_index=True,
        alt="필터 결과에서 성별별 승객 수, 생존 인원, 생존율",
        column_config={
            "생존 인원": st.column_config.NumberColumn(format="%d"),
            "승객 수": st.column_config.NumberColumn(format="%d"),
            "생존율": st.column_config.NumberColumn(format="percent"),
        },
    )

    survivor_ages = filtered.loc[filtered["Survived"] == 1, "Age"].dropna()
    age_columns = st.columns(2)
    age_columns[0].metric(
        "생존자 최고령",
        f"{survivor_ages.max():g}세" if not survivor_ages.empty else "—",
        border=True,
    )
    age_columns[1].metric(
        "생존자 최연소",
        f"{survivor_ages.min():g}세" if not survivor_ages.empty else "—",
        border=True,
    )

    group_columns = {
        "성별": ("Sex", SEX_LABELS),
        "객실 등급": ("Pclass", {}),
        "승선 항구": ("EmbarkedLabel", {}),
        "나이대": ("AgeGroup", {}),
        "가족 규모": ("FamilySize", {}),
    }
    group_column, labels = group_columns[group_choice]
    chart_data = filtered.copy()
    if group_choice == "성별":
        chart_data["Group"] = chart_data[group_column].map(labels)
    elif group_choice == "객실 등급":
        chart_data["Group"] = chart_data[group_column].map(lambda value: f"{value}등석")
    elif group_choice == "가족 규모":
        chart_data["Group"] = chart_data[group_column].map(lambda value: f"{value}명")
    else:
        chart_data["Group"] = chart_data[group_column].astype("string").fillna("나이 미상")

    survival_by_group = (
        chart_data.groupby("Group", observed=True)["Survived"]
        .agg(survival_rate="mean", passenger_count="size")
        .reset_index()
    )

    st.subheader(f"{group_choice}별 생존율")
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "dataset": {"source": survival_by_group},
            "xAxis": {"type": "category"},
            "yAxis": {
                "type": "value",
                "max": 1,
                "axisLabel": {"formatter": "percent"},
            },
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "Group", "y": "survival_rate"},
                }
            ],
        },
        alt=f"선택한 필터에서 {group_choice}별 생존율 비교",
    )
    st.dataframe(
        survival_by_group.rename(
            columns={
                "Group": "그룹",
                "survival_rate": "생존율",
                "passenger_count": "승객 수",
            }
        ),
        hide_index=True,
        alt=f"{group_choice}별 생존율과 승객 수",
        column_config={
            "생존율": st.column_config.NumberColumn(format="percent"),
            "승객 수": st.column_config.NumberColumn(format="%d"),
        },
    )

st.subheader("승객 데이터")
st.caption("필터 결과에서 최대 100명의 기록을 표시합니다.")
st.dataframe(
    filtered.drop(columns=["AgeGroup", "FamilySize", "EmbarkedLabel"]).head(100),
    hide_index=True,
    alt="현재 필터에 해당하는 타이타닉 승객 정보",
)

with st.expander("결측치와 열 설명"):
    left, right = st.columns(2)
    with left:
        st.markdown("**결측치 개수**")
        missing_values = (
            df.isna().sum()
            .loc[lambda values: values > 0]
            .rename_axis("열")
            .reset_index(name="빈 값 개수")
        )
        st.dataframe(
            missing_values,
            hide_index=True,
            alt="열별 결측치 개수",
        )
    with right:
        st.markdown("**주요 열 설명**")
        st.dataframe(
            pd.DataFrame(
                {
                    "열": [
                        "Survived",
                        "Pclass",
                        "SibSp",
                        "Parch",
                        "Fare",
                        "Embarked",
                    ],
                    "설명": [
                        "생존 여부: 0은 사망, 1은 생존",
                        "객실 등급: 1등석, 2등석, 3등석",
                        "함께 탄 형제·자매와 배우자 수",
                        "함께 탄 부모와 자녀 수",
                        "승선권 요금",
                        "승선 항구: C, Q, S",
                    ],
                }
            ),
            hide_index=True,
            alt="분석에 사용되는 주요 데이터 열 설명",
        )
