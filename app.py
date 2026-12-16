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
    "Embarked",
}
SEX_LABELS = {"female": "여성", "male": "남성"}
CLASS_LABELS = {1: "1등석", 2: "2등석", 3: "3등석"}
PORT_LABELS = {"C": "셰르부르", "Q": "퀸스타운", "S": "사우샘프턴"}
AGE_BINS = [0, 10, 20, 30, 40, 50, 60, 120]
AGE_LABELS = ["0-9세", "10-19세", "20-29세", "30-39세", "40-49세", "50-59세", "60세 이상"]
GROUP_OPTIONS = ["성별", "객실 등급", "승선 항구", "나이대", "가족 규모"]


@st.cache_data
def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["SexLabel"] = df["Sex"].map(SEX_LABELS)
    df["ClassLabel"] = df["Pclass"].map(CLASS_LABELS)
    df["PortLabel"] = df["Embarked"].map(PORT_LABELS).fillna("미상")
    df["AgeGroup"] = (
        pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)
        .astype("string")
        .fillna("나이 미상")
    )
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["FamilyLabel"] = df["FamilySize"].map(lambda size: f"{size}명")
    return df


st.set_page_config(page_title="타이타닉 생존 분석", page_icon="🚢", layout="wide")

st.title("타이타닉 승객 생존 분석", anchor=False)
st.caption("왼쪽 필터로 승객을 고르고, 그룹별 생존율을 비교해 보세요.")

if not DATA_FILE.is_file():
    st.error(f"{DATA_FILE} 경로에 train.csv가 있는지 확인해 주세요.", title="데이터 파일 없음")
    st.stop()

df = load_data(str(DATA_FILE))
missing_columns = REQUIRED_COLUMNS.difference(df.columns)
if missing_columns:
    st.error(", ".join(sorted(missing_columns)), title="필수 열이 없습니다")
    st.stop()

# --- 사이드바 필터 -------------------------------------------------------------
with st.sidebar:
    st.header("필터", anchor=False)
    selected_sexes = st.pills(
        "성별", list(SEX_LABELS.values()), selection_mode="multi", default=list(SEX_LABELS.values())
    )
    selected_classes = st.pills(
        "객실 등급",
        list(CLASS_LABELS.values()),
        selection_mode="multi",
        default=list(CLASS_LABELS.values()),
    )
    port_options = [*PORT_LABELS.values(), "미상"]
    selected_ports = st.pills(
        "승선 항구", port_options, selection_mode="multi", default=port_options
    )
    age_min, age_max = st.slider(
        "나이 범위", min_value=0, max_value=80, value=(0, 80), step=1
    )
    include_unknown_age = st.toggle("나이 미상 승객 포함", value=True)
    st.caption("선택을 모두 해제한 필터는 '전체'로 처리합니다.")

# 빈 선택은 전체로 취급
sex_mask = df["SexLabel"].isin(selected_sexes) if selected_sexes else True
class_mask = df["ClassLabel"].isin(selected_classes) if selected_classes else True
port_mask = df["PortLabel"].isin(selected_ports) if selected_ports else True
age_mask = df["Age"].between(age_min, age_max)
if include_unknown_age:
    age_mask = age_mask | df["Age"].isna()

filtered = df[sex_mask & class_mask & port_mask & age_mask]

# --- KPI ---------------------------------------------------------------------
total = len(filtered)
survivors = int(filtered["Survived"].sum())
survival_rate = filtered["Survived"].mean() if total else None
overall_rate = df["Survived"].mean()
avg_fare = filtered["Fare"].mean() if total else None

with st.container(horizontal=True):
    st.metric("승객 수", f"{total:,}명", border=True)
    st.metric("생존자", f"{survivors:,}명", border=True)
    st.metric(
        "생존율",
        f"{survival_rate:.1%}" if survival_rate is not None else "—",
        border=True,
        help=f"전체 승객 생존율은 {overall_rate:.1%}입니다.",
    )
    st.metric(
        "평균 운임",
        f"£{avg_fare:,.1f}" if avg_fare is not None else "—",
        border=True,
    )

if filtered.empty:
    st.info("선택한 조건에 맞는 승객이 없습니다. 필터를 바꿔 보세요.", title="결과 없음")
    st.stop()

# --- 그룹별 생존율 ---------------------------------------------------------------
group_columns = {
    "성별": ("SexLabel", list(SEX_LABELS.values())),
    "객실 등급": ("ClassLabel", list(CLASS_LABELS.values())),
    "승선 항구": ("PortLabel", port_options),
    "나이대": ("AgeGroup", [*AGE_LABELS, "나이 미상"]),
    "가족 규모": ("FamilyLabel", [f"{n}명" for n in sorted(df["FamilySize"].unique())]),
}

left, right = st.columns(2)

with left:
    with st.container(border=True):
        st.subheader("그룹별 생존율", anchor=False)
        group_choice = st.segmented_control(
            "비교 기준",
            GROUP_OPTIONS,
            default="성별",
            required=True,
            label_visibility="collapsed",
        )
        group_column, order = group_columns[group_choice]
        survival_by_group = (
            filtered.groupby(group_column)["Survived"]
            .agg(생존율="mean", 승객수="size", 생존자="sum")
            .reindex([g for g in order if g in set(filtered[group_column])])
            .rename_axis("그룹")
            .reset_index()
        )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": survival_by_group},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "max": 1, "axisLabel": {"formatter": "percent"}},
                "series": [
                    {
                        "type": "bar",
                        "name": "생존율",
                        "encode": {"x": "그룹", "y": "생존율"},
                        "label": {"show": True, "position": "top", "formatter": "percent"},
                    }
                ],
            },
            height=320,
            alt=f"{group_choice}별 생존율 비교",
        )

with right:
    with st.container(border=True):
        st.subheader("나이대별 생존·사망 인원", anchor=False)
        age_counts = (
            filtered.assign(결과=filtered["Survived"].map({1: "생존", 0: "사망"}))
            .pivot_table(index="AgeGroup", columns="결과", values="PassengerId", aggfunc="count")
            .reindex([g for g in [*AGE_LABELS, "나이 미상"] if g in set(filtered["AgeGroup"])])
            .reindex(columns=["생존", "사망"])
            .fillna(0)
            .astype(int)
            .rename_axis("나이대")
            .reset_index()
        )
        st.echarts_chart(
            {
                "legend": {},
                "tooltip": {"trigger": "axis", "valueFormatter": "%,d명"},
                "dataset": {"source": age_counts},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value"},
                "series": [
                    {"type": "bar", "stack": "total", "name": "생존", "encode": {"x": "나이대", "y": "생존"}},
                    {"type": "bar", "stack": "total", "name": "사망", "encode": {"x": "나이대", "y": "사망"}},
                ],
            },
            height=370,
            alt="선택한 승객의 나이대별 생존자와 사망자 수",
        )

# --- 성별 × 객실 등급 -------------------------------------------------------------
with st.container(border=True):
    st.subheader("성별 × 객실 등급 생존율", anchor=False)
    cross = (
        filtered.pivot_table(index="ClassLabel", columns="SexLabel", values="Survived", aggfunc="mean")
        .reindex(columns=[s for s in SEX_LABELS.values() if s in set(filtered["SexLabel"])])
        .rename_axis("객실 등급")
        .reset_index()
    )
    st.echarts_chart(
        {
            "legend": {},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "dataset": {"source": cross},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "max": 1, "axisLabel": {"formatter": "percent"}},
            "series": [
                {"type": "bar", "name": sex, "encode": {"x": "객실 등급", "y": sex}}
                for sex in cross.columns[1:]
            ],
        },
        height=320,
        alt="선택한 승객의 객실 등급과 성별에 따른 생존율",
    )

# --- 데이터 표 -------------------------------------------------------------------
with st.container(border=True):
    st.subheader("승객 데이터", anchor=False)
    st.caption(f"필터에 맞는 승객 {total:,}명")
    st.dataframe(
        filtered[
            ["PassengerId", "Survived", "Name", "SexLabel", "Age", "ClassLabel", "PortLabel", "FamilySize", "Fare"]
        ],
        hide_index=True,
        alt="현재 필터에 맞는 타이타닉 승객 목록",
        column_config={
            "PassengerId": st.column_config.NumberColumn("ID", format="%d"),
            "Survived": st.column_config.CheckboxColumn("생존"),
            "Name": "이름",
            "SexLabel": "성별",
            "Age": st.column_config.NumberColumn("나이", format="%g"),
            "ClassLabel": "객실 등급",
            "PortLabel": "승선 항구",
            "FamilySize": st.column_config.NumberColumn("가족 규모", format="%d명"),
            "Fare": st.column_config.NumberColumn("운임", format="£%.2f"),
        },
    )
