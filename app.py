# app.py
import streamlit as st
import pandas as pd
from pathlib import Path
import datetime as dt

DATA_DIR = Path("data")
HORSE_FILE = DATA_DIR / "horses.csv"
SESS_FILE = DATA_DIR / "sessions.csv"
COND_FILE = DATA_DIR / "conditions.csv"


# ---------- 데이터 초기화 ----------

def init_data():
    DATA_DIR.mkdir(exist_ok=True)
    if not HORSE_FILE.exists():
        pd.DataFrame(
            columns=["horse_id", "name", "birth_year", "sex",
                     "breed", "discipline", "owner"]
        ).to_csv(HORSE_FILE, index=False)
    if not SESS_FILE.exists():
        pd.DataFrame(
            columns=["session_id", "horse_id", "date", "session_type",
                     "duration_min", "intensity", "notes"]
        ).to_csv(SESS_FILE, index=False)
    if not COND_FILE.exists():
        pd.DataFrame(
            columns=["cond_id", "horse_id", "date", "mood", "appetite",
                     "leg_swelling", "lameness",
                     "respiration_recovery_min", "notes"]
        ).to_csv(COND_FILE, index=False)


def load_df(path):
    if path.exists():
        df = pd.read_csv(path)
        return df
    else:
        return pd.DataFrame()


def save_df(df, path):
    df.to_csv(path, index=False)


# ---------- 로직: 훈련부하 & 컨디션 ----------

INTENSITY_MAP = {
    "walk": 1.0,
    "trot": 1.5,
    "canter": 2.0,
    "jump": 3.0,
    "hack": 1.2,
}


def compute_training_load(df_sessions, horse_id):
    df = df_sessions.copy()
    if df.empty:
        return pd.DataFrame()

    df = df[df["horse_id"] == horse_id].copy()
    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"])
    df["intensity_factor"] = df["session_type"].map(INTENSITY_MAP).fillna(1.0)
    df["training_load"] = df["duration_min"] * df["intensity_factor"]

    # 날짜별 합계
    daily = df.groupby("date", as_index=False)["training_load"].sum()
    daily = daily.sort_values("date")

    # rolling 평균
    daily["TL7"] = daily["training_load"].rolling(window=7, min_periods=1).mean()
    daily["TL28"] = daily["training_load"].rolling(window=28, min_periods=1).mean()
    daily["ratio"] = daily["TL7"] / (daily["TL28"] + 1e-6)

    return daily


def compute_condition_scores(df_cond, horse_id):
    df = df_cond.copy()
    if df.empty:
        return pd.DataFrame()

    df = df[df["horse_id"] == horse_id].copy()
    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"])
    df["base"] = (df["mood"] + df["appetite"]) / 2.0
    df["penalty"] = df["leg_swelling"].astype(float) * 1.0 + \
        df["lameness"].astype(float) * 1.5
    df["cond_score"] = (df["base"] - df["penalty"]).clip(lower=1.0)

    # 날짜별 평균 점수
    daily = df.groupby("date", as_index=False)["cond_score"].mean()
    daily = daily.sort_values("date")

    # 최근 3일 평균
    daily["C3"] = daily["cond_score"].rolling(window=3, min_periods=1).mean()
    return daily


def make_recommendation(train_daily, cond_daily):
    if train_daily.empty or cond_daily.empty:
        return "데이터가 아직 충분하지 않아서 명확한 추천을 하기 어렵습니다."

    latest_date = min(train_daily["date"].max(), cond_daily["date"].max())

    # 최근 7일 기준으로 자르기
    td = train_daily[train_daily["date"] <= latest_date].copy()
    cd = cond_daily[cond_daily["date"] <= latest_date].copy()

    latest_row_t = td[td["date"] == td["date"].max()].iloc[-1]
    latest_row_c = cd[cd["date"] == cd["date"].max()].iloc[-1]

    ratio = latest_row_t["ratio"]
    c3 = latest_row_c["C3"]

    # 단순 룰
    if (ratio > 1.3) and (c3 < 3.0):
        return (
            f"최근 7일 훈련부하(TL7/TL28={ratio:.2f})가 평소보다 높은 편이고 "
            f"최근 컨디션(C3={c3:.2f})이 낮아서, "
            "다음 세션은 강도/시간을 줄이는 것을 고려해 보시는 게 좋을 것 같습니다."
        )
    elif (ratio < 0.7) and (c3 >= 3.5):
        return (
            f"최근 7일 훈련부하 비율이 {ratio:.2f}로 평소보다 낮지만 "
            f"컨디션(C3={c3:.2f})은 괜찮은 편이라, "
            "조금씩 훈련 강도를 올려도 무리는 아닐 수 있습니다."
        )
    else:
        return (
            f"훈련부하 비율은 {ratio:.2f}, 최근 컨디션 C3는 {c3:.2f} 정도로 "
            "현재 패턴은 크게 위험해 보이지는 않습니다. "
            "그래도 실제 말 상태와 수의사/조교 의견을 우선하셔야 합니다."
        )


# ---------- Streamlit UI ----------

def main():
    st.set_page_config(page_title="Horse Condition & Training Tracker", layout="wide")
    st.title("🐎 Horse Condition & Training Tracker (MVP)")

    init_data()
    horses = load_df(HORSE_FILE)
    sessions = load_df(SESS_FILE)
    conditions = load_df(COND_FILE)

    # --- 말 선택/추가 (사이드바) ---
    st.sidebar.header("말 선택 / 추가")

    # 말 추가
    with st.sidebar.expander("새 말 등록하기"):
        with st.form("add_horse"):
            name = st.text_input("이름")
            birth_year = st.number_input("출생연도", min_value=1980, max_value=2030, value=2016)
            sex = st.selectbox("성별", ["unknown", "mare", "gelding", "stallion"])
            breed = st.text_input("품종", value="unknown")
            discipline = st.text_input("용도 (jumping / dressage / etc.)", value="general")
            owner = st.text_input("소유자", value="")
            submitted = st.form_submit_button("등록")

            if submitted:
                if name.strip() == "":
                    st.warning("이름은 비워둘 수 없습니다.")
                else:
                    new_id = 1 if horses.empty else int(horses["horse_id"].max()) + 1
                    new_row = {
                        "horse_id": new_id,
                        "name": name,
                        "birth_year": int(birth_year),
                        "sex": sex,
                        "breed": breed,
                        "discipline": discipline,
                        "owner": owner,
                    }
                    horses = pd.concat([horses, pd.DataFrame([new_row])], ignore_index=True)
                    save_df(horses, HORSE_FILE)
                    st.success(f"{name} 등록 완료 (ID {new_id})")

    if horses.empty:
        st.info("먼저 사이드바에서 말을 하나 등록해 주세요.")
        return

    horse_name = st.sidebar.selectbox("말 선택", horses["name"].tolist())
    horse_id = int(horses[horses["name"] == horse_name]["horse_id"].iloc[0])
    st.subheader(f"선택된 말: **{horse_name}**")

    tabs = st.tabs(["기록 입력", "요약 & 분석"])

    # --- Tab 1: 기록 입력 ---
    with tabs[0]:
        col1, col2 = st.columns(2)

        # 훈련 세션 입력
        with col1:
            st.markdown("### 🏇 훈련 세션 기록")
            with st.form("session_form"):
                date_s = st.date_input("날짜", value=dt.date.today())
                session_type = st.selectbox("세션 타입", list(INTENSITY_MAP.keys()))
                duration = st.number_input("훈련 시간 (분)", min_value=0, max_value=300, value=40)
                intensity = st.slider("강도 (1~5)", min_value=1, max_value=5, value=3)
                notes_s = st.text_area("메모", height=80)
                submit_s = st.form_submit_button("훈련 세션 저장")

                if submit_s:
                    new_id = 1 if sessions.empty else int(sessions["session_id"].max()) + 1
                    new_row = {
                        "session_id": new_id,
                        "horse_id": horse_id,
                        "date": date_s.isoformat(),
                        "session_type": session_type,
                        "duration_min": int(duration),
                        "intensity": int(intensity),
                        "notes": notes_s,
                    }
                    sessions = pd.concat([sessions, pd.DataFrame([new_row])], ignore_index=True)
                    save_df(sessions, SESS_FILE)
                    st.success("훈련 세션이 저장되었습니다.")

        # 컨디션 입력
        with col2:
            st.markdown("### 🩺 컨디션 기록")
            with st.form("condition_form"):
                date_c = st.date_input("날짜 ", value=dt.date.today(), key="cond_date")
                mood = st.slider("기분 (1=매우 안 좋음, 5=매우 좋음)", 1, 5, 4)
                appetite = st.slider("식욕 (1=거의 안 먹음, 5=아주 잘 먹음)", 1, 5, 5)
                leg_swelling = st.checkbox("다리 부어 보임")
                lameness = st.checkbox("절뚝거림 있음")
                resp = st.number_input("운동 후 호흡 회복 시간 (분)", min_value=0.0, max_value=60.0, value=5.0)
                notes_c = st.text_area("메모", height=80, key="cond_notes")
                submit_c = st.form_submit_button("컨디션 저장")

                if submit_c:
                    new_id = 1 if conditions.empty else int(conditions["cond_id"].max()) + 1
                    new_row = {
                        "cond_id": new_id,
                        "horse_id": horse_id,
                        "date": date_c.isoformat(),
                        "mood": int(mood),
                        "appetite": int(appetite),
                        "leg_swelling": bool(leg_swelling),
                        "lameness": bool(lameness),
                        "respiration_recovery_min": float(resp),
                        "notes": notes_c,
                    }
                    conditions = pd.concat([conditions, pd.DataFrame([new_row])], ignore_index=True)
                    save_df(conditions, COND_FILE)
                    st.success("컨디션 기록이 저장되었습니다.")

    # --- Tab 2: 요약 & 분석 ---
    with tabs[1]:
        st.markdown("### 📈 요약 & 분석")

        train_daily = compute_training_load(sessions, horse_id)
        cond_daily = compute_condition_scores(conditions, horse_id)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 최근 훈련부하 (Training Load)")
            if train_daily.empty:
                st.info("이 말에 대한 훈련 기록이 아직 없습니다.")
            else:
                st.dataframe(train_daily.tail(10))
                st.line_chart(
                    train_daily.set_index("date")[["training_load", "TL7", "TL28"]]
                )

        with col2:
            st.markdown("#### 최근 컨디션 점수")
            if cond_daily.empty:
                st.info("이 말에 대한 컨디션 기록이 아직 없습니다.")
            else:
                st.dataframe(cond_daily.tail(10))
                st.line_chart(
                    cond_daily.set_index("date")[["cond_score", "C3"]]
                )

        st.markdown("### 🤔 간단 추천 (실험적인 룰)")
        rec = make_recommendation(train_daily, cond_daily)
        st.write(rec)
        st.caption("※ 이 추천은 단순한 수식 기반이라, 실제 판단은 항상 말 상태와 전문가 의견이 우선입니다.")


if __name__ == "__main__":
    main()
