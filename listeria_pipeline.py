# -*- coding: utf-8 -*-
"""
식약처 가상데이터 기반 리스테리아 검출 예측 모델 개발 및 운영
(인공지능모델운영 기말 과제) — CRISP-DM End-to-End 파이프라인

실행:  python listeria_pipeline.py --data synthetic_listeria_weather_3x.xlsx --out outputs
산출:  outputs/figures/*.png, outputs/metrics.json, outputs/*.csv, outputs/model/*.joblib

단계
  1) Data Understanding : 로드, 프로파일링, 라벨 생성
  2) Data Preparation   : 누수 컬럼 제거, 타입 변환, 결측 처리, 기상 결측 보간, 최근접 관측소 매칭
  3) Feature Eng.       : 시간·공간·계층 파생변수, 100일 기상 구간 통계(7/14/30/60/100일)
  4) Modeling           : LR / RF / XGBoost / LightGBM (1단계: 식품정보 단독, 2단계: +기후)
                          Optuna 튜닝, 하이브리드 DL(Dense + GRU)
  5) Evaluation         : threefold split (시간순 Train / Validation(TimeSeriesSplit 5-Fold) / Test 20%), PR-AUC 중심,
                          순열 중요도, 오분류 분석, 드리프트(PSI) 진단
"""
import argparse, json, os, random, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score, recall_score,
                             f1_score, accuracy_score, confusion_matrix, precision_recall_curve, roc_curve)
from sklearn.inspection import permutation_importance
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
import xgboost as xgb
import lightgbm as lgb
import optuna
import joblib

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s)
set_seed()

# ---------------------------------------------------------------- 한글 폰트
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NanumGothic" in f or "malgun" in f.lower():
        font_manager.fontManager.addfont(f)
cands = [f.name for f in font_manager.fontManager.ttflist if ("CJK" in f.name or "Nanum" in f.name or "Malgun" in f.name)]
if cands:
    plt.rcParams["font.family"] = sorted(set(cands), key=lambda n: ("KR" not in n, n))[0]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

PAL = {"neg": "#9AA5B1", "pos": "#D1495B", "a": "#2E86AB", "b": "#F18F01", "c": "#3B8B5A", "d": "#6C4AB6"}

# =============================================================== 1. DATA UNDERSTANDING
def load(path):
    lims = pd.read_excel(path, sheet_name="synthetic_listeria_lims_data")
    wx = pd.read_excel(path, sheet_name="synthetic_weather_daily_101d")
    return lims, wx


# =============================================================== 2. DATA PREPARATION
# 판정 결과를 직접 담고 있어 예측 시점에 알 수 없는 컬럼 → 반드시 제거 (Target Leakage)
LEAKAGE_COLS = ["judge_result", "result_value", "result_value_num", "judge_stdr", "judge_stdr_num"]
# 상수/중복 코드/표기 변형 → 정보 없음 또는 도메인 의미 없음
DROP_COLS = ["hazard_label", "data_source", "prdlst_code", "train_prdlst_code", "train_prdlst_code_2",
             "expr_iem_nm"]   # expr_iem_nm: 같은 균종의 표기 변형(4종) → 도메인 의미 없는 잡음으로 판단해 제외


def clean_lims(df):
    df = df.copy()
    df["y"] = (df["judge_result"] == "검출").astype(int)
    df["d"] = pd.to_datetime(df["mnfctur_de"])
    # 주소 → 시도/시군구
    parts = df["addr"].str.split()
    df["sido"] = parts.str[0]
    df["sgg"] = parts.str[0] + " " + parts.str[1]
    # 결측 자체가 의미를 갖는 컬럼은 결측 지시변수로 변환
    df["cmpny_missing"] = df["mnfctur_cmpny_nm"].isna().astype(int)
    df["ldong_missing"] = df["legal_dong_code"].isna().astype(int)
    keep = [c for c in df.columns if c not in LEAKAGE_COLS + DROP_COLS + ["mnfctur_cmpny_nm", "legal_dong_code"]]
    return df[keep]


def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


WX_VARS = ["avg_temp", "avg_humidity", "avg_solar_rad"]
LOOKBACK = 100


def prepare_weather(wx):
    """관측소별 완전 일자 격자 구성 → 결측일 시간 선형보간(양 끝은 최근접값)"""
    wx = wx.copy()
    wx["weather_date"] = pd.to_datetime(wx["weather_date"])
    st = wx[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
    st["station_id"] = np.arange(len(st))
    wx = wx.merge(st, on=["lat", "lon"])
    full_dates = pd.date_range(wx["weather_date"].min(), wx["weather_date"].max(), freq="D")
    frames, miss = [], {}
    for sid, g in wx.groupby("station_id"):
        g = g.drop_duplicates("weather_date").set_index("weather_date").reindex(full_dates)
        miss[int(sid)] = float(g["avg_temp"].isna().mean())
        g[WX_VARS] = g[WX_VARS].interpolate(method="time").ffill().bfill()
        g["station_id"] = sid
        frames.append(g)
    wxf = pd.concat(frames).rename_axis("weather_date").reset_index()
    return wxf, st, miss, full_dates


def match_station(df, st):
    D = haversine(df["lat"].values[:, None], df["lon"].values[:, None], st["lat"].values[None, :], st["lon"].values[None, :])
    df = df.copy()
    df["station_id"] = D.argmin(1)
    df["station_dist_km"] = D.min(1)
    return df


def build_sequences(df, wxf):
    """각 시료 기준일 d 의 D-100 … D-1 (시간순) 기상 3변수 시퀀스 [N, 100, 3]"""
    cube = {sid: g.set_index("weather_date")[WX_VARS] for sid, g in wxf.groupby("station_id")}
    seq = np.zeros((len(df), LOOKBACK, len(WX_VARS)), dtype=np.float32)
    for i, (sid, d) in enumerate(zip(df["station_id"].values, df["d"].values)):
        idx = pd.date_range(pd.Timestamp(d) - pd.Timedelta(days=LOOKBACK), periods=LOOKBACK, freq="D")
        seq[i] = cube[sid].reindex(idx).values
    return seq


# =============================================================== 3. FEATURE ENGINEERING
WINDOWS = [7, 14, 30, 60, 100]


def weather_features(seq):
    """seq: [N,100,3] (마지막 index = D-1, 가장 최근). 구간별 기후 통계 피처"""
    out = {}
    short = {"avg_temp": "t", "avg_humidity": "h", "avg_solar_rad": "s"}
    for j, v in enumerate(WX_VARS):
        x = seq[:, :, j]
        for w in WINDOWS:
            xw = x[:, -w:]
            k = f"{short[v]}_{w}d"
            out[f"{k}_mean"] = xw.mean(1)
            out[f"{k}_std"] = xw.std(1)
            out[f"{k}_max"] = xw.max(1)
            out[f"{k}_min"] = xw.min(1)
            out[f"{k}_dvol"] = np.abs(np.diff(xw, axis=1)).mean(1)   # 일별 변동성(평균 절대 일차분)
    t, h = seq[:, :, 0], seq[:, :, 1]
    # 도메인 피처: 리스테리아는 저온성(냉장온도 증식) + 고습 환경에서 생존·교차오염 위험 증가
    for w in [30, 100]:
        out[f"cold_days_{w}d"] = (t[:, -w:] <= 5).sum(1)            # 냉장 수준 저온일 수
        out[f"humid_days_{w}d"] = (h[:, -w:] >= 80).sum(1)          # 고습일 수
        out[f"cold_humid_days_{w}d"] = ((t[:, -w:] <= 5) & (h[:, -w:] >= 80)).sum(1)
    out["t_anom_7v100"] = t[:, -7:].mean(1) - t.mean(1)             # 최근 기온 이상치(최근 7일 - 100일 평균)
    out["h_anom_7v100"] = h[:, -7:].mean(1) - h.mean(1)
    out["t_x_h_30d"] = t[:, -30:].mean(1) * h[:, -30:].mean(1) / 100  # 기온×습도 상호작용
    out["t_slope_100d"] = np.polyfit(np.arange(LOOKBACK), t.T, 1)[0]  # 100일 기온 추세(°C/일)
    return pd.DataFrame(out)


def temporal_features(df):
    f = pd.DataFrame(index=df.index)
    m = df["d"].dt.month
    f["month"] = m
    f["month_sin"] = np.sin(2 * np.pi * m / 12)
    f["month_cos"] = np.cos(2 * np.pi * m / 12)
    f["quarter"] = df["d"].dt.quarter
    f["dow"] = df["d"].dt.dayofweek
    f["is_winter"] = m.isin([12, 1, 2]).astype(int)
    return f


CAT_LOW = ["train_prdlst_nm", "train_prdlst_nm_2", "src_route", "date_basis", "addr_source",
           "inspct_instt_code", "sido", "season"]
CAT_HIGH = ["prduct_nm", "sgg", "p3_x_sido", "p3_x_season"]   # 고카디널리티 → fold 내부 타깃 인코딩
# 식품유형별·지역별 '과거 검출률' (안내서 요구) — 저카디널리티지만 타깃 인코딩도 함께 제공
CAT_RATE = ["train_prdlst_nm_2", "sido"]
# 범주형 빈도 인코딩 (라벨 미사용이지만 학습 fold 분포로만 계산)
FREQ_COLS = ["prduct_nm", "sgg", "p3_x_sido", "inspct_instt_code", "train_prdlst_nm_2"]


class FreqEncoder(BaseEstimator, TransformerMixin):
    """범주 빈도(비율) 인코딩. fit 은 학습 fold 에서만 호출되므로 평가 데이터 분포가 유입되지 않음."""
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = {c: X[c].value_counts(normalize=True).to_dict() for c in X.columns}
        self.cols_ = list(X.columns); return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.cols_)
        return np.column_stack([X[c].map(self.maps_[c]).fillna(0.0).values for c in self.cols_]).astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array([f"freq_{c}" for c in self.cols_])


def base_table(df):
    X = df.copy()
    tf = temporal_features(X)
    X = pd.concat([X, tf], axis=1)
    X["season"] = X["month"].map({12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
                                  6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"})
    X["p3_x_sido"] = X["train_prdlst_nm_2"] + "|" + X["sido"]           # 식품유형×지역 상호작용
    X["p3_x_season"] = X["train_prdlst_nm_2"] + "|" + X["season"]      # 식품유형×계절 상호작용
    return X


# =============================================================== 3-1. CUSTOM TRANSFORMERS (BaseEstimator + TransformerMixin)
# 원시 LIMS 데이터프레임 → 모델 입력 피처 테이블까지의 모든 변환을 사용자 정의 클래스로 구현하고 Pipeline 으로 연결한다.
#  - BaseEstimator  : get_params / set_params / clone 지원 → GridSearch·Optuna·joblib 직렬화와 호환
#  - TransformerMixin: fit_transform 자동 제공
# 설계 원칙: 라벨을 쓰지 않고 행 단위로 결정되는 변환(아래 7종)은 분할 전에 적용해도 누수가 없으며,
#           학습 분포에 의존하는 변환(FreqEncoder, TargetEncoder, Imputer, Scaler)은 반드시 fold 내부 Pipeline 에 둔다.

class ColumnDropper(BaseEstimator, TransformerMixin):
    """타깃 누수 컬럼·무정보 컬럼 제거. 학습 시 컬럼 목록을 기억해 서빙 입력의 스키마 이상을 경고한다."""
    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(X.columns)
        return self

    def transform(self, X):
        missing = set(self.feature_names_in_) - set(X.columns) - set(self.columns or [])
        if missing:
            warnings.warn(f"[ColumnDropper] 학습 때 있던 컬럼이 입력에 없음: {sorted(missing)}")
        return X.drop(columns=[c for c in (self.columns or []) if c in X.columns])


class MissingFlagger(BaseEstimator, TransformerMixin):
    """결측 자체가 정보인 컬럼을 0/1 지시변수로 바꾸고 원본 컬럼은 제거 (예: 제조사명 결측)."""
    def __init__(self, mapping=None, drop_original=True):
        self.mapping = mapping
        self.drop_original = drop_original

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for src, dst in (self.mapping or {}).items():
            X[dst] = X[src].isna().astype(int)
        if self.drop_original:
            X = X.drop(columns=list((self.mapping or {}).keys()))
        return X


class AddressParser(BaseEstimator, TransformerMixin):
    """주소 문자열에서 시도·시군구 단위 공간 변수 추출."""
    def __init__(self, addr_col="addr"):
        self.addr_col = addr_col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        parts = X[self.addr_col].str.split()
        X["sido"] = parts.str[0]
        X["sgg"] = parts.str[0] + " " + parts.str[1]
        return X


class DateFeatures(BaseEstimator, TransformerMixin):
    """기준일에서 월 주기 인코딩(sin/cos), 분기, 요일, 겨울 여부, 계절 생성."""
    SEASON = {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
              6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}

    def __init__(self, date_col="mnfctur_de"):
        self.date_col = date_col

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["d"] = pd.to_datetime(X[self.date_col])
        m = X["d"].dt.month
        X["month"] = m
        X["month_sin"] = np.sin(2 * np.pi * m / 12)
        X["month_cos"] = np.cos(2 * np.pi * m / 12)
        X["quarter"] = X["d"].dt.quarter
        X["dow"] = X["d"].dt.dayofweek
        X["is_winter"] = m.isin([12, 1, 2]).astype(int)
        X["season"] = m.map(self.SEASON)
        return X


class InteractionFeatures(BaseEstimator, TransformerMixin):
    """범주형 교차 피처 (식품유형×지역, 식품유형×계절). pairs 를 바꾸면 임의의 교차를 추가할 수 있다."""
    def __init__(self, pairs=None, sep="|"):
        self.pairs = pairs
        self.sep = sep

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for name, (a, b) in (self.pairs or {}).items():
            X[name] = X[a].astype(str) + self.sep + X[b].astype(str)
        return X


class NearestStationMatcher(BaseEstimator, TransformerMixin):
    """시료 좌표와 기상 관측소 간 하버사인 최단거리 매칭. fit 은 관측소 좌표(라벨 무관)만 학습한다."""
    def __init__(self, weather_df=None):
        self.weather_df = weather_df

    def fit(self, X, y=None):
        self.stations_ = self.weather_df[["lat", "lon"]].drop_duplicates().reset_index(drop=True)
        self.stations_["station_id"] = np.arange(len(self.stations_))
        return self

    def transform(self, X):
        X = X.copy()
        D = haversine(X["lat"].values[:, None], X["lon"].values[:, None],
                      self.stations_["lat"].values[None, :], self.stations_["lon"].values[None, :])
        X["station_id"] = D.argmin(1)
        X["station_dist_km"] = D.min(1)
        return X


class WeatherWindowFeatures(BaseEstimator, TransformerMixin):
    """기준일 D-1 ~ D-lookback 기상 시계열 → 7/14/30/60/100일 구간 통계 + 도메인 피처.
    fit : 관측소별 완전 일자 격자 구성 및 결측일 시간 선형보간 (기상 테이블만 사용, 라벨 무관)
    transform : 시료별 시퀀스를 만들어 통계 피처를 붙인다.  sequences() 는 하이브리드 DL 용 3차원 배열 반환."""
    def __init__(self, weather_df=None, lookback=LOOKBACK, variables=tuple(WX_VARS)):
        self.weather_df = weather_df
        self.lookback = lookback
        self.variables = variables

    def fit(self, X, y=None):
        grid, _, miss, dates = prepare_weather(self.weather_df)
        self.grid_, self.missing_rate_, self.dates_ = grid, miss, dates
        self.cube_ = {sid: g.set_index("weather_date")[list(self.variables)] for sid, g in grid.groupby("station_id")}
        self.feature_names_ = list(weather_features(np.zeros((1, self.lookback, len(self.variables)), dtype=np.float32)).columns)
        return self

    def sequences(self, X):
        seq = np.zeros((len(X), self.lookback, len(self.variables)), dtype=np.float32)
        for i, (sid, d) in enumerate(zip(X["station_id"].values, X["d"].values)):
            idx = pd.date_range(pd.Timestamp(d) - pd.Timedelta(days=self.lookback), periods=self.lookback, freq="D")
            seq[i] = self.cube_[sid].reindex(idx).values
        if np.isnan(seq).any():
            raise ValueError("[WeatherWindowFeatures] 기상 범위 밖의 기준일이 있음 — 기상 테이블을 갱신 후 다시 fit 하세요.")
        return seq

    def transform(self, X):
        W = weather_features(self.sequences(X)); W.index = X.index
        return pd.concat([X, W], axis=1)


def build_feature_pipeline(weather_df):
    """원시 LIMS 행 → 피처 테이블. 7개 사용자 정의 변환기를 순서대로 연결."""
    return Pipeline([
        ("drop_leakage", ColumnDropper(columns=LEAKAGE_COLS + DROP_COLS)),
        ("missing_flags", MissingFlagger(mapping={"mnfctur_cmpny_nm": "cmpny_missing", "legal_dong_code": "ldong_missing"})),
        ("address", AddressParser()),
        ("dates", DateFeatures()),
        ("interactions", InteractionFeatures(pairs={"p3_x_sido": ("train_prdlst_nm_2", "sido"),
                                                    "p3_x_season": ("train_prdlst_nm_2", "season")})),
        ("station", NearestStationMatcher(weather_df=weather_df)),
        ("weather", WeatherWindowFeatures(weather_df=weather_df)),
    ])


class RiskGradeClassifier(BaseEstimator, ClassifierMixin):
    """서빙용 래퍼: (피처 Pipeline + 학습된 모델 Pipeline) 과 운영 임계값을 하나의 객체로 묶는다.
    원시 LIMS 행을 넣으면 검출 확률(predict_proba), 0/1 판정(predict), '우선 검사/일반 검사' 등급(grade)을 반환."""
    def __init__(self, pipeline=None, threshold=0.5):
        self.pipeline = pipeline
        self.threshold = threshold

    def fit(self, X, y):
        self.pipeline.fit(X, y); self.classes_ = np.array([0, 1]); return self

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    def grade(self, X):
        return np.where(self.predict(X) == 1, "우선 검사", "일반 검사")


NUM_STAGE1 = ["lat", "lon", "month_sin", "month_cos", "quarter", "dow", "is_winter",
              "cmpny_missing", "ldong_missing"]


def make_preprocessor(num_cols, scale=False):
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), CAT_LOW),
        # sklearn TargetEncoder: fit_transform 시 내부 교차적합(cv=5)으로 자기 라벨 누수를 방지하고,
        # Pipeline 안에 있으므로 CV의 각 Train Fold 에서만 학습됨 (검증·테스트 라벨 미유입)
        ("te", TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=SEED), CAT_HIGH + CAT_RATE),
        ("freq", FreqEncoder(), FREQ_COLS),
    ], remainder="drop", verbose_feature_names_out=True)


# =============================================================== 4. MODELS
def model_zoo(pos_weight):
    return {
        "LogisticRegression": (LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000, random_state=SEED), True),
        "RandomForest": (RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features="sqrt",
                                                class_weight="balanced_subsample", n_jobs=-1, random_state=SEED), False),
        "XGBoost": (xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8,
                                      colsample_bytree=0.6, min_child_weight=3, reg_lambda=2.0,
                                      scale_pos_weight=pos_weight, eval_metric="aucpr", random_state=SEED,
                                      n_jobs=-1, verbosity=0), False),
        "LightGBM": (lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=2.0,
                                        scale_pos_weight=pos_weight, random_state=SEED, verbose=-1), False),
    }


def cv_oof(pipe_factory, X, y, groups=None, n_splits=5):
    """groups 가 주어지면 StratifiedGroupKFold: 같은 기준일(=같은 로트의 복제 시료·같은 기상 창)이
    학습/검증 fold 에 동시에 들어가지 않도록 차단. groups=None 이면 일반 StratifiedKFold(누수 시연용)."""
    if groups is None:
        splits = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X, y)
    else:
        splits = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X, y, groups)
    oof = np.zeros(len(y)); fold_ap, fold_auc = [], []
    for tr, va in splits:
        p = pipe_factory(); p.fit(X.iloc[tr], y[tr])
        oof[va] = p.predict_proba(X.iloc[va])[:, 1]
        fold_ap.append(average_precision_score(y[va], oof[va])); fold_auc.append(roc_auc_score(y[va], oof[va]))
    return oof, np.array(fold_ap), np.array(fold_auc)


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    i = np.nanargmax(f1[:-1]); return float(th[i])


def recall_threshold(y, p, target=0.80):
    """OOF 기준 재현율 ≥ target 을 만족하는 가장 높은 임계값 (운영용 '안전 우선' 임계값)"""
    pr, rc, th = precision_recall_curve(y, p)
    ok = np.where(rc[:-1] >= target)[0]
    return float(th[ok.max()]) if len(ok) else float(th[0])


def metrics_at(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(threshold=round(thr, 4), accuracy=accuracy_score(y, yhat), precision=precision_score(y, yhat, zero_division=0),
                recall=recall_score(y, yhat), f1=f1_score(y, yhat), roc_auc=roc_auc_score(y, p),
                pr_auc=average_precision_score(y, p), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


# ---------------------------------------------------------------- Hybrid DL (Dense + GRU)
def run_hybrid(Xtab_tr, seq_tr, y_tr, g_tr, Xtab_te, seq_te, seeds=(0, 1, 2), epochs=80, inner=None):
    import torch, torch.nn as nn
    torch.set_num_threads(1)

    class Hybrid(nn.Module):
        def __init__(self, n_tab, n_wx):
            super().__init__()
            self.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 32), nn.ReLU())
            self.gru = nn.GRU(n_wx, 32, batch_first=True)
            self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
        def forward(self, xt, xs):
            _, h = self.gru(xs)
            return self.head(torch.cat([self.tab(xt), h[-1]], 1)).squeeze(1)

    # 시퀀스 표준화: Train 통계로만 (누수 방지)
    mu = seq_tr.reshape(-1, seq_tr.shape[2]).mean(0); sd = seq_tr.reshape(-1, seq_tr.shape[2]).std(0) + 1e-6
    S_tr, S_te = (seq_tr - mu) / sd, (seq_te - mu) / sd
    preds, val_aps, vy, vp = [], [], [], []
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        # 내부 검증 분할도 기준일 그룹 단위 (약 1/6)
        if inner is not None:                    # 시계열: 학습 구간의 가장 최근 블록을 검증(조기종료)용으로 사용
            itr, iva = inner
        else:
            itr, iva = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=s).split(Xtab_tr, y_tr, g_tr))
        T = lambda a: torch.tensor(a, dtype=torch.float32)
        xt_tr, xs_tr, yt = T(Xtab_tr[itr]), T(S_tr[itr]), T(y_tr[itr])
        xt_va, xs_va = T(Xtab_tr[iva]), T(S_tr[iva])
        model = Hybrid(Xtab_tr.shape[1], S_tr.shape[2])
        posw = torch.tensor((1 - y_tr[itr].mean()) / y_tr[itr].mean())
        lossf = nn.BCEWithLogitsLoss(pos_weight=posw)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        best, best_state, wait = -1, None, 0
        for ep in range(epochs):
            model.train(); perm = torch.randperm(len(yt))
            for b in range(0, len(yt), 64):
                ix = perm[b:b + 64]; opt.zero_grad()
                loss = lossf(model(xt_tr[ix], xs_tr[ix]), yt[ix]); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pv = torch.sigmoid(model(xt_va, xs_va)).numpy()
            ap = average_precision_score(y_tr[iva], pv)
            if ap > best:
                best, wait = ap, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= 12: break     # Early stopping (patience 12)
        model.load_state_dict(best_state); model.eval(); val_aps.append(best)
        with torch.no_grad():
            preds.append(torch.sigmoid(model(T(Xtab_te), T(S_te))).numpy())
            vp.append(torch.sigmoid(model(xt_va, xs_va)).numpy()); vy.append(y_tr[iva])
    # 임계값: 내부 검증 예측(테스트 라벨 미사용)에서 F1 최적값
    thr = best_f1_threshold(np.concatenate(vy), np.concatenate(vp))
    return np.mean(preds, 0), val_aps, thr


def psi(a, b, bins=10):
    """Population Stability Index (a: 기준 분포, b: 비교 분포)"""
    q = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    q[0], q[-1] = -np.inf, np.inf
    pa = np.histogram(a, q)[0] / len(a); pb = np.histogram(b, q)[0] / len(b)
    pa, pb = np.clip(pa, 1e-4, None), np.clip(pb, 1e-4, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


# =============================================================== TIME-SERIES SPLIT (BaseEstimator)
class DateBlockTimeSeriesSplit(BaseEstimator):
    """sklearn TimeSeriesSplit 을 '날짜 단위'로 적용하는 사용자 정의 CV 분할기.
    같은 기준일의 시료(같은 로트의 복제본)가 학습·검증 양쪽에 나뉘지 않도록 고유 날짜를 시간순으로 나눈 뒤 행으로 펼친다.
    확장 윈도우: fold k 는 과거 전체로 학습하고 바로 다음 기간으로 검증한다."""
    def __init__(self, n_splits=5, date_col="d"):
        self.n_splits = n_splits
        self.date_col = date_col

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        from sklearn.model_selection import TimeSeriesSplit
        d = pd.to_datetime(X[self.date_col]).values
        ud = np.sort(np.unique(d))
        for a, b in TimeSeriesSplit(n_splits=self.n_splits).split(ud):
            yield np.where(np.isin(d, ud[a]))[0], np.where(np.isin(d, ud[b]))[0]


def threefold_time_split(X, date_col="d", test_frac=0.2):
    """threefold split: 시간순 마지막 test_frac(날짜 기준)를 Test 로 분리. 나머지(Train)는 TimeSeriesSplit 으로 Train/Validation 반복."""
    ud = np.sort(X[date_col].unique()); cut = ud[int(len(ud) * (1 - test_frac))]
    return np.where(X[date_col] < cut)[0], np.where(X[date_col] >= cut)[0], pd.Timestamp(cut)


def ts_oof(factory, X, y, splits):
    """시계열 CV: 각 fold 의 검증 구간 예측을 모은 OOF (검증에 한 번도 쓰이지 않은 초기 구간은 NaN)."""
    oof = np.full(len(y), np.nan); fold_ap = []
    for tr, va in splits:
        p = factory(); p.fit(X.iloc[tr], y[tr]); oof[va] = p.predict_proba(X.iloc[va])[:, 1]
        fold_ap.append(average_precision_score(y[va], oof[va]) if y[va].sum() > 0 else np.nan)
    m = ~np.isnan(oof)
    return oof, np.array(fold_ap), float(average_precision_score(y[m], oof[m])), float(roc_auc_score(y[m], oof[m]))


# =============================================================== MAIN
def main(data_path, out, n_trials=30):
    os.makedirs(f"{out}/model", exist_ok=True)
    R = {}
    from scipy.stats import mannwhitneyu, chi2_contingency

    # ---------- 1. Data understanding
    lims_raw, wx_raw = load(data_path)
    R["raw_shape"] = {"lims": list(lims_raw.shape), "weather": list(wx_raw.shape)}
    R["missing_rate"] = lims_raw.isna().mean().round(4)[lambda s: s > 0].to_dict()
    R["dup_rows"] = int(lims_raw.duplicated().sum())
    R["leak_check"] = pd.crosstab(lims_raw["result_value"], lims_raw["judge_result"]).to_dict()
    R["weather_outliers_iqr"] = {c: int(((wx_raw[c] < wx_raw[c].quantile(.25) - 1.5 * (wx_raw[c].quantile(.75) - wx_raw[c].quantile(.25))) |
                                         (wx_raw[c] > wx_raw[c].quantile(.75) + 1.5 * (wx_raw[c].quantile(.75) - wx_raw[c].quantile(.25)))).sum())
                                 for c in WX_VARS}

    # ---------- 2. Preparation + 3. Feature engineering (사용자 정의 변환기 Pipeline)
    y_raw = (lims_raw["judge_result"] == "검출").astype(int).values
    feat_pipe = build_feature_pipeline(wx_raw)
    X = feat_pipe.fit_transform(lims_raw); X["y"] = y_raw
    wstep = feat_pipe.named_steps["weather"]
    seq = wstep.sequences(X)
    # 시간순 정렬 (같은 날짜 안에서는 원래 순서 유지)
    order = np.argsort(X["d"].values, kind="stable")
    X, seq, lims_sorted = X.iloc[order].reset_index(drop=True), seq[order], lims_raw.iloc[order].reset_index(drop=True)
    y = X["y"].values
    WX_COLS = list(wstep.feature_names_) + ["station_dist_km"]
    stages = {"S1_식품단독": NUM_STAGE1, "S2_기후결합": NUM_STAGE1 + WX_COLS}
    R["n"], R["pos"], R["pos_rate"] = int(len(X)), int(y.sum()), float(y.mean())
    R["n_weather_features"] = len(WX_COLS)
    R["feature_pipeline_steps"] = [f"{n}: {type(t).__name__}" for n, t in feat_pipe.steps]

    # 로트(기준일×제품) 진단과 연관성 검정
    X["lot"] = X["mnfctur_de"].astype(str) + "|" + X["prduct_nm"]
    LOT = X.groupby("lot").agg(y=("y", "max"), p3=("train_prdlst_nm_2", "first"), m=("month", "first"),
                               t30=("t_30d_mean", "mean"), h30=("h_30d_mean", "mean"))
    R["lot_diag"] = {"n_lots": int(len(LOT)), "pos_lots": int(LOT.y.sum()),
                     "label_consistent_lots": float((X.groupby("lot")["y"].nunique() == 1).mean())}
    R["assoc_tests"] = [
        {"var": "식품유형", "sample_p": float(chi2_contingency(pd.crosstab(X.train_prdlst_nm_2, X.y))[1]), "lot_p": float(chi2_contingency(pd.crosstab(LOT.p3, LOT.y))[1])},
        {"var": "월", "sample_p": float(chi2_contingency(pd.crosstab(X.month, X.y))[1]), "lot_p": float(chi2_contingency(pd.crosstab(LOT.m, LOT.y))[1])},
        {"var": "30일 평균기온", "sample_p": float(mannwhitneyu(X.t_30d_mean[y == 1], X.t_30d_mean[y == 0]).pvalue), "lot_p": float(mannwhitneyu(LOT.t30[LOT.y == 1], LOT.t30[LOT.y == 0]).pvalue)},
        {"var": "30일 평균습도", "sample_p": float(mannwhitneyu(X.h_30d_mean[y == 1], X.h_30d_mean[y == 0]).pvalue), "lot_p": float(mannwhitneyu(LOT.h30[LOT.y == 1], LOT.h30[LOT.y == 0]).pvalue)}]
    print(pd.DataFrame(R["assoc_tests"]).round(4).to_string(), flush=True)

    # ---------- 4. threefold split: Train(→ TimeSeriesSplit Train/Validation) / Test
    idx_tr, idx_te, cut = threefold_time_split(X)
    Xtr, Xte, ytr, yte = X.iloc[idx_tr].reset_index(drop=True), X.iloc[idx_te].reset_index(drop=True), y[idx_tr], y[idx_te]
    splitter = DateBlockTimeSeriesSplit(n_splits=5, date_col="d")
    splits = list(splitter.split(Xtr))
    assert Xtr.d.max() < Xte.d.min()
    R["split"] = {"test_cutoff": str(cut.date()),
                  "train": {"n": len(Xtr), "pos": int(ytr.sum()), "from": str(Xtr.d.min().date()), "to": str(Xtr.d.max().date())},
                  "test": {"n": len(Xte), "pos": int(yte.sum()), "from": str(Xte.d.min().date()), "to": str(Xte.d.max().date())},
                  "folds": [{"fold": k + 1, "train_n": len(a), "train_pos": int(ytr[a].sum()), "val_n": len(b), "val_pos": int(ytr[b].sum()),
                             "val_from": str(Xtr.d.iloc[b].min().date()), "val_to": str(Xtr.d.iloc[b].max().date()),
                             "train_to": str(Xtr.d.iloc[a].max().date())} for k, (a, b) in enumerate(splits)]}
    print(json.dumps(R["split"], ensure_ascii=False, indent=1), flush=True)
    posw = float((1 - ytr.mean()) / ytr.mean())
    results, store = [], {}

    def record(sname, mname, factory, params=None):
        oof, fap, cv_ap, cv_auc = ts_oof(factory, Xtr, ytr, splits)
        m_ = ~np.isnan(oof); thr = best_f1_threshold(ytr[m_], oof[m_])          # 임계값: 검증(Validation) 구간에서 선택
        pipe = factory(); pipe.fit(Xtr, ytr); pte = pipe.predict_proba(Xte)[:, 1]   # 전체 Train 으로 재학습 → Test 평가
        met = metrics_at(yte, pte, thr)
        results.append({"stage": sname, "model": mname, "val_pr_auc": cv_ap, "val_roc_auc": cv_auc,
                        "val_fold_pr_auc": [None if np.isnan(v) else round(float(v), 4) for v in fap],
                        **{f"test_{k}": v for k, v in met.items()}, "params": params})
        store[(sname, mname)] = dict(pipe=pipe, pte=pte, thr=thr, oof=oof, factory=factory)
        print(f"{sname:10s} {mname:26s} VAL PR-AUC {cv_ap:.3f} ROC {cv_auc:.3f} | TEST PR-AUC {met['pr_auc']:.3f} ROC {met['roc_auc']:.3f} "
              f"P {met['precision']:.3f} R {met['recall']:.3f} F1 {met['f1']:.3f}", flush=True)

    for sname, num_cols in stages.items():
        for mname, (est, scale) in model_zoo(posw).items():
            record(sname, mname, lambda est=est, scale=scale, num_cols=num_cols: Pipeline(
                [("prep", make_preprocessor(num_cols, scale)), ("clf", clone_est(est))]))
        # Optuna 튜닝: 목적함수 = 시계열 Validation 구간 PR-AUC (Parameter selection)
        def xgb_build(t):
            spw = posw * t.suggest_float("spw_mult", 0.3, 1.0)
            return xgb.XGBClassifier(n_estimators=t.suggest_int("n_estimators", 150, 700, step=50),
                                     learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
                                     max_depth=t.suggest_int("max_depth", 2, 5),
                                     min_child_weight=t.suggest_float("min_child_weight", 1, 10, log=True),
                                     subsample=t.suggest_float("subsample", 0.6, 1.0),
                                     colsample_bytree=t.suggest_float("colsample_bytree", 0.3, 0.9),
                                     reg_lambda=t.suggest_float("reg_lambda", 0.5, 20, log=True),
                                     gamma=t.suggest_float("gamma", 0, 3), scale_pos_weight=spw,
                                     eval_metric="aucpr", random_state=SEED, n_jobs=-1, verbosity=0), False
        def lr_build(t):
            return LogisticRegression(C=t.suggest_float("C", 1e-3, 10, log=True), l1_ratio=t.suggest_categorical("l1_ratio", [0.0, 1.0]),
                                      solver="saga", class_weight="balanced", max_iter=4000, random_state=SEED), True
        def rf_build(t):
            return RandomForestClassifier(n_estimators=t.suggest_int("n_estimators", 200, 500, step=100),
                                          max_depth=t.suggest_categorical("max_depth", [4, 8, 12, None]),
                                          min_samples_leaf=t.suggest_int("min_samples_leaf", 2, 30, log=True),
                                          max_features=t.suggest_categorical("max_features", ["sqrt", 0.2, 0.4]),
                                          class_weight=t.suggest_categorical("class_weight", ["balanced", "balanced_subsample"]),
                                          n_jobs=-1, random_state=SEED), False
        for tname, build, nt in (("LogisticRegression_Optuna", lr_build, max(8, n_trials // 2)),
                                 ("RandomForest_Optuna", rf_build, max(6, n_trials // 3)),
                                 ("XGBoost_Optuna", xgb_build, n_trials)):
            def obj(trial, build=build, num_cols=num_cols):
                est, scale = build(trial)
                return ts_oof(lambda: Pipeline([("prep", make_preprocessor(num_cols, scale)), ("clf", est)]), Xtr, ytr, splits)[2]
            st_ = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
            st_.optimize(obj, n_trials=nt)
            est, scale = build(optuna.trial.FixedTrial(st_.best_params))
            record(sname, tname, lambda est=est, scale=scale, num_cols=num_cols: Pipeline(
                [("prep", make_preprocessor(num_cols, scale)), ("clf", clone_est(est))]), st_.best_params)

    # 하이브리드 DL (Dense + GRU): 조기종료 검증 = 가장 최근 시계열 fold 의 Validation 구간
    prep_dl = make_preprocessor(NUM_STAGE1, scale=True).fit(Xtr, ytr)
    Ttr, Tte = prep_dl.transform(Xtr).astype(np.float32), prep_dl.transform(Xte).astype(np.float32)
    sc = StandardScaler().fit(Ttr); Ttr, Tte = sc.transform(Ttr).astype(np.float32), sc.transform(Tte).astype(np.float32)
    p_dl, val_aps, thr_dl = run_hybrid(Ttr, seq[idx_tr], ytr, None, Tte, seq[idx_te], inner=splits[-1])
    met = metrics_at(yte, p_dl, thr_dl)
    results.append({"stage": "S3_하이브리드DL", "model": "Dense+GRU", "val_pr_auc": float(np.mean(val_aps)), "val_roc_auc": None,
                    "val_fold_pr_auc": None, **{f"test_{k}": v for k, v in met.items()}, "params": None})
    store[("S3_하이브리드DL", "Dense+GRU")] = dict(pte=p_dl, thr=thr_dl)
    print(f"Hybrid DL VAL PR-AUC {np.mean(val_aps):.3f} | TEST PR-AUC {met['pr_auc']:.3f} ROC {met['roc_auc']:.3f} R {met['recall']:.3f}", flush=True)

    res = pd.DataFrame(results)
    res.drop(columns=["params", "val_fold_pr_auc"]).to_csv(f"{out}/model_comparison.csv", index=False, encoding="utf-8-sig")
    R["results"] = json.loads(res.to_json(orient="records", force_ascii=False))

    # ---------- 최종 모델 선정: Validation PR-AUC 최고 (Test 는 마지막 평가에만 사용)
    ml = res[res.stage != "S3_하이브리드DL"].sort_values("val_pr_auc", ascending=False)
    best = ml.iloc[0]; key = (best.stage, best.model); F = store[key]
    order_ = np.argsort(-F["pte"])
    R["final"] = {"stage": key[0], "model": key[1], "test": metrics_at(yte, F["pte"], F["thr"]),
                  "capture": {f"top{int(k*100)}": float(yte[order_[: int(len(order_) * k)]].sum() / yte.sum()) for k in (0.1, 0.2, 0.3)},
                  "test_base_rate": float(yte.mean())}

    # 참고: 같은 최종 모델 설정을 무작위 Stratified K-Fold 로 평가하면? (로트 복제 누수 크기 확인)
    _, fap_rand, _ = cv_oof(F["factory"], Xtr, ytr, None)
    R["random_kfold_reference"] = {"model": f"{key[0]} {key[1]}", "random_kfold_pr_auc": float(fap_rand.mean()),
                                   "timeseries_val_pr_auc": float(best.val_pr_auc)}
    # 2단계 결합 효과: 단계별 최고 모델 비교
    R["stage_best"] = {s: res[res.stage == s].sort_values("val_pr_auc", ascending=False).iloc[0][["model", "val_pr_auc", "test_pr_auc"]].to_dict()
                       for s in res.stage.unique()}

    # 순열 중요도 (Test)
    pi = permutation_importance(F["pipe"], Xte, yte, scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=1)
    used = stages.get(key[0], NUM_STAGE1) + CAT_LOW + CAT_HIGH + CAT_RATE + FREQ_COLS
    imp = pd.DataFrame({"feature": Xte.columns, "imp": pi.importances_mean, "sd": pi.importances_std})
    imp = imp[imp.feature.isin(used)].drop_duplicates("feature").sort_values("imp", ascending=False)
    imp["group"] = np.where(imp.feature.isin(WX_COLS), "기상", "식품·공간·시간")
    imp.to_csv(f"{out}/permutation_importance.csv", index=False, encoding="utf-8-sig")
    R["perm_group"] = imp.groupby("group")["imp"].apply(lambda s: s.clip(lower=0).sum()).round(5).to_dict()
    R["perm_top10"] = imp.head(10).round(5).to_dict("records")

    # 오분류 분석 (Test)
    te = Xte.copy(); te["p"] = F["pte"]; te["pred"] = (F["pte"] >= F["thr"]).astype(int)
    te["type"] = np.select([(te.y == 1) & (te.pred == 1), (te.y == 1) & (te.pred == 0), (te.y == 0) & (te.pred == 1)], ["TP", "FN", "FP"], "TN")
    R["error"] = {"by_p3": pd.crosstab(te.train_prdlst_nm_2, te.type).to_dict("index"),
                  "by_month": pd.crosstab(te.month, te.type).to_dict("index"),
                  "mean_prob_by_type": te.groupby("type")["p"].mean().round(4).to_dict()}
    te[["d", "lot", "train_prdlst_nm_2", "prduct_nm", "sido", "season", "p", "y", "type"]].to_csv(f"{out}/test_predictions.csv", index=False, encoding="utf-8-sig")
    # 테스트용 각 모델 예측 (PR 곡선용)
    pd.DataFrame({f"{s}|{m}": v["pte"] for (s, m), v in store.items()} | {"y": yte}).to_csv(f"{out}/test_scores_all_models.csv", index=False)

    # 서빙 아티팩트: 원시 LIMS 행 → 확률·등급
    serving = RiskGradeClassifier(pipeline=Pipeline([("features", feat_pipe), ("model", F["pipe"])]), threshold=F["thr"])
    serving.classes_ = np.array([0, 1])
    p_raw = serving.predict_proba(lims_sorted.iloc[idx_te].drop(columns=["judge_result"]))[:, 1]
    R["serving_check"] = {"max_abs_diff": float(np.max(np.abs(p_raw - F["pte"]))), "flagged": int((p_raw >= F["thr"]).sum())}
    joblib.dump(serving, f"{out}/model/listeria_serving_pipeline.joblib")
    with open(f"{out}/metrics.json", "w", encoding="utf-8") as fp:
        json.dump(R, fp, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("FINAL:", json.dumps(R["final"], ensure_ascii=False), flush=True)
    print("DONE", flush=True)
    return R


def clone_est(est):
    from sklearn.base import clone
    return clone(est)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="synthetic_listeria_weather_3x.xlsx")
    ap.add_argument("--out", default="outputs_ts")
    ap.add_argument("--trials", type=int, default=30)
    a = ap.parse_args()
    main(a.data, a.out, a.trials)
