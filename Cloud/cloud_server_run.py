"""
cloud_server_run.py
======================
Cloud Server (Layer 4) - chay tren PC ca nhan dong vai tro Cloud.

VI TRI FILE: dat CUNG CAP voi main.py trong C:\\agent_rag\\agent_rag\\ de import
duoc `from agent.orchestrator import run_agent` (relative import trong agent/
can chay dung tu package goc nay).

CAI DAT:
    pip install fastapi uvicorn firebase-admin torch requests --break-system-packages
    (torch: cai ban co CUDA dung driver GPU, xem pytorch.org/get-started/locally)
    (faiss-cpu, sentence-transformers: da can cho agent/rag.py, chac da cai roi
     tu luc build/eval Agent+Chatbot)

CHAY:
    python cloud_server_run.py

*** TODO bat buoc dien truoc khi chay (tim "TODO" trong CONFIG ben duoi) ***
    1. LSTM_MODEL_PATH   - duong dan that toi lstm_forecaster.pth
    2. FIREBASE_CRED_PATH - duong dan toi file key Firebase (firebase-key.json)
       Neu chua co / chua muon dung Firebase ngay, de nguyen None - code se
       CHI luu SQLite cuc bo, bo qua Firestore (khong crash).
"""

import os
import sys
import json
import math
import time
import socket
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ============================================================
# CONFIG - TODO: dien duong dan that
# ============================================================

BASE_DIR = Path(__file__).parent

LSTM_MODEL_PATH = BASE_DIR / "lstm_forecaster.pth"  # TODO: sua duong dan that
FIREBASE_CRED_PATH = BASE_DIR / "firebase-key.json"

DB_PATH = BASE_DIR / "cloud_data.db"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LSTM_WINDOW = 60   # 60 mau (1 mau/phut) - dung theo notebook train LSTM
FIRESTORE_RETRY_INTERVAL_SEC = 30

# Bang nguong dung de GAN NHAN GRU - doc tu labeling_config.json (CUNG file voi notebook 03_Labeling_v2,
# Edge_system.py va notebook train GRU) de ca he thong dung CHUNG 1 cong thuc gan nhan.
# Forecast Risk Evaluator PHAI dung dung bang nay (KHONG dung data/threshold.json, vi
# threshold.json la bang khac, danh cho Agent tra cuu/giai thich, khong phai
# bang dung de train model) de nhat quan voi cach GRU da hoc.
# [V2] Dat labeling_config.json CANH cloud_server_run.py. Thieu file -> dung bang mac dinh V2 ben duoi (co canh bao).
LABELING_CONFIG_PATH = BASE_DIR / "labeling_config.json"
_DEFAULT_LABELING_CONFIG = {
    "version": "v2-default",
    "thresholds": {
        "AirTemp":      {"optimal": [15, 29], "warn_low": 12, "warn_high": 31},
        "SoilTemp":     {"optimal": [20, 30], "warn_low": 17, "warn_high": 33},
        "AirHumidity":  {"optimal": [60, 85], "warn_low": 55, "warn_high": 92},
        "SoilHumidity": {"optimal": [18, 60], "warn_low": 12, "warn_high": 70},
        "pH":           {"optimal": [5.5, 6.5], "warn_low": 5.2, "warn_high": 6.8},
    },
    "weights": {"AirTemp": 1.0, "SoilTemp": 1.0, "AirHumidity": 0.5, "SoilHumidity": 1.5, "pH": 1.0},
    "normal_max": 2.0,
    "warning_max": 4.0,
}


def _load_labeling_config() -> dict:
    if LABELING_CONFIG_PATH.exists():
        with open(LABELING_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        print(f"[LABELING] Da load {LABELING_CONFIG_PATH} (phien ban {cfg.get('version')}, "
              f"can nhan {cfg['normal_max']}/{cfg['warning_max']})")
        return cfg
    print(f"[LABELING][CANH BAO] Khong thay {LABELING_CONFIG_PATH} -> dung bang mac dinh V2. "
          f"Nen chep labeling_config.json (tu notebook gan nhan) canh cloud_server_run.py.")
    return _DEFAULT_LABELING_CONFIG


_LCFG = _load_labeling_config()
LABELING_THRESHOLD = {
    k: {"optimal": tuple(v["optimal"]), "warn_low": v["warn_low"], "warn_high": v["warn_high"]}
    for k, v in _LCFG["thresholds"].items()
}
LABELING_WEIGHTS = dict(_LCFG["weights"])
HEALTHSCORE_NORMAL_MAX = _LCFG["normal_max"]      # Normal  : HealthScore <= normal_max
HEALTHSCORE_WARNING_MAX = _LCFG["warning_max"]    # Warning : normal_max < HealthScore <= warning_max, con lai Danger

# Import agent/chatbot co san - can chay tu dung thu muc goc agent_rag
AGENT_RAG_ROOT = BASE_DIR  # TODO: sua neu file nay khong nam cung cap main.py
sys.path.insert(0, str(AGENT_RAG_ROOT))
try:
    from agent.orchestrator import run_agent
    from chatbot.chat import ask as chatbot_ask
    AGENT_AVAILABLE = True
except ImportError as e:
    print(f"[CANH BAO] Khong import duoc agent/chatbot: {e}")
    print("           Kiem tra AGENT_RAG_ROOT co dung khong. Cac endpoint /agent, /chat se tra loi loi.")
    AGENT_AVAILABLE = False

try:
    import firebase_admin
    from firebase_admin import credentials, firestore
except ImportError:
    firebase_admin = None
    print("[CANH BAO] Chua cai firebase-admin -> pip install firebase-admin --break-system-packages")


# ============================================================
# 1. FIRESTORE + SQLITE (buffer LSTM + hang doi retry)
# ============================================================

_firestore_db = None


def init_firestore():
    global _firestore_db
    if firebase_admin is None or FIREBASE_CRED_PATH is None:
        print("[FIRESTORE] Bo qua (chua cau hinh FIREBASE_CRED_PATH) - chi luu SQLite cuc bo.")
        return
    try:
        cred = credentials.Certificate(str(FIREBASE_CRED_PATH))
        firebase_admin.initialize_app(cred)
        _firestore_db = firestore.client()
        print("[FIRESTORE] Da ket noi thanh cong.")
    except Exception as e:
        print(f"[CANH BAO] Khong ket noi duoc Firestore: {e}")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sensor_raw (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            light REAL, air_temp REAL, air_humidity REAL,
            soil_temp REAL, soil_humidity REAL, ph REAL,
            n REAL, p REAL, k REAL, ec REAL, battery_voltage REAL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS firestore_retry_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            collection TEXT NOT NULL,
            doc_data TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def firestore_write(collection: str, data: dict):
    """Ghi Firestore; neu that bai (mat mang/chua cau hinh) -> xep vao hang
    doi SQLite de thread nen gui lai sau. KHONG bao gio raise loi ra ngoai -
    endpoint goi ham nay luon tra ve 200 cho Edge du Firestore co van de."""
    payload = json.dumps(data, ensure_ascii=False, default=str)
    if _firestore_db is not None:
        try:
            _firestore_db.collection(collection).add(data)
            return
        except Exception as e:
            print(f"[FIRESTORE] Ghi that bai ({e}), xep vao hang doi retry.")
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO firestore_retry_queue (collection, doc_data, created_at) VALUES (?, ?, ?)",
        (collection, payload, datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()


def firestore_retry_loop():
    while True:
        time.sleep(FIRESTORE_RETRY_INTERVAL_SEC)
        if _firestore_db is None:
            continue
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM firestore_retry_queue ORDER BY id LIMIT 50").fetchall()
        for row in rows:
            try:
                data = json.loads(row["doc_data"])
                _firestore_db.collection(row["collection"]).add(data)
                conn.execute("DELETE FROM firestore_retry_queue WHERE id = ?", (row["id"],))
            except Exception:
                break  # con loi mang -> dung, thu lai chu ky sau
        conn.commit()
        conn.close()


def insert_sensor_raw(sample: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO sensor_raw
        (timestamp, light, air_temp, air_humidity, soil_temp, soil_humidity, ph, n, p, k, ec, battery_voltage)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        sample["timestamp"], sample["light"], sample["air_temp"], sample["air_humidity"],
        sample["soil_temp"], sample["soil_humidity"], sample["ph"],
        sample["n"], sample["p"], sample["k"], sample["ec"], sample.get("battery_voltage"),
    ))
    conn.commit()
    conn.close()


def fetch_last_n_raw(n: int) -> list:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM sensor_raw ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    conn.close()
    rows = [dict(r) for r in rows]
    rows.reverse()
    return rows


# ============================================================
# 2. LSTM FORECASTER (PyTorch, GPU) - dung dung kien truc trong notebook
# ============================================================

class LSTMForecaster(nn.Module):
    """Kien truc PHAI khop 100% voi luc train (xem 12_Train_LSTM_Forecaster.ipynb, cell 11)."""
    def __init__(self, input_size=13, hidden_size=64, num_layers=2, output_size=4, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                             batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, (h, c) = self.lstm(x)
        last = out[:, -1, :]
        last = self.dropout(last)
        return self.fc(last)


_lstm_model = None
_lstm_config = None
_lstm_input_scaler = None   # (mean, scale) tuple
_lstm_target_scaler = None


def load_lstm():
    global _lstm_model, _lstm_config, _lstm_input_scaler, _lstm_target_scaler
    if _lstm_model is not None:
        return
    if not LSTM_MODEL_PATH.exists():
        print(f"[CANH BAO] Khong tim thay {LSTM_MODEL_PATH} - /forecast se tra loi gia lap.")
        return
    ckpt = torch.load(LSTM_MODEL_PATH, map_location=DEVICE)
    cfg = ckpt["config"]
    model = LSTMForecaster(
        input_size=cfg["input_size"], hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"], output_size=cfg["output_size"], dropout=cfg["dropout"],
    ).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    _lstm_model = model
    _lstm_config = cfg
    _lstm_input_scaler = (np.array(ckpt["input_scaler_mean"]), np.array(ckpt["input_scaler_scale"]))
    _lstm_target_scaler = (np.array(ckpt["target_scaler_mean"]), np.array(ckpt["target_scaler_scale"]))
    print(f"[LSTM] Da load model tren {DEVICE}. Features: {cfg['features']}")


def _standardize(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (x - mean) / scale


def _inverse_standardize(x: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return x * scale + mean


def build_lstm_window_from_raw(raw_rows: list) -> np.ndarray:
    """Chuyen 60 dong sensor_raw (SQLite) thanh mang input (60, 13) dung thu tu
    feature nhu luc train: Light,AirTemp,AirHumidity,SoilTemp,SoilHumidity,pH,
    N,P,K,EC,Hour,Hour_sin,Hour_cos. Hour/Hour_sin/Hour_cos tinh tu timestamp
    ngay tai day (KHONG luu san trong DB) vi Cloud co the tinh doc lap voi Edge."""
    rows = []
    for r in raw_rows:
        dt = datetime.fromisoformat(r["timestamp"])
        hour = dt.hour   # [V2] GIO NGUYEN 0-23, dung nhu du lieu train LSTM (00:00-00:59 deu Hour=0), khong dung gio thap phan
        rows.append([
            r["light"], r["air_temp"], r["air_humidity"], r["soil_temp"], r["soil_humidity"],
            r["ph"], r["n"], r["p"], r["k"], r["ec"],
            hour, math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24),
        ])
    return np.array(rows, dtype=np.float32)


def run_lstm_forecast() -> dict:
    """Lay LSTM_WINDOW mau gan nhat, chay LSTM, tra ve 4 gia tri du bao (don vi that)."""
    load_lstm()
    raw_rows = fetch_last_n_raw(LSTM_WINDOW)

    if _lstm_model is None or len(raw_rows) < LSTM_WINDOW:
        return {
            "soil_humidity": None, "air_temp": None, "air_humidity": None, "soil_temp": None,
            "note": f"GIA LAP - can {LSTM_WINDOW} mau, hien co {len(raw_rows)} hoac model chua san sang",
        }

    window = build_lstm_window_from_raw(raw_rows)
    window_scaled = _standardize(window, *_lstm_input_scaler).astype(np.float32)
    x = torch.from_numpy(window_scaled).unsqueeze(0).to(DEVICE)  # (1, 60, 13)

    with torch.no_grad():
        pred_scaled = _lstm_model(x).cpu().numpy()[0]  # (4,)
    pred = _inverse_standardize(pred_scaled, *_lstm_target_scaler)

    # TARGETS luc train: ['SoilHumidity(%)', 'AirTemp(C)', 'AirHumidity(%)', 'SoilTemp(C)']
    return {
        "soil_humidity": round(float(pred[0]), 2),
        "air_temp": round(float(pred[1]), 2),
        "air_humidity": round(float(pred[2]), 2),
        "soil_temp": round(float(pred[3]), 2),
    }


# ============================================================
# 3. FORECAST RISK EVALUATOR - dung dung cong thuc gan nhan GRU
# ============================================================

def parameter_score(value, threshold: dict) -> int:
    """0=Optimal, 1=Warning, 2=Critical - copy dung tu 03_Labeling_v2.ipynb.
    [V2] Dai LIEN TUC: vung canh bao noi lien vung toi uu (V1 cham 2 cho gia tri nam GIUA cac dai)."""
    if value is None:
        return 2
    opt_lo, opt_hi = threshold["optimal"]
    if opt_lo <= value <= opt_hi:
        return 0
    if threshold["warn_low"] <= value < opt_lo or opt_hi < value <= threshold["warn_high"]:
        return 1
    return 2


def deviation_magnitude(value, threshold: dict) -> float:
    """Do lech TUONG DOI so voi khoang toi uu (0 = trong nguong, cang lon
    cang lech xa) - CHI dung de phan dinh trigger_feature nao noi bat hon
    khi nhieu feature CUNG diem parameter_score (hoa diem).

    PHAT HIEN LOI GOC: truoc day trigger_features.sort() chi sap theo diem
    0/1/2 - khi hoa diem, Python stable sort giu nguyen thu tu chen vao dict
    'values' trong evaluate_forecast_risk(), ma AirTemp luon duoc chen DAU
    TIEN -> AirTemp gan nhu luon thang moi lan hoa diem, bat ke feature nao
    thuc su lech nghiem trong hon (vi du: pH=4.9 Critical bi bo qua hoan
    toan vi AirTemp du bao cung Critical va dung truoc trong dict). Ham nay
    thay the tieu chi hoa diem bang do lech THAT, khong phu thuoc thu tu
    khai bao bien."""
    if value is None:
        return 999.0  # gia tri loi -> uu tien cao nhat khi can phan dinh
    opt_lo, opt_hi = threshold["optimal"]
    if opt_lo <= value <= opt_hi:
        return 0.0
    span = max(opt_hi - opt_lo, 1e-6)
    if value < opt_lo:
        return (opt_lo - value) / span
    return (value - opt_hi) / span


def evaluate_forecast_risk(lstm_forecast: dict, current_ph) -> dict:
    """Nhan 4 gia tri du bao LSTM + pH hien tai (LSTM khong du bao pH) -> HealthScore
    -> Normal/Warning/Danger, dung DUNG cong thuc/nguong da dung de gan nhan GRU."""
    values = {
        "AirTemp": lstm_forecast.get("air_temp"),
        "SoilTemp": lstm_forecast.get("soil_temp"),
        "AirHumidity": lstm_forecast.get("air_humidity"),
        "SoilHumidity": lstm_forecast.get("soil_humidity"),
        "pH": current_ph,
    }
    scores = {k: parameter_score(v, LABELING_THRESHOLD[k]) for k, v in values.items()}
    health_score = sum(scores[k] * LABELING_WEIGHTS[k] for k in scores)

    if health_score <= HEALTHSCORE_NORMAL_MAX:
        forecast_class = "Normal"
    elif health_score <= HEALTHSCORE_WARNING_MAX:
        forecast_class = "Warning"
    else:
        forecast_class = "Danger"

    trigger_features = [k for k, s in scores.items() if s >= 1]
    # SUA LOI GOC: sap xep theo (diem, do lech that) thay vi chi (diem) -
    # tranh thien vi AirTemp thang moi lan hoa diem chi vi duoc khai bao
    # truoc trong dict 'values' o tren. Xem giai thich day du trong docstring
    # cua deviation_magnitude().
    trigger_features.sort(
        key=lambda k: (scores[k], deviation_magnitude(values[k], LABELING_THRESHOLD[k])),
        reverse=True,
    )

    return {
        "forecast": lstm_forecast,
        "health_score": round(health_score, 2),
        "forecast_class": forecast_class,
        "trigger_features": trigger_features,
        "_scores_detail": scores,
    }


def evaluate_current_state(sensor_data: dict) -> dict:
    """Danh gia TRUC TIEP tu 1 mau cam bien MOI NHAT (KHONG qua LSTM/cua so
    60 mau) - phan anh dung NGAY LAP TUC khi co thay doi dot ngot, khac voi
    Forecast Risk Evaluator (evaluate_forecast_risk) can du 60 mau moi phan
    ung, nen bi TRE khi thay doi xay ra dot ngot (da phat hien qua kiem thu
    thuc te - xem Muc VII trong bao cao). Dung DUNG cong thuc/nguong voi
    GRU/LSTM de nhat quan, chi khac nguon du lieu dau vao (hien tai, khong
    phai du bao)."""
    values = {
        "AirTemp": sensor_data.get("air_temp"),
        "SoilTemp": sensor_data.get("soil_temp"),
        "AirHumidity": sensor_data.get("air_humidity"),
        "SoilHumidity": sensor_data.get("soil_humidity"),
        "pH": sensor_data.get("ph"),
    }
    scores = {k: parameter_score(v, LABELING_THRESHOLD[k]) for k, v in values.items() if v is not None}
    triggers = [k for k, s in scores.items() if s >= 1]
    triggers.sort(
        key=lambda k: (scores[k], deviation_magnitude(values[k], LABELING_THRESHOLD[k])),
        reverse=True,
    )
    field_map = {"AirTemp": "air_temp", "SoilTemp": "soil_temp",
                 "AirHumidity": "air_humidity", "SoilHumidity": "soil_humidity", "pH": "ph"}
    return {
        "current_anomaly_feature": field_map.get(triggers[0]) if triggers else None,
        "current_anomaly_feature_2": field_map.get(triggers[1]) if len(triggers) > 1 else None,
    }


# ============================================================
# 4. ADAPTER - chuyen schema that (Edge/Cloud) sang schema Agent can
#    (xem giai thich chi tiet trong kien_truc_cloud.md muc 3)
# ============================================================

GRU_SEVERITY_MAP = {"Normal": "Healthy", "Warning": "Warning", "Danger": "Critical"}


def map_gru_to_agent_format(gru_result: dict) -> dict:
    """Edge: {"class": "Warning", "probabilities": {"Normal":.,"Warning":.,"Danger":.}, "severity": 0.57}
    Agent can: {"class": <int>, "probabilities": [p0,p1,p2], "severity": "Warning"/"Healthy"/"Critical"}
    QUAN TRONG: severity ben Agent la NHAN CHU (Agent dung truong nay lam risk_level
    cuoi cung), KHONG PHAI so thuc nhu Edge - day la diem de nham lan nhat."""
    probs_dict = gru_result.get("probabilities", {})
    class_label = gru_result.get("class", "Normal")
    return {
        "class": {"Normal": 0, "Warning": 1, "Danger": 2}.get(class_label, 0),
        "probabilities": [probs_dict.get("Normal", 0), probs_dict.get("Warning", 0), probs_dict.get("Danger", 0)],
        "severity": GRU_SEVERITY_MAP.get(class_label, "Healthy"),
    }


def map_sensor_to_agent_format(edge_sensor: dict) -> dict:
    """Edge dung soil_pH/soil_EC/air_temperature..., Agent can ph/ec/air_temp...
    SUA: them soil_temp (thieu tu truoc, khien evaluate_current_state khong
    danh gia duoc nhiet do dat hien tai)."""
    return {
        "ph": edge_sensor.get("soil_pH") or edge_sensor.get("ph"),
        "ec": edge_sensor.get("soil_EC") or edge_sensor.get("ec"),
        "soil_humidity": edge_sensor.get("soil_humidity"),
        "soil_temp": edge_sensor.get("soil_temperature") or edge_sensor.get("soil_temp"),
        "air_temp": edge_sensor.get("air_temperature") or edge_sensor.get("air_temp"),
        "air_humidity": edge_sensor.get("air_humidity"),
    }


def map_forecast_risk_to_agent_format(risk_result: dict) -> dict:
    """kien_truc.txt: {"forecast_class":..,"trigger_features":[...]}
    Agent can: {"forecast_risk": bool, "reason": str, "trigger_feature": str (1 cai, uu tien cao nhat),
    "trigger_feature_2": str hoac None (nguyen nhan phu, neu co - giup Agent
    khong bo sot khi co >=2 nguyen nhan cung nghiem trong, vd nang nong ca
    khi va dat cung luc)."""
    trigger_features = risk_result.get("trigger_features", [])
    trigger_feature = None
    trigger_feature_2 = None
    reason = "Khong co canh bao"
    field_map = {"AirTemp": "air_temp", "SoilTemp": "soil_temp",
                 "AirHumidity": "air_humidity", "SoilHumidity": "soil_humidity", "pH": "ph"}
    if trigger_features:
        feat = trigger_features[0]
        trigger_feature = field_map.get(feat, feat.lower())
        reason = f"{feat} du bao o muc {risk_result['forecast_class']} (HealthScore={risk_result['health_score']})"
        if len(trigger_features) > 1:
            feat2 = trigger_features[1]
            trigger_feature_2 = field_map.get(feat2, feat2.lower())
    return {
        "forecast_risk": risk_result.get("forecast_class") != "Normal",
        "reason": reason,
        "trigger_feature": trigger_feature,
        "trigger_feature_2": trigger_feature_2,
    }


# ============================================================
# 5. FASTAPI APP
# ============================================================

class UTF8JSONResponse(JSONResponse):
    """Khai ro charset=utf-8 trong Content-Type. Ly do: FastAPI mac dinh chi
    gui header 'application/json' (KHONG kem charset), khien 1 so client cu
    (dang chu y: Windows PowerShell 5.1 Invoke-RestMethod) tu doan sai encoding
    thanh ISO-8859-1 khi nhan tieng Viet co dau, gay loi hien thi (mojibake)
    du du lieu server gui di luon dung UTF-8."""
    media_type = "application/json; charset=utf-8"


app = FastAPI(title="AIoT Cai Be Xanh - Cloud Server", default_response_class=UTF8JSONResponse)


class IngestPayload(BaseModel):
    node_id: str = "node1"
    timestamp: str = None
    light: float
    air_temperature: float
    air_humidity: float
    soil_temperature: float
    soil_humidity: float
    soil_pH: float
    soil_N: float
    soil_P: float
    soil_K: float
    soil_EC: float
    battery_voltage: float = None


class AgentRequest(BaseModel):
    node_id: str = "node1"
    sensor_data: dict
    gru_result: dict
    dqn_action: str = "P2_DECISION"


class AlertRequest(BaseModel):
    node_id: str = "node1"
    sensor_data: dict
    gru_result: dict


class ChatRequest(BaseModel):
    question: str
    history: list = []


@app.post("/ingest")
def ingest(payload: IngestPayload):
    """Edge day tung mau cam bien len day LIEN TUC, khong phu thuoc action DQN
    (dung Pipeline 1 trong kien_truc.txt: du lieu luon duoc dong bo).
    Firestore CHI luu dung field theo schema toi gian da chot (khong luu
    battery_voltage - khong can cho AI pipeline/App)."""
    ts = payload.timestamp or datetime.now().isoformat(timespec="seconds")
    # [V2] THONG NHAT dinh dang timestamp ve ISO 'YYYY-MM-DDTHH:MM:SS'. Node gui "YYYY-MM-DD HH:MM:SS" (dau cach) con du lieu
    # tu menu test/Edge gui dang co chu 'T'. App lay ban ghi MOI NHAT bang orderBy("timestamp") theo CHUOI: trong cung 1 ngay,
    # 'T' (0x54) > dau cach (0x20) nen mau co 'T' luon xep tren moi mau dau cach -> App hien du lieu cu/test, khong thay du lieu that.
    if isinstance(ts, str) and len(ts) >= 19 and ts[10] == " ":
        ts = ts[:10] + "T" + ts[11:]
    sample = {
        "timestamp": ts, "light": payload.light, "air_temp": payload.air_temperature,
        "air_humidity": payload.air_humidity, "soil_temp": payload.soil_temperature,
        "soil_humidity": payload.soil_humidity, "ph": payload.soil_pH,
        "n": payload.soil_N, "p": payload.soil_P, "k": payload.soil_K, "ec": payload.soil_EC,
        "battery_voltage": payload.battery_voltage,
    }
    insert_sensor_raw(sample)  # SQLite cuc bo van giu du field de phuc vu LSTM window

    firestore_doc = {
        "node_id": payload.node_id, "timestamp": ts,
        "light": payload.light, "air_temp": payload.air_temperature,
        "air_humidity": payload.air_humidity, "soil_temp": payload.soil_temperature,
        "soil_humidity": payload.soil_humidity, "ph": payload.soil_pH,
        "n": payload.soil_N, "p": payload.soil_P, "k": payload.soil_K, "ec": payload.soil_EC,
    }
    firestore_write("sensor_raw", firestore_doc)
    return {"ok": True, "timestamp": ts}


@app.post("/forecast")
def forecast(node_id: str = "node1"):
    """Goi khi DQN chon P1_FORECAST."""
    lstm_result = run_lstm_forecast()
    if lstm_result.get("soil_humidity") is None:
        return {"ok": False, "error": lstm_result.get("note", "LSTM chua san sang")}

    last_raw = fetch_last_n_raw(1)
    current_ph = last_raw[-1]["ph"] if last_raw else None

    risk_result = evaluate_forecast_risk(lstm_result, current_ph)

    # Firestore CHI luu dung 6 field theo schema toi gian da chot (bo trigger_features,
    # _scores_detail - van tra ve day du trong response HTTP cho Edge debug/in log)
    firestore_write("forecast_results", {
        "node_id": node_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "air_temp": lstm_result["air_temp"], "air_humidity": lstm_result["air_humidity"],
        "soil_temp": lstm_result["soil_temp"], "soil_humidity": lstm_result["soil_humidity"],
        "health_score": risk_result["health_score"], "forecast_class": risk_result["forecast_class"],
    })
    return {"ok": True, **risk_result}


@app.post("/agent")
def agent_endpoint(req: AgentRequest):
    """Goi khi DQN chon P2_DECISION. Co the mat 17-32s do LLM 7B - Edge nen
    dat timeout du dai (>=60s) khi goi endpoint nay."""
    if not AGENT_AVAILABLE:
        return {"ok": False, "error": "Agent chua duoc import thanh cong, kiem tra AGENT_RAG_ROOT"}

    lstm_result = run_lstm_forecast()
    last_raw = fetch_last_n_raw(1)
    current_ph = last_raw[-1]["ph"] if last_raw else req.sensor_data.get("soil_pH")
    if lstm_result.get("soil_humidity") is not None:
        risk_result = evaluate_forecast_risk(lstm_result, current_ph)
    else:
        risk_result = {"forecast_class": "Normal", "trigger_features": [], "health_score": 0, "forecast": lstm_result}

    sensor_data_mapped = map_sensor_to_agent_format(req.sensor_data)
    threshold_result = map_forecast_risk_to_agent_format(risk_result)
    # SUA (cai thien AI Agent that, khong chi cong cu test): bo sung nguyen
    # nhan HIEN TAI tinh truc tiep tu mau moi nhat, doc lap voi cua so 60
    # mau LSTM - giai quyet dut diem van de "phan ung cham voi thay doi dot
    # ngot" da phat hien qua kiem thu (Muc VII bao cao).
    threshold_result.update(evaluate_current_state(sensor_data_mapped))

    agent_input = {
        "sensor_data": sensor_data_mapped,
        "gru_result": map_gru_to_agent_format(req.gru_result),
        "lstm_forecast": lstm_result,
        "threshold_result": threshold_result,
        "dqn_action": req.dqn_action,
    }

    result = run_agent(agent_input)
    firestore_write("agent_analysis", {
        "node_id": req.node_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "explanation": result.get("explanation"),
        "risk_level": result.get("risk_level"),
        "key_factor": result.get("key_factor"),
        "suggestion": result.get("suggestion"),
    })
    return {"ok": True, **result}


@app.post("/debug/agent_direct")
def agent_debug_direct(payload: dict):
    """CHI DUNG DE TEST - kiem tra rieng chat luong AI Agent (LLM+RAG), CO
    LAP HOAN TOAN khoi GRU/LSTM/SQLite that. Nhan thang agent_input day du
    da tu soan san (sensor_data, gru_result, lstm_forecast, threshold_result,
    dqn_action) va goi truc tiep run_agent() - KHONG goi run_lstm_forecast(),
    KHONG doc SQLite. Giai quyet dut diem van de 'cua so 60 mau LSTM bi pha
    loang du lieu cu' khi test - vi khong con phu thuoc du lieu cam bien
    that nua, ket qua hoan toan on dinh/lap lai duoc voi cung 1 input.

    Body mau:
    {
      "sensor_data": {"soil_pH": 4.9, "soil_EC": 800, "soil_humidity": 20.0,
                       "air_temperature": 22.0, "air_humidity": 65.0},
      "gru_result": {"class": "Normal", "probabilities": {"Normal":0.9,"Warning":0.08,"Danger":0.02}, "severity": 0.1},
      "lstm_forecast": {"soil_humidity": 20.0, "air_temp": 23.0, "air_humidity": 66.0, "soil_temp": 22.0},
      "threshold_result": {"forecast_risk": true, "reason": "pH ngoai nguong", "trigger_feature": "ph", "trigger_feature_2": null},
      "dqn_action": "P2_DECISION"
    }"""
    if not AGENT_AVAILABLE:
        return {"ok": False, "error": "Agent chua duoc import thanh cong, kiem tra AGENT_RAG_ROOT"}

    required = ["sensor_data", "gru_result", "lstm_forecast", "threshold_result", "dqn_action"]
    missing = [k for k in required if k not in payload]
    if missing:
        return {"ok": False, "error": f"Thieu field bat buoc: {missing}"}

    # Giong /agent: bo sung nguyen nhan HIEN TAI de ket qua test phan anh dung he thong that
    payload["threshold_result"].update(evaluate_current_state(payload["sensor_data"]))
    result = run_agent(payload)
    return {"ok": True, **result}


@app.post("/alert")
def alert_endpoint(req: AlertRequest):
    """Goi khi DQN chon P3_EMERGENCY. Ghi + tra ve NGAY, KHONG cho Agent (dung
    nguyen tac 'P3 khong cho LLM' trong kien_truc.txt)."""
    alert_data = {
        "node_id": req.node_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gru_class": req.gru_result.get("class"),
        "sensor_data": req.sensor_data,
    }
    firestore_write("alerts", alert_data)
    return {"ok": True, "alert_logged": True}


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    """Doc lap voi DQN - App/nguoi dung hoi bat cu luc nao."""
    if not AGENT_AVAILABLE:
        return {"ok": False, "error": "Chatbot chua duoc import thanh cong"}
    answer, rag_context = chatbot_ask(req.question, req.history)
    return {"ok": True, "answer": answer, "sources": [c["source"] for c in rag_context]}


class GruDqnLogRequest(BaseModel):
    """Dung de Edge day lich su GRU + DQN len Cloud luu tru, dung theo yeu cau
    kien_truc.txt: 'Cloud Database luu: ... Ket qua GRU, Action DQN ...'.
    Schema toi gian da chot: chi luu gru_class + dqn_action, KHONG luu
    probabilities/severity/state_7d/q_values (van in day du o console Edge
    de debug, chi khong day len Firestore de tranh du thua)."""
    node_id: str = "node1"
    gru_class: str
    dqn_action: str


@app.post("/gru_dqn_log")
def gru_dqn_log(req: GruDqnLogRequest):
    """Edge goi endpoint nay MOI CHU KY GRU (khong phu thuoc action nao duoc
    chon), de Cloud Database co du lich su GRU + DQN theo dung kien_truc.txt -
    truoc day thieu buoc nay, lich su chi ton tai tam trong RAM cua Edge,
    mat khi Edge restart."""
    log_entry = {
        "node_id": req.node_id,
        "gru_class": req.gru_class,
        "dqn_action": req.dqn_action,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    firestore_write("gru_dqn_history", log_entry)
    return {"ok": True}


# ----- DIEU KHIEN NHANH: App -> Cloud (POST) -> Edge (GET, poll nhanh) -----
# Trang thai nong luu trong RAM (Edge doc khong can cho Firestore), Firestore
# chi la ban sao luu/khoi phuc va la duong du phong khi App khong toi duoc Cloud.
_control_lock = threading.Lock()
_control_mem = {}        # node_id -> {key: value}
_control_mem_ts = {}     # node_id -> {key: thoi diem ghi}
_control_fs_cache = {}   # node_id -> (thoi diem doc, dict)
CONTROL_FS_REFRESH_SEC = 10  # chu ky doc lai Firestore (bat lenh App ghi du phong)


class ControlRequest(BaseModel):
    pump: int | None = None
    shade: int | None = None
    pump_schedule: dict | None = None
    shade_schedule: dict | None = None


def _control_fs_write(node_id: str, data: dict):
    """Sao luu len Firestore o thread nen, khong lam cham phan hoi cho App."""
    if _firestore_db is None:
        return
    def _w():
        try:
            _firestore_db.collection("control").document(node_id).set(data, merge=True)
        except Exception as e:
            print(f"[CONTROL] Sao luu Firestore that bai: {e}")
    threading.Thread(target=_w, daemon=True).start()


@app.post("/control/{node_id}")
def post_control(node_id: str, req: ControlRequest):
    """App gui lenh thu cong / lich hen gio TRUC TIEP toi Cloud (cung mang LAN)."""
    data = {k: v for k, v in req.model_dump().items() if v is not None}
    if not data:
        return {"ok": False, "error": "Khong co lenh nao"}
    now = time.time()
    with _control_lock:
        _control_mem.setdefault(node_id, {}).update(data)
        ts = _control_mem_ts.setdefault(node_id, {})
        for k in data:
            ts[k] = now
    _control_fs_write(node_id, data)
    print(f"[CONTROL] App -> Cloud: {node_id} {data}")
    return {"ok": True, "data": data}


@app.get("/control/{node_id}")
def get_control(node_id: str):
    """Edge doc trang thai dieu khien mong muon (Manual + lich Auto).
    Lay Firestore (cache <= 10 s, de bat lenh App ghi du phong) roi de len
    bang cac khoa moi hon do App gui truc tiep qua POST (RAM)."""
    now = time.time()
    fs_t, fs_data = _control_fs_cache.get(node_id, (0.0, {}))
    if _firestore_db is not None and now - fs_t > CONTROL_FS_REFRESH_SEC:
        try:
            doc = _firestore_db.collection("control").document(node_id).get()
            fs_data = doc.to_dict() if doc.exists else {}
            fs_t = now
            _control_fs_cache[node_id] = (fs_t, fs_data)
        except Exception as e:
            print(f"[CONTROL] Doc Firestore that bai: {e}")
    result = dict(fs_data)
    with _control_lock:
        mem = _control_mem.get(node_id, {})
        ts = _control_mem_ts.get(node_id, {})
        for k, v in mem.items():
            if ts.get(k, 0) > fs_t or k not in result:
                result[k] = v
    return {"ok": True, "data": result}


@app.get("/status")
def status():
    return {
        "device": str(DEVICE),
        "lstm_loaded": _lstm_model is not None,
        "agent_available": AGENT_AVAILABLE,
        "firestore_connected": _firestore_db is not None,
        "total_samples": len(fetch_last_n_raw(999999)),
    }


# ============================================================
# 6. UDP DISCOVERY - de App tu dong tim IP Cloud, khong can hardcode
# ============================================================

DISCOVERY_PORT = 8001
DISCOVERY_MAGIC = b"AIOT_DISCOVER"
DISCOVERY_REPLY = b"AIOT_CLOUD_HERE"


def discovery_listener():
    """Lang nghe UDP broadcast tu App - khi nhan dung 'ma bi mat', tra loi
    lai chinh dia chi IP cua may nay, giup App tu dong tim ra Cloud trong
    cung mang LAN/WiFi ma khong can biet truoc IP."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("", DISCOVERY_PORT))
    except OSError as e:
        print(f"[DISCOVERY] Khong the mo port {DISCOVERY_PORT}: {e}")
        return

    print(f"[DISCOVERY] Dang lang nghe UDP broadcast tren port {DISCOVERY_PORT}")
    while True:
        try:
            data, addr = sock.recvfrom(1024)
            if data.strip() == DISCOVERY_MAGIC:
                sock.sendto(DISCOVERY_REPLY, addr)
                print(f"[DISCOVERY] Da tra loi thiet bi {addr[0]} tim thay Cloud tai day.")
        except Exception as e:
            print(f"[DISCOVERY] Loi: {e}")


# ============================================================
# 7. TU DONG PHAT HIEN IP WIFI + GHI LEN FIRESTORE
# (Huong A - thay the UDP Broadcast: nhieu mang WiFi/truong hoc chan
# Broadcast/Multicast giua cac thiet bi vi ly do bao mat, khien UDP Discovery
# o Muc 6 khong hoat dong duoc du cung mang. Firestore la kenh khong bi anh
# huong boi han che nay, va da duoc kiem chung on dinh trong toan he thong.)
# ============================================================

CLOUD_HTTP_PORT = 8000
IP_PUBLISH_INTERVAL_SEC = 60


def detect_wifi_ip() -> str:
    """Tim dia chi IPv4 cua DUNG card WiFi (khong lay nham card LAN/Ethernet
    khi may co nhieu card mang cung luc). Nhan dien qua ten adapter chua
    'wi-fi'/'wlan'/'wireless' (khong phan biet hoa thuong)."""
    try:
        wifi_keywords = ["wi-fi", "wlan", "wireless"]
        for iface_name, iface_addrs in psutil.net_if_addrs().items():
            if any(kw in iface_name.lower() for kw in wifi_keywords):
                for addr in iface_addrs:
                    if addr.family == socket.AF_INET:
                        return addr.address
    except Exception as e:
        print(f"[WIFI IP] Loi khi doc network interfaces: {e}")

    # Fallback neu khong tim thay adapter ten ro rang la WiFi (hiem gap) -
    # CANH BAO: cach nay co the tra nham IP neu may co nhieu card mang.
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        print("[WIFI IP] Khong tim thay ten adapter WiFi ro rang, dung IP fallback (kiem tra lai neu App khong ket noi duoc).")
        return ip
    except Exception:
        return None


def publish_cloud_ip(ip: str) -> bool:
    """Ghi (ghi de) IP hien tai vao 1 document co dinh tren Firestore, de App
    doc duoc IP moi nhat ma khong can Broadcast. Tra ve True/False de loop
    biet chinh xac co ghi thanh cong that hay khong (truoc day luon in
    'thanh cong' du Firestore chua ket noi - da sua)."""
    if _firestore_db is None:
        print("[WIFI IP] Bo qua ghi Firestore - Firestore chua ket noi (kiem tra FIREBASE_CRED_PATH).")
        return False
    try:
        _firestore_db.collection("system_config").document("cloud_server").set({
            "ip": ip,
            "port": CLOUD_HTTP_PORT,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        })
        return True
    except Exception as e:
        print(f"[WIFI IP] Ghi Firestore that bai: {e}")
        return False


def publish_cloud_ip_loop():
    """Chay nen, kiem tra IP moi 60s - neu doi mang (vd chuyen sang hotspot
    dien thoai luc di demo) se tu dong cap nhat lai, App khong can sua gi."""
    last_ip = None
    while True:
        ip = detect_wifi_ip()
        if ip and ip != last_ip:
            success = publish_cloud_ip(ip)
            if success:
                print(f"[WIFI IP] Da cap nhat IP Cloud len Firestore: {ip}")
                last_ip = ip
            # Neu that bai (Firestore chua ket noi), KHONG cap nhat last_ip,
            # de chu ky sau (60s) tu dong thu ghi lai, khong bo cuoc luon.
        time.sleep(IP_PUBLISH_INTERVAL_SEC)


if __name__ == "__main__":
    import uvicorn
    init_db()
    init_firestore()
    load_lstm()
    threading.Thread(target=firestore_retry_loop, daemon=True).start()
    threading.Thread(target=discovery_listener, daemon=True).start()
    threading.Thread(target=publish_cloud_ip_loop, daemon=True).start()
    print(f"[INIT] Device: {DEVICE}")
    uvicorn.run(app, host="0.0.0.0", port=8000)