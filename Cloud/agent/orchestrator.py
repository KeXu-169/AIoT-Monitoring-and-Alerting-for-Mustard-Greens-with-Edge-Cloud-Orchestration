"""
Agent orchestrator (v2) - KHONG tu quyet dinh gi.
Ma (Python) lo phan CHAC CHAN: trang thai tung thong so, chieu lech, yeu to chinh,
muc rui ro. LLM chi DIEN DAT lai thanh loi giai thich va goi y.
Nguong lay tu labeling_config.json (cung nguon voi GRU/HealthScore, Bang 3.16).
"""
import json
import re
import unicodedata
from pathlib import Path

from .rag import query as rag_query
from .prompt_template import build_prompt
from .llm_client import call_llm

_CFG = json.load(open(Path(__file__).parent.parent / "labeling_config.json", encoding="utf-8"))
TH = _CFG["thresholds"]

# key agent -> (key labeling_config, ten tieng Viet, don vi)
PARAMS = {
    "soil_humidity": ("SoilHumidity", "Độ ẩm đất", "%"),
    "air_temp": ("AirTemp", "Nhiệt độ không khí", "°C"),
    "soil_temp": ("SoilTemp", "Nhiệt độ đất", "°C"),
    "air_humidity": ("AirHumidity", "Độ ẩm không khí", "%"),
    "ph": ("pH", "pH đất", ""),
}
FORECAST_KEYS = ["soil_humidity", "air_temp", "soil_temp", "air_humidity"]  # LSTM KHONG du bao pH
LEVEL = {0: "TỐI ƯU", 1: "CẢNH BÁO", 2: "NGUY HIỂM"}

# Tu lenh dieu khien thiet bi (khong dau) - Agent khong duoc ra lenh cho thiet bi.
CONTROL_WORDS = ["mo van", "dong van", "bat may bom", "tat may bom", "bat bom", "tat bom",
                 "mo mai che", "dong mai che", "keo mai che", "bat quat", "kich hoat"]


def _score(v, t):
    lo, hi = t["optimal"]
    if lo <= v <= hi:
        return 0
    if t["warn_low"] <= v < lo or hi < v <= t["warn_high"]:
        return 1
    return 2


def _fmt(v):
    return f"{v:.1f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def _status(key, v):
    """Tra ve (diem, chieu 'thap'/'cao'/None, dong mo ta)."""
    ck, name, unit = PARAMS[key]
    t = TH[ck]
    s = _score(v, t)
    lo, hi = t["optimal"]
    d = None if s == 0 else ("thấp" if v < lo else "cao")
    rng = f"khoảng tối ưu {_fmt(lo)}–{_fmt(hi)}{(' ' + unit) if unit else ''}"
    txt = f"{name}: {_fmt(v)}{(' ' + unit) if unit else ''} → {LEVEL[s]}" + (f", {d} hơn {rng}" if d else f" (trong {rng})")
    return s, d, txt


def _no_accent(s):
    s = unicodedata.normalize("NFD", str(s or "").lower()).replace("đ", "d")
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _bad_output(r):
    """True neu dau ra vi pham: thieu dau tieng Viet, co tu lenh dieu khien, hoac neu du bao pH."""
    ex, sg = str(r.get("explanation") or ""), str(r.get("suggestion") or "")
    allt = _no_accent(ex + " " + sg)
    no_diacritics = ex and _no_accent(ex) == ex.lower()
    ctrl = any(w in allt for w in CONTROL_WORDS)
    ph_fc = bool(re.search(r"du bao[^.]*\bph\b|\bph\b[^.]*du bao", allt))
    return bool(no_diacritics or ctrl or ph_fc or not ex or not sg)


def run_agent(input_data: dict) -> dict:
    sensor = input_data["sensor_data"]
    fc = input_data.get("lstm_forecast") or {}

    # 1. Trang thai HIEN TAI tung thong so (ma tinh, LLM khong tu danh gia)
    now = {}
    for k in PARAMS:
        if sensor.get(k) is not None:
            now[k] = _status(k, sensor[k])
    W = _CFG["weights"]
    # sap theo diem x trong so (giong HealthScore): yeu to dong gop nhieu nhat dung truoc
    abnormal = sorted([k for k in now if now[k][0] >= 1], key=lambda k: -now[k][0] * W[PARAMS[k][0]])
    lines_now = [now[k][2] for k in PARAMS if k in now]

    # 2. Du bao 60 buoc (chi 4 dai luong LSTM co du bao)
    lines_fc = []
    fc_abn = []
    for k in FORECAST_KEYS:
        if fc.get(k) is None or k not in now:
            continue
        s, d, txt = _status(k, fc[k])
        diff = fc[k] - sensor[k]
        trend = "gần như không đổi" if abs(diff) < 0.5 else (f"tăng {_fmt(abs(round(diff, 1)))}" if diff > 0 else f"giảm {_fmt(abs(round(diff, 1)))}")
        lines_fc.append(f"{txt}; so với hiện tại: {trend}")
        if s >= 1:
            fc_abn.append(k)
    lines_fc.append("pH đất: KHÔNG có dự báo (mô hình không dự báo pH).")

    # 3. Yeu to chinh - ma quyet dinh
    if abnormal:
        k = abnormal[0]
        key_factor = f"{PARAMS[k][1]} {now[k][1]}"
        if len(abnormal) > 1:
            k2 = abnormal[1]
            key_factor += f"; {PARAMS[k2][1].lower()} {now[k2][1]}"
    elif fc_abn:
        k = fc_abn[0]
        key_factor = f"{PARAMS[k][1]} có xu hướng lệch trong khoảng 1 giờ tới"
    else:
        key_factor = "Không có yếu tố bất thường"

    # 4. RAG: tim theo yeu to chinh (ten tieng Viet de embedding khop)
    rag_context = []
    focus = (abnormal or fc_abn)
    if focus:
        k = focus[0]
        d = now[k][1] or ""
        rag_context = rag_query(f"{PARAMS[k][1].lower()} {d} ảnh hưởng đến cải bẹ xanh và cách xử lý", top_k=3)

    system_prompt, user_prompt = build_prompt(
        state_now="\n".join("- " + x for x in lines_now),
        state_forecast="\n".join("- " + x for x in lines_fc),
        key_factor=key_factor,
        gru_severity=input_data["gru_result"]["severity"],
        dqn_action=input_data["dqn_action"],
        rag_context=rag_context,
    )

    result = call_llm(system_prompt, user_prompt, temperature=0.2)
    if _bad_output(result):  # thu lai 1 lan voi nhiet do thap hon
        retry = call_llm(system_prompt, user_prompt + "\n\nLƯU Ý: viết tiếng Việt CÓ DẤU, không ra lệnh cho thiết bị, không nêu dự báo pH.", temperature=0.1)
        if not _bad_output(retry):
            result = retry
        else:
            result["_quality_flag"] = True

    for field in ("explanation", "suggestion"):
        val = result.get(field)
        if isinstance(val, list):
            result[field] = " ".join(str(v) for v in val)

    # Ma ghi de cac truong chac chan (khong tin LLM)
    result["risk_level"] = input_data["gru_result"]["severity"]
    result["key_factor"] = key_factor
    result["_rag_sources"] = [c["id"] for c in rag_context]
    return result
