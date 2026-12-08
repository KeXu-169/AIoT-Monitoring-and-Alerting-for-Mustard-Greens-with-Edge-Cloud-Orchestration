"""
Edge_system.py  (BAN TICH HOP PHAN CUNG)
========================================
Edge Pipeline cho he thong AIoT giam sat cai be xanh, chay tren Raspberry Pi 5,
noi voi Cloud that (FastAPI tren PC) qua HTTP.

PHAN CUNG DA TICH HOP (chan lay tu so do mach Edge.json, BCM):
    LED do/vang/xanh : GPIO14 / GPIO15 / GPIO18  (theo class GRU: Danger/Warning/Normal)
    Buzzer           : GPIO1                      (chi keu khi P3, bip-tat 5 giay)
                       LUU Y: GPIO0/GPIO1 la chan ID_SD/ID_SC, tren Pi co dien tro keo len
                       3V3 (~1,8k). Voi module kich muc THAP, chan tha noi (luc chua chay /
                       da thoat chuong trinh) bi keo len cao -> buzzer IM, phu hop.
                       Neu doi sang module kich muc CAO thi hanh vi nay lam buzzer keu lien
                       tuc -> khi do nen chuyen sang GPIO >= 9 (mac dinh keo xuong).
    M1 mai che (TB6612 kenh A): AIN1=GPIO17, AIN2=GPIO4, PWMA=GPIO19
    M2 bom nuoc (TB6612 kenh B): BIN1=GPIO27, BIN2=GPIO22, PWMB=GPIO13
    TB6612 STBY      : noi cung +5V (khong qua GPIO)
    LCD 2004 I2C     : GPIO2/GPIO3, dia chi 0x27
    LoRa SX1278      : SPI0 (NSS=GPIO8, MISO=GPIO9, MOSI=GPIO10, SCK=GPIO11), RST=GPIO25

DIEU KHIEN DONG CO THEO THOI GIAN (khong co cam bien hanh trinh):
    M1 mai che: duty 40%, 7 giay moi chieu, tu dung. Luu trang thai mo/dong,
                khong chay lai neu da o dung vi tri.
    M2 bom    : duty 100%, 3,5 giay moi lan bat, tu tat.

TRUOC KHI CHAY (1 lan):
    - Tat serial console (GPIO14/15 la UART, GPIO1 la ID_SD):
        sudo raspi-config -> Interface Options -> Serial Port ->
        login shell = NO, serial hardware = YES/NO tuy y -> reboot
    - Bat SPI va I2C trong raspi-config
    - pip install flask onnxruntime numpy psutil requests gpiozero lgpio \
                  RPLCD smbus2 spidev

CHAY:
    python3 Edge_system.py
    Buzzer: module KICH MUC THAP cap 3,3V, noi thang GPIO1. Chi duoc tao khi can keu (P3 hoac
    test), KHONG cham chan GPIO1 luc khoi dong. Neu doi sang module kich muc cao:
    BUZZER_ACTIVE_HIGH=1 python3 Edge_system.py
    (luc khoi dong se hoi kiem tra mai che: go 'mo' + Enter de mo, Enter lan nua
     khi mo xong; chi Enter/doi 60 giay thi bo qua va coi nhu da mo)

TEST NHANH khong can LoRa (gia lap node gui qua HTTP):
    curl -X POST http://<ip-rpi>:5000/esp32/data -H "Content-Type: application/json" -d '{
        "soil_N": 45, "soil_P": 20, "soil_K": 30,
        "soil_EC": 850, "soil_pH": 6.2,
        "soil_temperature": 27.5, "soil_humidity": 42.0,
        "air_temperature": 31.0, "air_humidity": 70.0,
        "light": 550, "battery_voltage": 3.9
    }'
"""

import atexit
import collections
import json
import math
import os
import select
import signal
import socket
import sqlite3
import struct
import sys
import threading
import time
from datetime import datetime, timezone

import numpy as np
import psutil
import requests

from flask import Flask, request, jsonify

try:
    import onnxruntime as ort
except ImportError:
    ort = None
    print("[CANH BAO] Chua cai onnxruntime -> pip install onnxruntime --break-system-packages")


# ============================================================
# CONFIG - CHINH LAI CHO DUNG VOI MODEL THAT (xem TODO o tren)
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(BASE_DIR, "edge_data.db")
GRU_MODEL_PATH = os.path.join(BASE_DIR, "gru_classifier.onnx")
DQN_MODEL_PATH = os.path.join(BASE_DIR, "dqn_caeco.onnx")
GRU_CONFIG_PATH = os.path.join(BASE_DIR, "gru_config.json")  # chua scaler_mean/scaler_scale
LABELING_CONFIG_PATH = os.path.join(BASE_DIR, "labeling_config.json")  # [V2] nguong/he so gan nhan, dung de tinh dac trung dan xuat cho GRU

FEATURE_COLUMNS = [  # Danh sach luu vao SQLite (bao gom battery_voltage de theo doi,
    "soil_N", "soil_P", "soil_K", "soil_EC", "soil_pH",  # du model GRU khong dung field nay)
    "soil_temperature", "soil_humidity",
    "air_temperature", "air_humidity", "light", "battery_voltage",
    "hour", "hour_sin", "hour_cos",
]

# QUAN TRONG: day la thu tu THAT model GRU da hoc (lay tu gru_config.json:
# "features": ['Light(lux)','AirTemp(C)','AirHumidity(%)','SoilTemp(C)',
# 'SoilHumidity(%)','pH','N(mg/kg)','P(mg/kg)','K(mg/kg)','EC(uS/cm)','Hour',
# 'Hour_sin','Hour_cos']) - KHAC voi thu tu luu SQLite o tren (FEATURE_COLUMNS
# chi la thu tu luu tru, KHONG dung truc tiep de dua vao model). KHONG co
# battery_voltage (model chua tung hoc field nay).
GRU_MODEL_FEATURE_ORDER = [
    "light", "air_temperature", "air_humidity", "soil_temperature", "soil_humidity",
    "soil_pH", "soil_N", "soil_P", "soil_K", "soil_EC",
    "hour", "hour_sin", "hour_cos",
]

CLASS_LABELS = ["Normal", "Warning", "Danger"]  # TODO
SEVERITY_WEIGHTS = {"Normal": 0.0, "Warning": 0.5, "Danger": 1.0}
ACTION_LABELS = ["P0_AUTONOMOUS", "P1_FORECAST", "P2_DECISION", "P3_EMERGENCY"]  # TODO

GRU_WINDOW = 15
BUFFER_SIZE = 20
# ---------- [V3] Ghi log thuc nghiem (file experiment_logger.py dat CANH Edge_system.py) ----------
try:
    import experiment_logger as xlog
except ImportError:
    xlog = None
    print("[CANH BAO] Khong thay experiment_logger.py -> KHONG ghi log thuc nghiem. Chep file nay canh Edge_system.py.")

ACTUATORS_ENABLED = os.environ.get("ACTUATORS_ENABLED", "1") != "0"   # 0 = CHI GIAM SAT: khong chay bom/mai che (DQN van quyet dinh + ghi log)
COOLDOWN_SEMANTICS = os.environ.get("COOLDOWN_SEMANTICS", "production")   # [V3.3] "env" = nhu luc huan luyen DQN (ngay sau lan goi Cloud cooldown = 0); "production" = cach cu (= khoang cach 1 chu ky, ~10 phut)
AUTO_IRRIGATION = os.environ.get("AUTO_IRRIGATION", "0") == "1"       # [V3.2] 1 = tu tuoi bao ve khi DAT KHO, ke ca khi nhan khong phai Danger
IRRIGATE_BELOW = float(os.environ.get("IRRIGATE_BELOW", "12"))         # % - trung vi 5 mau gan nhat thap hon muc nay -> can tuoi (12 = nguong Critical kho trong labeling_config; 18 = can duoi vung toi uu)
HEAT_ESCALATION_PUMP = os.environ.get("HEAT_ESCALATION_PUMP", "1") != "0"   # 0 = P3 do nong khi mai che da mo KHONG bat bom (chau nho: khong tuoi chi vi nong)
PUMP_MAX_PER_HOUR = int(os.environ.get("PUMP_MAX_PER_HOUR", "4"))     # gioi han so xung bom do DQN (P3) tu kich hoat moi gio; 0 = khong gioi han
PUMP_MIN_INTERVAL_SEC = float(os.environ.get("PUMP_MIN_INTERVAL_SEC", "120"))  # khoang cach toi thieu giua 2 xung bom tu dong
EXPERIMENT_DIR = os.environ.get("EXPERIMENT_DIR", os.path.join(BASE_DIR, "experiment_logs"))
EXPERIMENT_ID = os.environ.get("EXPERIMENT_ID", "")   # dat co dinh (vd exp1) de khoi dong lai van ghi tiep CUNG file; de trong = tu tao theo gio
_xlog = None                                          # ExperimentLogger, khoi tao o khoi dong

GRU_INTERVAL_SEC = int(os.environ.get("GRU_INTERVAL_SEC", "600"))  # 10 phut (that). Test: GRU_INTERVAL_SEC=120 python3 Edge_system.py
                                                                  # LUU Y: cooldown tinh theo gio THAT nen doi chu ky se doi hanh vi DQN

AI_COOLDOWN_MAX_SEC = 300  # KHONG con dung (giu de tranh loi neu con cho nao tham chieu; xem MAX_COOLDOWN_MIN)
CLOUD_CHECK_HOST = ("8.8.8.8", 53)  # dung tam de kiem tra "co Internet"

SAFETY_MAX_SOIL_HUMIDITY_FOR_IRRIGATION = float(os.environ.get("IRRIGATION_BLOCK_ABOVE", "80"))   # [V3.2] chau nho dat 60 (= can tren vung toi uu cua do am dat trong labeling_config)
SENSOR_ERROR_VALUE = -1
SAFETY_MAX_VALVE_OPEN_MINUTES = 30.0  # "Khong mo van qua thoi gian toi da" - kien_truc.txt

# ===== Nguong vat ly cung cho P3 tu dong kich hoat actuator (NGOAI LE co chu
# dich, KHONG qua GRU/DQN phan doan - chi so sanh truc tiep gia tri cam bien
# tho voi 1 nguong co dinh). Day la ngoai le DUY NHAT cho phep quyet dinh cua
# AI (P3_EMERGENCY) truc tiep dan toi dieu khien thiet bi - chap nhan vi day
# la muc do nguy hiem cao nhat da xac nhan (Danger), khac voi P0-P2 khong
# duoc phep dieu khien thiet bi duoi bat ky hinh thuc nao.
SAFETY_HARD_AIR_TEMP_OPEN_SHADE = 32.0    # do C - nhiet do khi qua cao -> mo mai che
SAFETY_HARD_SOIL_TEMP_OPEN_SHADE = 33.0   # do C - nhiet do dat qua cao -> mo mai che
                                          # [V2] = cận trên vùng cảnh báo nhiệt độ đất trong labeling_config.json (V1 là 28;
                                          # cảm biến đo 26-35°C bình thường nên 28 sẽ kích hoạt liên tục)
SAFETY_HARD_SOIL_HUMIDITY_LOW_OPEN_VALVE = 12.0  # % - dat qua kho -> mo van tuoi ngan

# Hieu chinh sai so cam bien tu Node (cong them vao gia tri doc duoc truoc khi
# luu/ dua vao GRU). 0.0 = chua hieu chinh. Chi ap dung cho du lieu nhan qua
# LoRa. Dien gia tri dung sau khi doi chieu voi thiet bi do chuan.
SENSOR_OFFSETS = {
    "soil_pH": 0.0,
    "soil_temperature": 0.0,
    "soil_humidity": 0.0,
    "soil_EC": 0.0,
    "soil_N": 0.0,
    "soil_P": 0.0,
    "soil_K": 0.0,
    "air_temperature": 0.0,
    "air_humidity": 0.0,
    "light": 0.0,
    "battery_voltage": 0.0,
}

# Dia chi Cloud - thu LAN truoc (nhanh, on dinh), timeout thi fallback WiFi.
# TODO: sua dung IP that cua PC chay Cloud (xem `ipconfig` tren PC, adapter
# Ethernet la LAN, adapter Wi-Fi la WiFi - WiFi co the doi IP theo DHCP).
NODE_ID = "node1"  # TODO: doi ten khi trien khai nhieu node (app da thiet ke san Node1-4)
# [V2] Doc tu bien moi truong neu co (khong can sua code khi doi mang):
#   CLOUD_LAN_HOST=192.168.0.227 CLOUD_WIFI_HOST=192.168.0.227 python3 Edge_system.py
CLOUD_LAN_HOST = os.environ.get("CLOUD_LAN_HOST", "192.168.1.100")
CLOUD_WIFI_HOST = os.environ.get("CLOUD_WIFI_HOST", "192.168.0.227")  # IP WiFi cua PC (xac nhan qua ipconfig)
CLOUD_PORT = 8000
CLOUD_LAN_TIMEOUT_SEC = 3      # thu LAN nhanh, khong doi lau
CLOUD_WIFI_TIMEOUT_SEC = 8     # WiFi co the cham hon LAN mot chut
CLOUD_AGENT_TIMEOUT_SEC = 60   # /agent goi LLM 7B, co the mat 17-32s, can du thoi gian


# ---------- [V3] Ghi nhan phuc vu log thuc nghiem ----------
_cloud_tls = threading.local()          # nhat ky cac cuoc goi Cloud cua CHU KY dang chay (theo luong)
_cloud_outage = {"down_since": None}
_cloud_outage_lock = threading.Lock()
_act_log = []                            # nhat ky lenh thiet bi (bom/mai che): dung de ghi dong chu ky + gioi han bom
_act_log_lock = threading.Lock()
_pump_pulse_times = []                   # epoch cac xung bom da bat dau (gioi han so xung/gio)
_lora_stats = {"ok": 0, "crc": 0, "rssi_sum": 0.0, "snr_sum": 0.0}
_lora_snapshot = {"ok": 0, "crc": 0, "rssi_sum": 0.0, "snr_sum": 0.0}
_lora_stats_lock = threading.Lock()
_sample_origins = collections.deque(maxlen=15)   # nguon cua 15 mau gan nhat: "lora" | "http"


def _x_event(event: str, detail="", value=""):
    if _xlog is not None:
        try:
            _xlog.log_event(event, detail, value)
        except Exception as e:
            print(f"[EXPERIMENT LOG] Loi ghi su kien: {e}")


def _act_note(device: str, source: str, result: str, reason: str = ""):
    with _act_log_lock:
        _act_log.append({"t": time.time(), "device": device, "source": source, "result": result, "reason": reason})
        del _act_log[:-300]


def _cloud_record(rec: dict):
    lst = getattr(_cloud_tls, "calls", None)
    if lst is not None:
        lst.append(rec)


def _cloud_mark(ok: bool):
    """Theo doi mat/co ket noi Cloud (ca 2 dia chi deu that bai = mat)."""
    with _cloud_outage_lock:
        if ok:
            if _cloud_outage["down_since"] is not None:
                dur = round(time.time() - _cloud_outage["down_since"], 1)
                _cloud_outage["down_since"] = None
                _x_event("CLOUD_UP", "Goi duoc Cloud tro lai", dur)
        elif _cloud_outage["down_since"] is None:
            _cloud_outage["down_since"] = time.time()
            _x_event("CLOUD_DOWN", "Ca LAN va WiFi deu that bai", "")


def call_cloud(path: str, json_body: dict = None, method: str = "POST", long_timeout: bool = False):
    """Goi 1 endpoint Cloud, thu dia chi THANH CONG gan nhat truoc (LAN/WiFi), loi/timeout thi thu dia chi con lai.
    Tra ve (True, response_json) neu thanh cong, (False, error_message) neu ca 2 duong deu that bai - KHONG bao gio
    raise loi ra ngoai, de pipeline Edge khong bi crash chi vi Cloud tam thoi khong voi toi duoc.

    LUU Y: Edge KHONG co ket noi Firestore rieng (chi Cloud moi co) nen KHONG the tu doc IP moi cua Cloud. Doi mang
    thi dat CLOUD_LAN_HOST / CLOUD_WIFI_HOST (bien moi truong) hoac sua tay 2 hang so tren.

    [V3] Moi cuoc goi duoc ghi nhan (thanh cong that = http OK va body co ok != False, do tre, thoi gian mat o cac
    dia chi that bai) vao nhat ky cua chu ky dang chay -> ghi vao log thuc nghiem."""
    global _cloud_last_good_host
    t_start = time.time()
    timeout_lan = CLOUD_AGENT_TIMEOUT_SEC if long_timeout else CLOUD_LAN_TIMEOUT_SEC
    timeout_wifi = CLOUD_AGENT_TIMEOUT_SEC if long_timeout else CLOUD_WIFI_TIMEOUT_SEC

    candidates = [(CLOUD_LAN_HOST, timeout_lan, "LAN"), (CLOUD_WIFI_HOST, timeout_wifi, "WiFi")]
    # Thu dia chi da THANH CONG gan nhat truoc: khi chi dung WiFi (khong co LAN), khong phai cho het timeout cua dia chi
    # LAN moi cuoc goi (3 giay voi cuoc goi thuong, toi 60 giay voi /agent). Mang doi thi tu thu lai dia chi con lai.
    if _cloud_last_good_host:
        candidates.sort(key=lambda c: c[0] != _cloud_last_good_host)
    tried = set()
    wasted = 0.0
    last_error = ""
    for host, timeout, label in candidates:
        if host in tried:          # LAN va WiFi cung 1 IP -> chi thu 1 lan
            continue
        tried.add(host)
        url = f"http://{host}:{CLOUD_PORT}{path}"
        t_try = time.time()
        try:
            if method == "POST":
                resp = requests.post(url, json=json_body or {}, timeout=timeout)
            else:
                resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            body = resp.json()
            if _cloud_last_good_host != host:
                print(f"[CLOUD] Dung dia chi {label} ({host}) cho cac cuoc goi tiep theo.")
            _cloud_last_good_host = host
            body_ok = bool(body.get("ok", True)) if isinstance(body, dict) else True
            _cloud_mark(True)
            _cloud_record({"path": path, "host": host, "http_ok": True, "body_ok": body_ok,
                           "latency_s": round(time.time() - t_start, 3), "wasted_s": round(wasted, 3),
                           "error": "" if body_ok else str(body.get("error") or body.get("note") or "ok=false")[:120],
                           "body": body if isinstance(body, dict) else {}})
            return True, body
        except requests.RequestException as e:
            wasted += time.time() - t_try
            last_error = f"{label}:{type(e).__name__}"
            print(f"[CLOUD] {label} ({host}) that bai cho {path}: {e}")
            continue
    _cloud_mark(False)
    _cloud_record({"path": path, "host": "", "http_ok": False, "body_ok": False,
                   "latency_s": round(time.time() - t_start, 3), "wasted_s": round(wasted, 3),
                   "error": last_error[:120], "body": {}})
    return False, "Ca LAN va WiFi deu khong goi duoc Cloud"


_cloud_last_good_host = None   # dia chi Cloud thanh cong gan nhat (xem call_cloud)


_state_lock = threading.Lock()
runtime_state = {
    # Gia dinh lan goi Cloud gan nhat la 60 phut truoc, tuong tu phan phoi
    # khoi tao ngau nhien 0-60 phut trong env.py reset() - chi la gia tri
    # khoi dau hop ly, se duoc cap nhat dung ngay khi co hanh dong P1/P2/P3.
    "last_cloud_call_time": time.time() - 60 * 60,
    "consecutive_warning": 0,
    "last_gru_result": None,
    "last_action": None,
    "valve_open_since": None,   # epoch time luc bom bat dau chay, None = dang tat
    "shade_state": "open",      # open | closed - Edge tu nho vi khong co cam bien hanh trinh
    "shade_busy": False,        # M1 dang chay
    "pump_busy": False,         # M2 dang chay
    "lcd_status": "CHO GRU",    # noi dung dong 4 LCD (class GRU + action)
    "cycle_id": 0,              # so chu ky GRU+DQN da chay xong (timer hoac debug)
    "last_cycle": None,         # ket qua day du cua chu ky gan nhat (de test doc ra)
}


# ============================================================
# 0. PHAN CUNG THAT TAI EDGE
# ============================================================

# --- Chan GPIO (BCM), lay tu so do mach Edge.json ---
LED_RED_PIN, LED_YELLOW_PIN, LED_GREEN_PIN = 14, 15, 18
BUZZER_PIN = 1
M1_AIN1_PIN, M1_AIN2_PIN, M1_PWM_PIN = 17, 4, 19     # M1 = mai che (kenh A)
M2_BIN1_PIN, M2_BIN2_PIN, M2_PWM_PIN = 27, 22, 13    # M2 = bom nuoc (kenh B)
# TB6612 STBY noi cung +5V -> luon bat, khong dieu khien qua GPIO

# --- Thong so van hanh (do thuc nghiem thang 11) ---
SHADE_DUTY = 0.4           # M1: 40%
SHADE_TRAVEL_SEC = 7.0     # M1: ~7 giay de mo hoac dong het
SHADE_REVERSE_DIR = True   # day dong co dau nguoc -> dao chieu bang phan mem
PUMP_DUTY = 1.0            # M2: 100% (bom can xung cao de hut manh)
PUMP_MANUAL_MAX_SEC = float(os.environ.get("PUMP_MANUAL_MAX_SEC", "30"))   # [V3.1] cong tac bom tren App: chay LIEN TUC den khi tat, toi da bay nhieu giay (bao ve chau nho)
PUMP_RUN_SEC = float(os.environ.get("PUMP_RUN_SEC", "3.0"))   # M2: do thuc te dao dong 2.5-3 giay moi lan bat (env PUMP_RUN_SEC de doi)
STARTUP_PROMPT_TIMEOUT_SEC = 60  # cho nhap kiem tra mai che luc khoi dong

LCD_I2C_ADDRESS = 0x27

# Module buzzer cua he thong: loai KICH MUC THAP (keu khi chan I/O o 0V), cap nguon 3,3V,
# noi THANG GPIO1 (khong tro noi tiep). KHONG cap 5V: module kich muc thap dung transistor
# PNP, cap 5V thi muc cao 3,3V cua GPIO khong du de TAT -> keu lien tuc.
# Gia tri mac dinh duoi day la False (kich muc thap). Neu doi sang module kich muc CAO:
#   BUZZER_ACTIVE_HIGH=1 python3 Edge_system.py  (hoac sua "0" thanh "1" o dong duoi).
BUZZER_ACTIVE_HIGH = os.environ.get("BUZZER_ACTIVE_HIGH", "0") != "0"
# Mac dinh KHONG cham vao chan buzzer luc khoi dong: chi tao khi can keu (canh bao P3
# hoac test). Bat lai khoi tao som bang BUZZER_INIT_AT_STARTUP=1.
BUZZER_INIT_AT_STARTUP = os.environ.get("BUZZER_INIT_AT_STARTUP", "0") == "1"
BUZZ_TOTAL_SEC = 5.0             # tong thoi gian canh bao P3
BUZZ_ON_SEC, BUZZ_OFF_SEC = 0.3, 0.3

LED_RED = LED_YELLOW = LED_GREEN = BUZZER = None
M1_AIN1 = M1_AIN2 = M1_PWM = M2_BIN1 = M2_BIN2 = M2_PWM = None
GPIO_AVAILABLE = False

try:
    from gpiozero import LED, Buzzer, DigitalOutputDevice, PWMOutputDevice

    # Buzzer tao DAU TIEN de chan GPIO1 duoc keo xuong muc tat som nhat. Moi
    # thiet bi gan vao bien toan cuc NGAY khi tao xong: neu 1 thiet bi phia sau
    # bi loi thi cac thiet bi da tao van duoc GIU NGUYEN, khong bi giai phong
    # (giai phong -> GPIO1 tha noi -> bi keo len -> buzzer keu lien tuc).
    if BUZZER_INIT_AT_STARTUP:
        BUZZER = Buzzer(BUZZER_PIN, active_high=BUZZER_ACTIVE_HIGH)
    LED_RED = LED(LED_RED_PIN)
    LED_YELLOW = LED(LED_YELLOW_PIN)
    LED_GREEN = LED(LED_GREEN_PIN)

    M1_AIN1 = DigitalOutputDevice(M1_AIN1_PIN)
    M1_AIN2 = DigitalOutputDevice(M1_AIN2_PIN)
    M1_PWM = PWMOutputDevice(M1_PWM_PIN, frequency=1000)

    M2_BIN1 = DigitalOutputDevice(M2_BIN1_PIN)
    M2_BIN2 = DigitalOutputDevice(M2_BIN2_PIN)
    M2_PWM = PWMOutputDevice(M2_PWM_PIN, frequency=1000)

    GPIO_AVAILABLE = True
    print(f"[GPIO] Phan cung OK. Buzzer GPIO{BUZZER_PIN} kich muc {'CAO' if BUZZER_ACTIVE_HIGH else 'THAP'}, "
          f"{'DA khoi tao luc khoi dong' if BUZZER_INIT_AT_STARTUP else 'CHUA cham chan GPIO (chi tao khi can keu)'}.")
except Exception as e:
    _alive = [n for n, d in (("BUZZER", BUZZER), ("LED_RED", LED_RED), ("LED_YELLOW", LED_YELLOW),
                             ("LED_GREEN", LED_GREEN), ("M1", M1_PWM), ("M2", M2_PWM)) if d is not None]
    print(f"[GPIO] KHOI TAO PHAN CUNG LOI -> che do mo phong (khong dieu khien thiet bi). Ly do: {e}")
    print(f"[GPIO] Thiet bi da khoi tao duoc va duoc giu nguyen: {_alive}")

try:
    from RPLCD.i2c import CharLCD
    LCD = CharLCD("PCF8574", address=LCD_I2C_ADDRESS, port=1, cols=20, rows=4)
    LCD_AVAILABLE = True
except Exception as e:
    LCD = None
    LCD_AVAILABLE = False
    print(f"[LCD] Khong khoi tao duoc LCD I2C - che do mo phong (chi in log). Ly do: {e}")

_lcd_lock = threading.Lock()
_motor_stop_pump = threading.Event()


def motors_stop_all():
    """Dung ca 2 dong co va tat PWM - goi khi thoat chuong trinh."""
    if not GPIO_AVAILABLE:
        return
    try:
        for dev in (M1_PWM, M1_AIN1, M1_AIN2, M2_PWM, M2_BIN1, M2_BIN2):
            dev.off()
    except Exception:
        pass


atexit.register(motors_stop_all)


def _handle_sigterm(signum, frame):
    sys.exit(0)   # de atexit chay (dung dong co) khi service bi dung


try:
    signal.signal(signal.SIGTERM, _handle_sigterm)
except ValueError:
    pass   # khong o luong chinh (vd khi import de test)


# ---------- LED 3 mau ----------

def update_status_led(gru_class: str):
    """Chi 1 LED sang tai 1 thoi diem: Normal=xanh, Warning=vang, Danger=do."""
    if not GPIO_AVAILABLE:
        print(f"[LED] (DEMO) {gru_class}")
        return
    LED_RED.off()
    LED_YELLOW.off()
    LED_GREEN.off()
    {"Normal": LED_GREEN, "Warning": LED_YELLOW, "Danger": LED_RED}.get(gru_class, LED_GREEN).on()


def hardware_selftest():
    """Chop nhanh tung LED luc khoi dong de nhin thay dau day dung."""
    if not GPIO_AVAILABLE:
        return
    for led in (LED_RED, LED_YELLOW, LED_GREEN):
        led.on()
        time.sleep(0.25)
        led.off()


# ---------- Buzzer ----------

_buzzer_lock = threading.Lock()


def _get_buzzer():
    """Tao Buzzer lan dau can dung (khong tao luc khoi dong)."""
    global BUZZER
    if BUZZER is None:
        BUZZER = Buzzer(BUZZER_PIN, active_high=BUZZER_ACTIVE_HIGH)
    return BUZZER


def buzz_danger_alert():
    """Bip-tat-bip-tat BUZZ_TOTAL_SEC giay, chay luong rieng de khong chan xu ly
    chinh. Moi lan CHI 1 luong chay (lenh moi trong luc dang keu bi bo qua), va
    luon tat buzzer o cuoi du co loi."""
    if not GPIO_AVAILABLE:
        print("[BUZZER] (DEMO) bip-tat 5 giay")
        return
    if not _buzzer_lock.acquire(blocking=False):
        print("[BUZZER] Dang keu, bo qua lenh moi.")
        return

    def _pattern():
        buzzer = None
        try:
            buzzer = _get_buzzer()
            end_time = time.time() + BUZZ_TOTAL_SEC
            while time.time() < end_time:
                buzzer.on()
                time.sleep(BUZZ_ON_SEC)
                buzzer.off()
                time.sleep(BUZZ_OFF_SEC)
        except Exception as e:
            print(f"[BUZZER] Loi: {e}")
        finally:
            if buzzer is not None:
                buzzer.off()
            _buzzer_lock.release()

    threading.Thread(target=_pattern, daemon=True).start()


# ---------- LCD 2004 ----------
# Bo cuc co dinh 4 dong:
#   1: anh sang, nhiet do khi, do am khi
#   2: nhiet do dat, do am dat, pH
#   3: N, P, K, EC (viet lien)
#   4: class GRU + action (P0-P3); neu dong 3 tran thi phan du day xuong dau dong 4

def _pad20(s: str) -> str:
    return s[:20].ljust(20)


def build_lcd_lines(s: dict, status: str) -> list:
    line1 = f"S{int(s['light'])} Tk{s['air_temperature']:.1f} Ak{int(round(s['air_humidity']))}"
    line2 = f"Td{s['soil_temperature']:.1f} Ad{int(round(s['soil_humidity']))} pH{s['soil_pH']:.1f}"
    line3_full = (f"N{int(s['soil_N'])}P{int(s['soil_P'])}"
                  f"K{int(s['soil_K'])}E{int(s['soil_EC'])}")
    if len(line3_full) <= 20:
        line3, line4 = line3_full, status
    else:
        line3 = line3_full[:20]
        overflow = line3_full[20:]
        room = 20 - len(status) - 1
        overflow = overflow[:max(room, 0)]
        line4 = f"{overflow} {status}" if overflow else status
    return [_pad20(line1), _pad20(line2), _pad20(line3), _pad20(line4)]


def _lcd_write(lines: list):
    if not LCD_AVAILABLE:
        print("[LCD] (DEMO) " + " | ".join(l.rstrip() for l in lines))
        return
    with _lcd_lock:
        try:
            for i, line in enumerate(lines):
                LCD.cursor_pos = (i, 0)
                LCD.write_string(line)
        except Exception as e:
            print(f"[LCD] Loi ghi LCD: {e}")


def refresh_lcd(sample: dict = None):
    """Cap nhat LCD bang mau moi nhat (goi moi lan co du lieu moi)."""
    if sample is None:
        rows = fetch_last_n_samples(1)
        if not rows:
            return
        sample = rows[-1]
    with _state_lock:
        status = runtime_state["lcd_status"]
    _lcd_write(build_lcd_lines(sample, status))


def set_lcd_status(gru_class: str, action: str):
    """Cap nhat dong 4 (class GRU + action rut gon P0-P3) roi ve lai LCD."""
    short = action.split("_")[0] if action else "--"
    with _state_lock:
        runtime_state["lcd_status"] = f"{gru_class.upper()} {short}"
    refresh_lcd()


# ---------- Mai che (M1) ----------

def get_shade_state() -> str:
    with _state_lock:
        return runtime_state["shade_state"]


def _m1_set_direction(open_: bool):
    forward = (open_ != SHADE_REVERSE_DIR)
    if forward:
        M1_AIN1.on()
        M1_AIN2.off()
    else:
        M1_AIN1.off()
        M1_AIN2.on()


def _m1_stop():
    M1_PWM.off()
    M1_AIN1.off()
    M1_AIN2.off()


def _shade_move_worker(target_open: bool, source: str):
    label = "MO" if target_open else "DONG"
    try:
        if GPIO_AVAILABLE:
            _m1_set_direction(target_open)
            M1_PWM.value = SHADE_DUTY
            print(f"[MAI CHE - {source}] Dang {label} ({SHADE_TRAVEL_SEC:.1f}s, duty {SHADE_DUTY * 100:.0f}%)...")
            time.sleep(SHADE_TRAVEL_SEC)
        else:
            print(f"[MAI CHE - {source}] (DEMO) {label} - chua co GPIO that")
    finally:
        if GPIO_AVAILABLE:
            _m1_stop()
        with _state_lock:
            runtime_state["shade_state"] = "open" if target_open else "closed"
            runtime_state["shade_busy"] = False
    print(f"[MAI CHE] Da {label} xong, trang thai hien tai: {get_shade_state()}")


def shade_move(target_open: bool, source: str) -> bool:
    """Chay M1 theo thoi gian co dinh o luong rieng. Tra ve True neu da bat dau
    chay; False neu mai che dang chay, da o dung vi tri, hoac dang o che do chi giam sat."""
    target = "open" if target_open else "closed"
    if not ACTUATORS_ENABLED:
        print(f"[MAI CHE - {source}] Bo qua: che do CHI GIAM SAT (ACTUATORS_ENABLED=0).")
        _x_event("SHADE_BLOCKED", source, f"monitor_only -> {target}")
        _act_note("shade", source, "blocked", "monitor_only")
        return False
    with _state_lock:
        if runtime_state["shade_busy"]:
            print(f"[MAI CHE - {source}] Dang chuyen dong, bo qua lenh moi.")
            _act_note("shade", source, "blocked", "busy")
            return False
        if runtime_state["shade_state"] == target:
            print(f"[MAI CHE - {source}] Mai che da o vi tri '{target}', khong chay lai.")
            _act_note("shade", source, "blocked", "already")
            return False
        runtime_state["shade_busy"] = True
    threading.Thread(target=_shade_move_worker, args=(target_open, source), daemon=True).start()
    _x_event("SHADE_MOVE", source, target)
    _act_note("shade", source, "started", "")
    return True


def shade_startup_check():
    """Kiem tra mai che luc khoi dong. Khong co cam bien hanh trinh nen vi tri
    that chua biet: nguoi van hanh go 'mo' + Enter de mo, Enter lan nua khi mo
    het -> coi nhu mo hoan toan. Chi Enter / het gio / khong co ban phim ->
    bo qua, MAC DINH coi nhu da mo."""
    with _state_lock:
        runtime_state["shade_state"] = "open"
    if not GPIO_AVAILABLE:
        print("[MAI CHE] Khong co GPIO -> bo qua kiem tra, coi nhu da MO.")
        return
    if not sys.stdin.isatty():
        print("[MAI CHE] Khong co ban phim (chay nen/service) -> bo qua kiem tra, MAC DINH coi nhu da MO.")
        return

    print("\n[KIEM TRA MAI CHE LUC KHOI DONG]")
    print("  Go 'mo' + Enter : mai che MO, bam Enter lan nua khi mo het (coi nhu mo hoan toan)")
    print(f"  Chi bam Enter hoac doi {STARTUP_PROMPT_TIMEOUT_SEC}s : bo qua, coi nhu da MO")
    print("  > ", end="", flush=True)
    ready, _, _ = select.select([sys.stdin], [], [], STARTUP_PROMPT_TIMEOUT_SEC)
    if not ready:
        print("\n[MAI CHE] Het thoi gian cho, bo qua kiem tra, coi nhu da MO.")
        return
    if sys.stdin.readline().strip().lower() != "mo":
        print("[MAI CHE] Bo qua kiem tra, coi nhu da MO.")
        return

    _m1_set_direction(True)
    M1_PWM.value = SHADE_DUTY
    t0 = time.time()
    print(f"[MAI CHE] Dang MO (duty {SHADE_DUTY * 100:.0f}%). Bam Enter khi mai che da mo het.")
    try:
        sys.stdin.readline()
    finally:
        _m1_stop()
    print(f"[MAI CHE] Da mo hoan toan sau {time.time() - t0:.1f}s "
          f"(cau hinh dang dung {SHADE_TRAVEL_SEC:.1f}s). Trang thai: open.")


# ---------- Bom nuoc (M2) ----------

def _pump_worker(source: str, duration: float = None):
    run_sec = duration if duration else PUMP_RUN_SEC
    try:
        with _state_lock:
            runtime_state["valve_open_since"] = time.time()
        _motor_stop_pump.clear()
        if GPIO_AVAILABLE:
            M2_BIN1.on()
            M2_BIN2.off()
            M2_PWM.value = PUMP_DUTY
            print(f"[BOM - {source}] Bom chay toi da {run_sec:.1f}s (duty {PUMP_DUTY * 100:.0f}%), dung ngay khi co lenh TAT...")
            _motor_stop_pump.wait(run_sec)
        else:
            print(f"[BOM - {source}] (DEMO) bom chay {run_sec:.1f}s - chua co GPIO that")
    finally:
        if GPIO_AVAILABLE:
            M2_PWM.off()
            M2_BIN1.off()
            M2_BIN2.off()
        with _state_lock:
            runtime_state["valve_open_since"] = None
            runtime_state["pump_busy"] = False
    print("[BOM] Da dung bom.")


def _pump_cap_check(source: str):
    """Gioi han CHI ap dung cho xung bom do DQN (P3) tu kich hoat (bao ve cay trong chau nho). Lenh tay tu App/menu khong bi chan."""
    if not source.startswith(("AUTO (P3", "AUTO (tuoi bao ve")):
        return True, ""
    now = time.time()
    with _act_log_lock:
        recent = [x for x in _pump_pulse_times if now - x < 3600]
        _pump_pulse_times[:] = recent
        if PUMP_MAX_PER_HOUR > 0 and len(recent) >= PUMP_MAX_PER_HOUR:
            return False, f"da du {PUMP_MAX_PER_HOUR} xung bom trong 1 gio"
        if recent and now - max(recent) < PUMP_MIN_INTERVAL_SEC:
            return False, f"cach xung truoc {now - max(recent):.0f}s < {PUMP_MIN_INTERVAL_SEC:.0f}s"
    return True, ""


def pump_pulse(source: str, duration: float = None) -> bool:
    """Bat bom chay PUMP_RUN_SEC roi tu tat, co qua Safety Rules. Tra ve True neu da bat dau chay.
    [V3] Che do chi giam sat (ACTUATORS_ENABLED=0) va gioi han so xung bom tu dong deu duoc ghi vao log."""
    if not ACTUATORS_ENABLED:
        print(f"[BOM - {source}] Bo qua: che do CHI GIAM SAT (ACTUATORS_ENABLED=0).")
        _x_event("PUMP_BLOCKED", source, "monitor_only")
        _act_note("pump", source, "blocked", "monitor_only")
        return False
    cap_ok, cap_reason = _pump_cap_check(source)
    if not cap_ok:
        print(f"[BOM - {source}] Tu choi (gioi han bom): {cap_reason}")
        _x_event("PUMP_BLOCKED", source, f"cap: {cap_reason}")
        _act_note("pump", source, "blocked", "cap")
        return False
    rows = fetch_last_n_samples(1)
    latest = rows[-1] if rows else {}
    safe, reason = check_safety_before_irrigation(latest)
    if not safe:
        print(f"[BOM - {source}] Tu choi: {reason}")
        _x_event("PUMP_BLOCKED", source, f"safety: {reason}")
        _act_note("pump", source, "blocked", "safety")
        return False
    with _state_lock:
        if runtime_state["pump_busy"]:
            print(f"[BOM - {source}] Bom dang chay, bo qua lenh moi.")
            _act_note("pump", source, "blocked", "busy")
            return False
        runtime_state["pump_busy"] = True
    threading.Thread(target=_pump_worker, args=(source, duration), daemon=True).start()
    with _act_log_lock:
        _pump_pulse_times.append(time.time())
    _x_event("PUMP_PULSE", source, duration or PUMP_RUN_SEC)
    _act_note("pump", source, "started", "")
    return True


def pump_stop_now():
    _motor_stop_pump.set()
    if GPIO_AVAILABLE:
        M2_PWM.off()
        M2_BIN1.off()
        M2_BIN2.off()


# ============================================================
# 0b. NHAN DU LIEU QUA LORA (SX1278 433 MHz, SPI0)
# ============================================================
# Goi tin 28 byte, khop struct Packet trong firmware Node (little-endian).

LORA_SPI_BUS, LORA_SPI_CS = 0, 0     # /dev/spidev0.0 (NSS = GPIO8)
LORA_RST_PIN = 25                    # -1 neu khong noi chan RESET
LORA_FREQ_HZ = 433_000_000
LORA_SF = 7
LORA_BW_HZ = 125_000
LORA_CR = 5                          # 4/5
LORA_SYNC_WORD = 0x12
LORA_PREAMBLE = 8

LORA_PACKET_FMT = "<BBIHHhHhHHHHHH"
LORA_PACKET_SIZE = struct.calcsize(LORA_PACKET_FMT)
NA_U16, NA_S16, NA_U32 = 0xFFFF, -32768, 0xFFFFFFFF   # gia tri mac dinh = cam bien khong do duoc

_LORA_BW_CODES = {7800: 0, 10400: 1, 15600: 2, 20800: 3, 31250: 4,
                  41700: 5, 62500: 6, 125000: 7, 250000: 8, 500000: 9}
(_REG_FIFO, _REG_OPMODE, _REG_FRF_MSB, _REG_LNA) = (0x00, 0x01, 0x06, 0x0C)
(_REG_FIFO_PTR, _REG_FIFO_RX_BASE, _REG_FIFO_RX_CUR, _REG_IRQ) = (0x0D, 0x0F, 0x10, 0x12)
(_REG_RX_BYTES, _REG_PKT_SNR, _REG_PKT_RSSI) = (0x13, 0x19, 0x1A)
(_REG_MODEM1, _REG_MODEM2, _REG_PREAMBLE_MSB) = (0x1D, 0x1E, 0x20)
(_REG_DETECT_OPT, _REG_DETECT_THR) = (0x31, 0x37)
(_REG_MODEM3, _REG_SYNC, _REG_VERSION) = (0x26, 0x39, 0x42)
_IRQ_RX_DONE, _IRQ_CRC_ERR = 0x40, 0x20

try:
    import spidev
    from gpiozero import OutputDevice
    LORA_AVAILABLE = True
except Exception as e:
    spidev = None
    OutputDevice = None
    LORA_AVAILABLE = False
    print(f"[LORA] Khong co spidev/gpiozero - khong nhan LoRa duoc (HTTP van dung binh thuong). Ly do: {e}")


class SX1278:
    """Driver toi gian chi de nhan LoRa (spidev + gpiozero, chay duoc tren Pi 5)."""

    def __init__(self):
        self.spi = spidev.SpiDev()
        self.spi.open(LORA_SPI_BUS, LORA_SPI_CS)
        self.spi.max_speed_hz = 1_000_000
        self.spi.mode = 0
        self.rst = OutputDevice(LORA_RST_PIN, initial_value=True) if LORA_RST_PIN >= 0 else None

    def _w(self, reg, val):
        self.spi.xfer2([reg | 0x80, val & 0xFF])

    def _r(self, reg):
        return self.spi.xfer2([reg & 0x7F, 0])[1]

    def _burst(self, reg, n):
        return self.spi.xfer2([reg & 0x7F] + [0] * n)[1:]

    def begin(self):
        if self.rst:
            self.rst.off()
            time.sleep(0.01)
            self.rst.on()
            time.sleep(0.02)
        ver = self._r(_REG_VERSION)
        if ver != 0x12:
            raise RuntimeError(f"Khong thay SX127x (version=0x{ver:02X}, can 0x12). Kiem tra day SPI/NSS/nguon.")

        self._w(_REG_OPMODE, 0x80)
        time.sleep(0.01)
        frf = int(LORA_FREQ_HZ * (1 << 19) / 32_000_000)
        self._w(_REG_FRF_MSB, frf >> 16)
        self._w(_REG_FRF_MSB + 1, frf >> 8)
        self._w(_REG_FRF_MSB + 2, frf)
        self._w(_REG_FIFO_RX_BASE, 0x00)
        self._w(_REG_LNA, self._r(_REG_LNA) | 0x03)
        self._w(_REG_MODEM1, (_LORA_BW_CODES[LORA_BW_HZ] << 4) | ((LORA_CR - 4) << 1))
        self._w(_REG_MODEM2, (LORA_SF << 4) | 0x04)
        ldro = (2 ** LORA_SF) / LORA_BW_HZ * 1000 > 16
        self._w(_REG_MODEM3, 0x04 | (0x08 if ldro else 0))
        self._w(_REG_DETECT_OPT, (self._r(_REG_DETECT_OPT) & 0xF8) | (0x05 if LORA_SF == 6 else 0x03))
        self._w(_REG_DETECT_THR, 0x0C if LORA_SF == 6 else 0x0A)
        self._w(_REG_PREAMBLE_MSB, LORA_PREAMBLE >> 8)
        self._w(_REG_PREAMBLE_MSB + 1, LORA_PREAMBLE)
        self._w(_REG_SYNC, LORA_SYNC_WORD)

    def start_rx(self):
        self._w(_REG_IRQ, 0xFF)
        self._w(_REG_FIFO_PTR, 0x00)
        self._w(_REG_OPMODE, 0x85)

    def poll(self):
        """None (chua co goi) | ('crc', None, None, None) | ('ok', data, rssi, snr)."""
        irq = self._r(_REG_IRQ)
        if not irq & _IRQ_RX_DONE:
            return None
        snr_raw = self._r(_REG_PKT_SNR)
        snr = (snr_raw - 256 if snr_raw > 127 else snr_raw) / 4.0
        rssi = self._r(_REG_PKT_RSSI) - 164
        if snr < 0:
            rssi += snr
        self._w(_REG_IRQ, 0xFF)
        if irq & _IRQ_CRC_ERR:
            return ("crc", None, None, None)
        n = self._r(_REG_RX_BYTES)
        self._w(_REG_FIFO_PTR, self._r(_REG_FIFO_RX_CUR))
        data = bytes(self._burst(_REG_FIFO, n))
        self._w(_REG_FIFO_PTR, 0x00)
        return ("ok", data, rssi, snr)

    def close(self):
        try:
            self._w(_REG_OPMODE, 0x80)
        finally:
            self.spi.close()
            if self.rst:
                self.rst.close()


def lora_decode(data: bytes) -> tuple:
    """Giai ma 28 byte -> (node_id, payload) voi payload dung ten truong cua
    Edge (cung dinh dang voi HTTP /esp32/data). Cam bien khong do duoc (gia
    tri NA) -> SENSOR_ERROR_VALUE (-1) de validate_payload tu choi mau."""
    (node, status, epoch, bat, lux, air_t, air_h,
     soil_t, soil_h, ph, n, p, k, ec) = struct.unpack(LORA_PACKET_FMT, data)

    def u(v, div=1):
        return SENSOR_ERROR_VALUE if v == NA_U16 else (v / div)

    def s(v, div):
        return SENSOR_ERROR_VALUE if v == NA_S16 else (v / div)

    payload = {
        "battery_voltage": u(bat, 100),
        "light": u(lux),
        "air_temperature": s(air_t, 100),
        "air_humidity": u(air_h, 100),
        "soil_temperature": s(soil_t, 10),
        "soil_humidity": u(soil_h, 10),
        "soil_pH": u(ph, 100),
        "soil_N": u(n),
        "soil_P": u(p),
        "soil_K": u(k),
        "soil_EC": u(ec),
    }
    if epoch != NA_U32:
        # Node gui gio RTC (gio dia phuong) duoi dang epoch khong doi mui gio
        payload["ThoiGian"] = datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    return node, payload


def apply_sensor_offsets(payload: dict) -> dict:
    """Cong sai so hieu chinh (SENSOR_OFFSETS) vao gia tri hop le. Khong dong
    vao truong da bao loi (-1). Do am gioi han 0-100, cac truong khac khong am
    (tru nhiet do)."""
    out = dict(payload)
    for key, offset in SENSOR_OFFSETS.items():
        if offset == 0.0 or key not in out or out[key] == SENSOR_ERROR_VALUE:
            continue
        v = out[key] + offset
        if key.endswith("humidity"):
            v = min(max(v, 0.0), 100.0)
        elif "temperature" not in key:
            v = max(v, 0.0)
        out[key] = v
    return out


def lora_receiver_loop():
    """Chay nen: nhan goi LoRa, giai ma, hieu chinh sai so, dua vao CUNG
    pipeline voi HTTP (process_incoming_sample)."""
    if not LORA_AVAILABLE:
        print("[LORA] Bo qua luong nhan LoRa (thieu thu vien).")
        return
    try:
        radio = SX1278()
        radio.begin()
        radio.start_rx()
    except Exception as e:
        print(f"[LORA] Khong khoi dong duoc module LoRa: {e}")
        print("[LORA] Edge van chay, nhan du lieu qua HTTP /esp32/data nhu cu.")
        return

    print(f"[LORA] Dang nghe {LORA_FREQ_HZ / 1e6:.0f} MHz, SF{LORA_SF}, BW{LORA_BW_HZ // 1000}k, "
          f"CR4/{LORA_CR}, sync 0x{LORA_SYNC_WORD:02X}, goi {LORA_PACKET_SIZE} byte")
    try:
        while True:
            try:
                res = radio.poll()
                if res is None:
                    time.sleep(0.01)
                    continue
                kind, data, rssi, snr = res
                if kind == "crc":
                    with _lora_stats_lock:
                        _lora_stats["crc"] += 1
                    print("[LORA] Goi loi CRC, bo qua.")
                elif len(data) != LORA_PACKET_SIZE:
                    print(f"[LORA] Sai do dai: nhan {len(data)} byte, can {LORA_PACKET_SIZE}. Bo qua.")
                else:
                    node, payload = lora_decode(data)
                    payload = apply_sensor_offsets(payload)
                    print(f"[LORA] Nhan goi tu node {node} (RSSI {rssi:.0f} dBm, SNR {snr:.1f} dB)")
                    with _lora_stats_lock:
                        _lora_stats["ok"] += 1
                        _lora_stats["rssi_sum"] += float(rssi)
                        _lora_stats["snr_sum"] += float(snr)
                    process_incoming_sample(payload, origin="lora")
            except Exception as e:
                print(f"[LORA] Loi xu ly 1 goi: {e}")
                time.sleep(0.5)
    finally:
        radio.close()


# ============================================================
# 1. SQLITE + BUFFER (Layer 2)
# ============================================================

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cols_sql = ", ".join(f'"{c}" REAL' for c in FEATURE_COLUMNS if c not in ("hour", "hour_sin", "hour_cos"))
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS sensor_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            hour REAL,
            hour_sin REAL,
            hour_cos REAL,
            {cols_sql},
            synced INTEGER DEFAULT 0
        )
    """)
    # Pipeline 8 (kien_truc.txt): hang doi gui bu khi mat mang. Dung cho cac
    # loi goi Cloud "fire-and-forget" (/ingest, /gru_dqn_log) - khong dung cho
    # P1/P2/P3 vi cac action do can phan hoi Cloud NGAY, gui bu sau khong con
    # y nghia thoi gian thuc.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cloud_retry_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL,
            body_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def insert_sample(sample: dict):
    conn = sqlite3.connect(DB_PATH)
    keys = ["timestamp"] + FEATURE_COLUMNS
    placeholders = ", ".join("?" for _ in keys)
    col_names = ", ".join(f'"{k}"' for k in keys)
    values = [sample[k] for k in keys]
    conn.execute(f"INSERT INTO sensor_data ({col_names}) VALUES ({placeholders})", values)
    conn.commit()
    conn.close()


def fetch_last_n_samples(n: int):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cols = ", ".join(['"timestamp"'] + [f'"{c}"' for c in FEATURE_COLUMNS])
    rows = conn.execute(f"SELECT {cols} FROM sensor_data ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    conn.close()
    rows = [dict(r) for r in rows]
    rows.reverse()
    return rows


# ============================================================
# 2. TIEN XU LY (Layer 1 -> Layer 2)
# ============================================================

def validate_payload(payload: dict):
    required = [c for c in FEATURE_COLUMNS if c not in ("hour", "hour_sin", "hour_cos")]
    missing = [c for c in required if c not in payload]
    if missing:
        return False, f"Thieu truong: {missing}"
    for c in required:
        if payload[c] == SENSOR_ERROR_VALUE:
            return False, f"Cam bien loi (gia tri {SENSOR_ERROR_VALUE}) o truong: {c}"
    return True, None


def preprocess_sample(payload: dict) -> dict:
    now = datetime.now()
    hour = now.hour + now.minute / 60.0
    sample = dict(payload)

    # ESP32 co the gui kem "ThoiGian" (vd: "2026-07-23 09:01:34") -> dung timestamp
    # nay thay vi gio server, de dung dung thoi diem doc cam bien thuc te.
    esp32_time = sample.pop("ThoiGian", None)
    if esp32_time:
        sample["timestamp"] = esp32_time
        try:
            dt = datetime.strptime(esp32_time, "%Y-%m-%d %H:%M:%S")
            hour = dt.hour + dt.minute / 60.0
        except ValueError:
            print(f"[CANH BAO] Khong parse duoc ThoiGian '{esp32_time}', dung gio server.")
            sample["timestamp"] = now.isoformat(timespec="seconds")
    else:
        sample["timestamp"] = now.isoformat(timespec="seconds")

    sample["hour"] = hour
    sample["hour_sin"] = math.sin(2 * math.pi * hour / 24)
    sample["hour_cos"] = math.cos(2 * math.pi * hour / 24)
    return sample


# ============================================================
# 3. GRU CLASSIFIER (ONNX) - CHAY THAT, khong mo phong
# ============================================================

_gru_session = None
_gru_scaler = None


def load_gru_session():
    global _gru_session
    if _gru_session is None and ort is not None:
        if not os.path.exists(GRU_MODEL_PATH):
            print(f"[CANH BAO] Khong tim thay {GRU_MODEL_PATH}")
            return None
        _gru_session = ort.InferenceSession(GRU_MODEL_PATH, providers=["CPUExecutionProvider"])
    return _gru_session


_gru_scaler_mean = None
_gru_scaler_scale = None


# ---------- [V2] Dac trung dau vao GRU doc tu gru_config.json ----------
# Ten dac trung (trong gru_config.json) -> khoa trong mau cua Edge
_GRU_RAW_KEY = {
    "Light(lux)": "light", "AirTemp(C)": "air_temperature", "AirHumidity(%)": "air_humidity",
    "SoilTemp(C)": "soil_temperature", "SoilHumidity(%)": "soil_humidity", "pH": "soil_pH",
    "N(mg/kg)": "soil_N", "P(mg/kg)": "soil_P", "K(mg/kg)": "soil_K", "EC(uS/cm)": "soil_EC",
    "Hour": "hour", "Hour_sin": "hour_sin", "Hour_cos": "hour_cos",
}
_PARAM_SAMPLE_KEY = {"AirTemp": "air_temperature", "AirHumidity": "air_humidity", "SoilTemp": "soil_temperature",
                     "SoilHumidity": "soil_humidity", "pH": "soil_pH"}
_OLD_GRU_FEATURES = ["Light(lux)", "AirTemp(C)", "AirHumidity(%)", "SoilTemp(C)", "SoilHumidity(%)",
                     "pH", "N(mg/kg)", "P(mg/kg)", "K(mg/kg)", "EC(uS/cm)", "Hour", "Hour_sin", "Hour_cos"]
_gru_feature_names = None
_labeling_cfg = None


def load_labeling_config():
    """labeling_config.json do notebook gan nhan tao ra (CUNG file voi notebook train va Cloud)."""
    global _labeling_cfg
    if _labeling_cfg is None:
        if not os.path.exists(LABELING_CONFIG_PATH):
            return None
        with open(LABELING_CONFIG_PATH, "r", encoding="utf-8") as f:
            _labeling_cfg = json.load(f)
        print(f"[LABELING] Da load {LABELING_CONFIG_PATH} (phien ban {_labeling_cfg.get('version')}, "
              f"can nhan {_labeling_cfg.get('normal_max')}/{_labeling_cfg.get('warning_max')})")
    return _labeling_cfg


def get_gru_feature_names() -> list:
    """Danh sach dac trung THEO DUNG THU TU model da hoc (gru_config.json -> config.features).
    Khong co thi dung bo 13 dac trung cu."""
    global _gru_feature_names
    if _gru_feature_names is None:
        names = None
        if os.path.exists(GRU_CONFIG_PATH):
            with open(GRU_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            names = (cfg.get("config") or {}).get("features")
        _gru_feature_names = list(names) if names else list(_OLD_GRU_FEATURES)
        print(f"[GRU] Dac trung dau vao ({len(_gru_feature_names)}): {_gru_feature_names}")
    return _gru_feature_names


def parameter_score_edge(value: float, p: str, lcfg: dict) -> int:
    """Diem 0/1/2, dai LIEN TUC - phai giong het parameter_score() trong 03_Labeling_v2."""
    t = lcfg["thresholds"][p]
    lo, hi = t["optimal"]
    if lo <= value <= hi:
        return 0
    if t["warn_low"] <= value < lo or hi < value <= t["warn_high"]:
        return 1
    return 2


def derived_scores(sample: dict) -> dict:
    """5 diem band + HealthScore tinh tu 1 mau, theo labeling_config.json."""
    lcfg = load_labeling_config()
    if lcfg is None:
        raise RuntimeError(f"GRU can dac trung dan xuat (HealthScore...) nhung khong thay {LABELING_CONFIG_PATH}. "
                           f"Chep labeling_config.json (tu notebook gan nhan) vao cung thu muc voi Edge_system.py.")
    scores = {p: parameter_score_edge(sample[_PARAM_SAMPLE_KEY[p]], p, lcfg) for p in _PARAM_SAMPLE_KEY}
    hs = sum(scores[p] * lcfg["weights"][p] for p in scores)
    return {"scores": scores, "hs": hs}


def gru_feature_value(name: str, sample: dict, derived: dict):
    if name in _GRU_RAW_KEY:
        return sample[_GRU_RAW_KEY[name]]
    if name.endswith("_Score"):
        return derived["scores"][name[:-len("_Score")]]
    if name == "HealthScore":
        return derived["hs"]
    raise KeyError(f"Dac trung '{name}' trong gru_config.json khong biet cach tinh o Edge")


def build_gru_matrix(samples: list) -> np.ndarray:
    names = get_gru_feature_names()
    need_derived = any(n.endswith("_Score") or n == "HealthScore" for n in names)
    rows = []
    for s in samples:
        d = derived_scores(s) if need_derived else None
        rows.append([gru_feature_value(n, s, d) for n in names])
    return np.array(rows, dtype=np.float32)


def load_gru_scaler():
    """Doc scaler_mean/scaler_scale NHUNG SAN trong gru_config.json (dung cau
    truc that: {"config": {...}, "scaler_mean": [...], "scaler_scale": [...]}),
    KHONG PHAI file .pkl rieng (do la doan sai lam luc dau khi chua co file
    that de xem, xin loi vi thieu sot nay)."""
    global _gru_scaler_mean, _gru_scaler_scale
    if _gru_scaler_mean is not None:
        return _gru_scaler_mean, _gru_scaler_scale
    if not os.path.exists(GRU_CONFIG_PATH):
        print(f"[CANH BAO NGHIEM TRONG] Khong tim thay {GRU_CONFIG_PATH} - "
              f"GRU dang chay VOI DU LIEU THO CHUA CHUAN HOA, ket qua co the SAI/BAO HOA!")
        return None, None
    with open(GRU_CONFIG_PATH, "r") as f:
        cfg = json.load(f)
    if "scaler_mean" not in cfg or "scaler_scale" not in cfg:
        print(f"[CANH BAO NGHIEM TRONG] {GRU_CONFIG_PATH} khong co scaler_mean/scaler_scale - "
              f"GRU dang chay VOI DU LIEU THO CHUA CHUAN HOA!")
        return None, None
    _gru_scaler_mean = np.array(cfg["scaler_mean"], dtype=np.float32)
    _gru_scaler_scale = np.array(cfg["scaler_scale"], dtype=np.float32)
    print(f"[GRU SCALER] Da load thanh cong tu {GRU_CONFIG_PATH} "
          f"({len(_gru_scaler_mean)} feature, khop voi so dac trung cua model={len(get_gru_feature_names())}: "
          f"{'OK' if len(_gru_scaler_mean) == len(get_gru_feature_names()) else 'LOI SO LUONG!'})")
    return _gru_scaler_mean, _gru_scaler_scale


def apply_scaler_or_identity(x: np.ndarray) -> np.ndarray:
    """Chuan hoa thu cong: (x - mean) / scale, dung mean/scale lay tu
    gru_config.json (khong can file .pkl sklearn rieng)."""
    mean, scale = load_gru_scaler()
    if mean is not None and scale is not None:
        return (x - mean) / scale
    return x


def run_gru_classifier(samples: list) -> dict:
    session = load_gru_session()
    if session is None:
        return {
            "class": "Normal",
            "probabilities": {"Normal": 1.0, "Warning": 0.0, "Danger": 0.0},
            "severity": 0.0,
            "note": "GIA LAP - khong tim thay model ONNX",
        }

    feat_names = get_gru_feature_names()
    arr_raw = build_gru_matrix(samples)                                   # [V2] dac trung theo gru_config.json
    arr = arr_raw.reshape(1, len(samples), len(feat_names))  # (batch, seq_len, features)
    arr = apply_scaler_or_identity(arr)

    # DEBUG: kiem tra input co thuc su thay doi giua cac lan goi khong, va
    # xem output tho (truoc softmax) cua ONNX de xac dinh loi nam o buoc nao.
    print(f"[GRU DEBUG] input tho: min={arr_raw.min():.2f} max={arr_raw.max():.2f} mean={arr_raw.mean():.2f}")
    print(f"[GRU DEBUG] input sau scale: min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f}")
    print(f"[GRU DEBUG] mau CUOI (dac trung dau vao, dung thu tu model): {dict(zip(feat_names, arr_raw[-1].tolist()))}")

    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: arr})
    probs = np.asarray(outputs[0]).reshape(-1)
    print(f"[GRU DEBUG] output tho tu ONNX (truoc chuan hoa lai): {probs.tolist()}")

    if probs.min() < 0 or probs.max() > 1 or not np.isclose(probs.sum(), 1.0, atol=1e-2):   # logits -> softmax
        e = np.exp(probs - np.max(probs))
        probs = e / e.sum()

    probabilities = {CLASS_LABELS[i]: float(probs[i]) for i in range(len(CLASS_LABELS))}
    pred_class = CLASS_LABELS[int(np.argmax(probs))]
    severity = sum(probabilities[c] * SEVERITY_WEIGHTS[c] for c in CLASS_LABELS)

    return {"class": pred_class, "probabilities": probabilities, "severity": round(severity, 4)}


# ============================================================
# 4. STATE BUILDER 7D (Layer 3) - CHAY THAT
# ============================================================

def check_network_status_level() -> int:
    """Do dung theo env.py/config.py: 0=GOOD, 1=NORMAL, 2=POOR (dua tren latency ms
    khi ket noi TCP toi CLOUD_CHECK_HOST). Nguong lay tu config.py:
    net_good_latency=50ms, net_poor_latency=150ms."""
    try:
        t0 = time.time()
        s = socket.create_connection(CLOUD_CHECK_HOST, timeout=2.0)
        latency_ms = (time.time() - t0) * 1000
        s.close()
        if latency_ms <= 50:
            return 0  # GOOD
        elif latency_ms <= 150:
            return 1  # NORMAL
        else:
            return 2  # POOR
    except OSError:
        return 2  # Mat ket noi -> coi nhu POOR (xau nhat)


MAX_COOLDOWN_MIN = 120.0  # tran chuan hoa cooldown, dung theo env.py MAX_COOLDOWN
MAX_CONSEC = 20.0         # tran chuan hoa consecutive warning, dung theo env.py MAX_CONSEC


def build_state_7d(gru_result: dict) -> np.ndarray:
    with _state_lock:
        now = time.time()
        # Cooldown = so PHUT thuc te da troi qua tu lan goi Cloud (P1/P2/P3) GAN
        # NHAT, dem XUOI (tang dan), KHONG phai dem nguoc. Dung dung chieu nhu
        # env.py: cooldown=0 nghia la "vua moi goi", cooldown lon nghia la "da
        # lau roi, san sang goi lai".
        minutes_since_last_call = (now - runtime_state["last_cloud_call_time"]) / 60.0
        if COOLDOWN_SEMANTICS == "env":
            # [V3.3] env.py cho cooldown = 0 ngay buoc ke tiep sau khi goi Cloud, con Edge do o DAU chu ky ke (da troi 1 chu ky) nen tru di 1 chu ky
            minutes_since_last_call = max(0.0, minutes_since_last_call - GRU_INTERVAL_SEC / 60.0)
        cooldown_norm = min(minutes_since_last_call, MAX_COOLDOWN_MIN) / MAX_COOLDOWN_MIN
        consecutive_warning_norm = min(runtime_state["consecutive_warning"], MAX_CONSEC) / MAX_CONSEC

    risk_index = {"Normal": 0.0, "Warning": 0.5, "Danger": 1.0}[gru_result["class"]]
    severity = gru_result["severity"]
    network_level = check_network_status_level()  # 0=GOOD,1=NORMAL,2=POOR
    network_norm = network_level / 2.0
    cpu = psutil.cpu_percent(interval=0.2) / 100.0
    ram = psutil.virtual_memory().percent / 100.0

    state = np.array([
        risk_index, severity, network_norm, cpu, ram,
        cooldown_norm, consecutive_warning_norm,
    ], dtype=np.float32).reshape(1, 7)
    return state


# ============================================================
# 5. DQN-CAECO (ONNX) - CHAY THAT
# ============================================================

_dqn_session = None


def load_dqn_session():
    global _dqn_session
    if _dqn_session is None and ort is not None:
        if not os.path.exists(DQN_MODEL_PATH):
            print(f"[CANH BAO] Khong tim thay {DQN_MODEL_PATH}")
            return None
        _dqn_session = ort.InferenceSession(DQN_MODEL_PATH, providers=["CPUExecutionProvider"])
    return _dqn_session


def run_dqn_caeco(state_7d: np.ndarray) -> tuple:
    """Tra ve (action, state_debug, q_debug) - 2 gia tri sau dung de luu len
    Cloud (gru_dqn_history), phuc vu ve bang/bieu do hanh vi DQN cho khoa luan."""
    session = load_dqn_session()
    state_names = ["risk", "severity", "network", "cpu", "ram", "cooldown", "consec_warning"]
    state_debug = {n: round(float(v), 4) for n, v in zip(state_names, state_7d.reshape(-1))}

    if session is None:
        return "P0_AUTONOMOUS", state_debug, {}

    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: state_7d})
    q_values = np.asarray(outputs[0]).reshape(-1)
    action_idx = int(np.argmax(q_values))

    q_debug = {ACTION_LABELS[i]: round(float(q_values[i]), 4) for i in range(len(ACTION_LABELS))}
    print(f"[DQN DEBUG] state={state_debug}")
    print(f"[DQN DEBUG] Q-values={q_debug}")

    return ACTION_LABELS[action_idx], state_debug, q_debug


# ============================================================
# 6. SAFETY RULES - dung du 3 quy tac theo kien_truc.txt (logic that,
# chi phan chap hanh relay/GPIO la mo phong vi chua co phan cung that)
# ============================================================

def check_sensor_error(latest_sample: dict) -> tuple:
    """Kiem tra cam bien loi (dung chung cho ca Van va Mai che)."""
    sensor_fields = [c for c in FEATURE_COLUMNS if c not in ("hour", "hour_sin", "hour_cos", "battery_voltage")]
    for field in sensor_fields:
        if latest_sample.get(field) == SENSOR_ERROR_VALUE:
            return False, f"Cam bien loi (gia tri {SENSOR_ERROR_VALUE} o '{field}')"
    return True, "OK"


def check_safety_before_irrigation(latest_sample: dict) -> tuple:
    """Kiem tra truoc khi cho phep lenh MO van. Tra ve (True/False, ly do)."""
    # Quy tac 1: Khong tuoi khi dat dang ung nuoc.
    if latest_sample.get("soil_humidity", 0) >= SAFETY_MAX_SOIL_HUMIDITY_FOR_IRRIGATION:
        return False, "Dat dang ung nuoc -> tu choi lenh tuoi"

    # Quy tac 2: Ngat/tu choi neu cam bien loi.
    ok, reason = check_sensor_error(latest_sample)
    if not ok:
        return False, f"{reason} -> tu choi lenh tuoi"

    # Quy tac 3: Khong mo van qua thoi gian toi da (chi ap dung khi van dang MO).
    with _state_lock:
        opened_since = runtime_state["valve_open_since"]
    if opened_since is not None:
        minutes_open = (time.time() - opened_since) / 60.0
        if minutes_open >= SAFETY_MAX_VALVE_OPEN_MINUTES:
            return False, f"Van da mo {minutes_open:.1f} phut, vuot toi da {SAFETY_MAX_VALVE_OPEN_MINUTES} phut -> tu choi mo them"

    return True, "OK"


def check_safety_before_shade(latest_sample: dict) -> tuple:
    """Kiem tra truoc khi dieu khien Mai che. Khac Van, kien_truc.txt khong
    quy dinh quy tac rieng cho mai che (khong co gioi han thoi gian/dat ung
    nuoc lien quan) - chi ap dung chung Quy tac 2 (cam bien loi)."""
    ok, reason = check_sensor_error(latest_sample)
    if not ok:
        return False, f"{reason} -> tu choi lenh dieu khien mai che"
    return True, "OK"


def auto_close_valve_if_overtime():
    """Quy tac 3 (phan tu dong): neu bom chay qua SAFETY_MAX_VALVE_OPEN_MINUTES
    thi dung ngay. Voi che do chay theo xung (vai giay) quy tac nay gan nhu
    khong bao gio kich hoat, giu lai lam lop bao ve cuoi."""
    with _state_lock:
        opened_since = runtime_state["valve_open_since"]
    if opened_since is None:
        return
    minutes_open = (time.time() - opened_since) / 60.0
    if minutes_open >= SAFETY_MAX_VALVE_OPEN_MINUTES:
        print(f"[SAFETY RULES] Bom chay {minutes_open:.1f} phut, vuot nguong "
              f"{SAFETY_MAX_VALVE_OPEN_MINUTES} phut -> DUNG BOM.")
        pump_stop_now()


# ============================================================
# 7. XU LY ACTION P0/P1/P2/P3
# ============================================================

def auto_irrigation_check(samples: list) -> str:
    """[V3.2] Tuoi bao ve: KHONG phu thuoc nhan GRU / hanh dong DQN. Moi chu ky xem TRUNG VI 5 mau gan nhat (chong 1 mau loi):
       - < IRRIGATE_BELOW  -> can tuoi: bom 1 xung qua Safety Rules (khong tuoi khi qua uot > IRRIGATION_BLOCK_ABOVE, cam bien loi,
         gioi han so xung/gio, khoang cach toi thieu giua 2 xung)
       - >= IRRIGATE_BELOW -> KHONG can tuoi.
    Tra ve: off | khong_du_mau | khong_can | da_tuoi | bi_chan"""
    if not AUTO_IRRIGATION:
        return "off"
    vals = [s.get("soil_humidity") for s in samples[-5:] if s.get("soil_humidity") is not None]
    if len(vals) < 3:
        return "khong_du_mau"
    med = sorted(vals)[len(vals) // 2]
    if med >= IRRIGATE_BELOW:
        return "khong_can"
    print(f"[TUOI BAO VE] Do am dat (trung vi 5 mau) = {med:.1f}% < {IRRIGATE_BELOW:g}% -> can tuoi.")
    started = apply_pump(True, source="AUTO (tuoi bao ve)")
    _x_event("AUTO_IRRIGATION", f"median_soil_h={med:.1f}<{IRRIGATE_BELOW:g}", "started" if started else "blocked")
    return "da_tuoi" if started else "bi_chan"


def handle_action(action: str, gru_result: dict, latest_sample: dict):
    print(f"\n===== DQN-CAECO chon action: {action} =====")

    if action == "P0_AUTONOMOUS":
        # Khong can thiet bi/Cloud gi them -> giong het ban FULL
        print("[P0] Edge tiep tuc tu giam sat, KHONG goi Cloud AI.")

    elif action == "P1_FORECAST":
        with _state_lock:
            runtime_state["last_cloud_call_time"] = time.time()
        ok, result = call_cloud("/forecast")
        if ok:
            print("[P1] Cloud LSTM Forecast:")
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(f"[P1] LOI goi Cloud: {result}")

    elif action == "P2_DECISION":
        with _state_lock:
            runtime_state["last_cloud_call_time"] = time.time()
        agent_body = {
            "node_id": NODE_ID,
            "sensor_data": latest_sample,   # Cloud tu doi ten field (soil_pH -> ph...)
            "gru_result": gru_result,        # Cloud tu doi dinh dang (severity so -> nhan chu...)
            "dqn_action": action,
        }
        print("[P2] Dang goi AI Agent tren Cloud (co the mat 17-32s do LLM 7B)...")
        ok, result = call_cloud("/agent", agent_body, long_timeout=True)
        if ok:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(f"[P2] LOI goi Cloud: {result}")

    elif action == "P3_EMERGENCY":
        print("[P3] CANH BAO KHAN CAP!")
        with _state_lock:
            runtime_state["last_cloud_call_time"] = time.time()
        buzz_danger_alert()
        print("     -> Buzzer bip-tat 5 giay (LED do da bat tu buoc GRU, khong phu thuoc Cloud)")

        # ===== NGOAI LE CO CHU DICH: P3 truc tiep kich hoat actuator =====
        # Day la truong hop DUY NHAT quyet dinh cua AI (GRU -> DQN chon P3) dan
        # toi dieu khien thiet bi: muc Danger da xac nhan, uu tien toc do phan
        # ung. Thu tu: mai che TRUOC (rui ro thap); neu mai che DA mo san ma
        # nhiet van cao thi leo thang bat bom lam mat boc hoi. Bom luon di qua
        # Safety Rules (khong tuoi khi dat dang ung nuoc).
        air_temp_raw = latest_sample.get("air_temperature")
        soil_temp_raw = latest_sample.get("soil_temperature")
        soil_hum_raw = latest_sample.get("soil_humidity")

        temp_is_cause = (
            (air_temp_raw is not None and air_temp_raw >= SAFETY_HARD_AIR_TEMP_OPEN_SHADE) or
            (soil_temp_raw is not None and soil_temp_raw >= SAFETY_HARD_SOIL_TEMP_OPEN_SHADE)
        )

        if temp_is_cause:
            if get_shade_state() != "open":
                print(f"[P3 AUTO] Nhiet do vuot nguong cung (khi={air_temp_raw}C, dat={soil_temp_raw}C) "
                      f"-> tu dong MO mai che (uu tien 1).")
                apply_shade(True, source="AUTO (P3 - bao ve nhiet do)")
            else:
                if HEAT_ESCALATION_PUMP:
                    print("[P3 AUTO] Mai che DA mo san ma nhiet van cao -> leo thang, bat bom lam mat boc hoi.")
                    apply_pump(True, source="AUTO (P3 - leo thang lam mat)")
                else:
                    print("[P3 AUTO] Mai che DA mo san ma nhiet van cao -> KHONG bat bom (HEAT_ESCALATION_PUMP=0: khong tuoi chi vi nong).")
                    _x_event("PUMP_BLOCKED", "AUTO (P3 - leo thang lam mat)", "heat_escalation_disabled")
        else:
            print(f"[P3 AUTO] Nhiet do (khi={air_temp_raw}C, dat={soil_temp_raw}C) chua vuot nguong cung "
                  f"-> khong tac dong mai che.")

        if soil_hum_raw is not None and soil_hum_raw < SAFETY_HARD_SOIL_HUMIDITY_LOW_OPEN_VALVE:
            print(f"[P3 AUTO] Do am dat {soil_hum_raw}% qua thap -> bat bom tuoi.")
            apply_pump(True, source="AUTO (P3 - bao ve do am dat)")

        alert_body = {"node_id": NODE_ID, "sensor_data": latest_sample, "gru_result": gru_result}
        ok, result = call_cloud("/alert", alert_body)
        if ok:
            print(f"     -> Da gui Cloud Alert Service: {result}")
        else:
            print(f"     -> LOI gui Cloud Alert Service: {result} (canh bao Edge van da kich hoat o tren)")

    with _state_lock:
        runtime_state["last_action"] = action


# ============================================================
# 8. VONG LAP GIAM SAT GRU + DQN
# ============================================================

def _send_gru_dqn_log(body: dict):
    ok, result = call_cloud("/gru_dqn_log", body)
    if not ok:
        print(f"[GRU_DQN_LOG] That bai, xep vao hang doi gui bu (Pipeline 8): {result}")
        queue_for_retry("/gru_dqn_log", body)


_cycle_lock = threading.Lock()   # tuan tu hoa chu ky: timer va /debug/run_cycle khong chay chong nhau


def _ts_to_epoch(ts: str):
    """Timestamp cua mau ('YYYY-MM-DD HH:MM:SS' hoac ISO co chu T) -> epoch (gio dia phuong cua Pi)."""
    try:
        return datetime.fromisoformat(str(ts)).timestamp()
    except (ValueError, TypeError):
        return None


def _log_experiment_cycle(*, source, started_at, t_gru, t_dec, t_act, samples, gru_result, state_debug, q_debug,
                          action, consec_after, shade_before, cloud_calls, irrigation=""):
    """Ghi 1 dong vao <exp_id>_cycles.csv. KHONG bao gio lam hong chu ky giam sat (loi chi in canh bao)."""
    if _xlog is None:
        return
    last = samples[-1]
    cls = gru_result["class"]
    probs = gru_result.get("probabilities") or {}

    # Dap an theo cong thuc gan nhan (cung labeling_config.json voi GRU)
    hs, true_cls = "", ""
    try:
        lcfg = load_labeling_config()
        hs = derived_scores(last)["hs"]
        true_cls = "Normal" if hs <= lcfg["normal_max"] else ("Warning" if hs <= lcfg["warning_max"] else "Danger")
    except Exception as e:
        print(f"[EXPERIMENT LOG] Khong tinh duoc nhan cong thuc: {e}")

    # Tuoi cua mau (do tre cam bien -> quyet dinh); luu y lech dong ho Node/Pi neu co
    ep = _ts_to_epoch(last.get("timestamp"))
    sample_age = round(started_at - ep, 1) if ep is not None else ""

    origins = set(_sample_origins)
    window_origin = "unknown" if not origins else (next(iter(origins)) if len(origins) == 1 else "mixed")

    # LoRa: so goi / loi CRC / RSSI, SNR trung binh tu chu ky truoc
    with _lora_stats_lock:
        d_ok = _lora_stats["ok"] - _lora_snapshot["ok"]
        d_crc = _lora_stats["crc"] - _lora_snapshot["crc"]
        d_rssi = _lora_stats["rssi_sum"] - _lora_snapshot["rssi_sum"]
        d_snr = _lora_stats["snr_sum"] - _lora_snapshot["snr_sum"]
        _lora_snapshot.update(_lora_stats)

    # Cuoc goi Cloud cua chinh action (P1 /forecast, P2 /agent, P3 /alert)
    decision = next((c for c in cloud_calls if c["path"] in ("/forecast", "/agent", "/alert")), None)
    cloud_result = ""
    if decision:
        body = decision.get("body") or {}
        cloud_result = body.get("forecast_class") or body.get("risk_level") or ("alert_logged" if body.get("alert_logged") else "")

    # Lenh thiet bi do P3 tu kich hoat trong chu ky nay
    with _act_log_lock:
        mine = [a for a in _act_log if a["t"] >= started_at and a["source"].startswith("AUTO (P3")]
    pump_cmds = sum(1 for a in mine if a["device"] == "pump" and a["result"] == "started")
    shade_cmds = sum(1 for a in mine if a["device"] == "shade" and a["result"] == "started")
    blocked = "|".join(f'{a["device"]}:{a["reason"]}' for a in mine if a["result"] == "blocked")

    consec_norm = float(state_debug.get("consec_warning", 0.0))
    now = time.time()
    row = {
        "cycle_id": runtime_state["cycle_id"] + 1, "time_iso": datetime.fromtimestamp(started_at).isoformat(timespec="seconds"),
        "epoch": round(started_at, 3), "trigger": source, "window_origin": window_origin,
        "sample_ts": last.get("timestamp", ""), "sample_age_s": sample_age,
        "air_t": last.get("air_temperature"), "air_h": last.get("air_humidity"), "soil_t": last.get("soil_temperature"),
        "soil_h": last.get("soil_humidity"), "ph": last.get("soil_pH"), "light": last.get("light"),
        "battery_v": last.get("battery_voltage"),
        "lora_ok": d_ok, "lora_crc_err": d_crc,
        "lora_rssi_mean": round(d_rssi / d_ok, 1) if d_ok else "", "lora_snr_mean": round(d_snr / d_ok, 1) if d_ok else "",
        "hs_formula": hs, "true_class": true_cls, "gru_class": cls,
        "gru_p_normal": probs.get("Normal", ""), "gru_p_warning": probs.get("Warning", ""), "gru_p_danger": probs.get("Danger", ""),
        "gru_severity": gru_result.get("severity", ""), "gru_correct": (1 if cls == true_cls else 0) if true_cls else "",
        "st_risk": state_debug.get("risk"), "st_severity": state_debug.get("severity"), "st_network": state_debug.get("network"),
        "st_cpu": state_debug.get("cpu"), "st_ram": state_debug.get("ram"), "st_cooldown": state_debug.get("cooldown"),
        "st_consec": state_debug.get("consec_warning"),
        "q_p0": q_debug.get("P0_AUTONOMOUS", ""), "q_p1": q_debug.get("P1_FORECAST", ""),
        "q_p2": q_debug.get("P2_DECISION", ""), "q_p3": q_debug.get("P3_EMERGENCY", ""),
        "dqn_action": action,
        "rule_action": xlog.rule_policy(cls, consec_norm),
        "always_cloud_action": xlog.always_cloud_policy(cls, consec_norm),
        "edge_only_action": xlog.edge_only_policy(cls, consec_norm),
        "cloud_endpoint": decision["path"] if decision else "", "cloud_called": 1 if decision else 0,
        "cloud_http_ok": (1 if decision["http_ok"] else 0) if decision else "",
        "cloud_body_ok": (1 if decision["body_ok"] else 0) if decision else "",
        "cloud_latency_s": decision["latency_s"] if decision else "", "cloud_wasted_s": decision["wasted_s"] if decision else "",
        "cloud_host": decision["host"] if decision else "", "cloud_error": decision["error"] if decision else "",
        "cloud_result": cloud_result,
        "p3_pump_cmds": pump_cmds, "p3_shade_cmds": shade_cmds, "p3_blocked": blocked, "auto_irrigation": irrigation,
        "buzzer": 1 if action == "P3_EMERGENCY" else 0, "shade_state_before": shade_before,
        "cpu_temp_c": xlog.cpu_temp_c(),
        "t_gru_s": round(t_gru - started_at, 3), "t_decision_s": round(t_dec - started_at, 3),
        "t_action_s": round(t_act - t_dec, 3), "cycle_duration_s": round(now - started_at, 3),
    }
    _xlog.log_cycle(row)


def run_monitoring_cycle(advance_minutes: float = 0.0, source: str = "timer") -> dict:
    """1 chu ky GIAM SAT THAT: GRU -> LED -> cap nhat consec -> State 7D -> DQN ->
    LCD -> thuc thi action (handle_action: Cloud, buzzer, bom, mai che) -> log len Cloud.
    Dung CHUNG cho vong lap timer (production) va /debug/run_cycle (test), de test
    chay DUNG code that, khong ep action.

    advance_minutes > 0 (CHI de test): 'tua nhanh' dong ho cooldown them N phut truoc
    khi build state, mo phong nhip 10 phut/chu ky ma khong phai cho that. Production
    luon dung 0.

    [V3] Moi chu ky ghi 1 dong vao <exp_id>_cycles.csv (xem experiment_logger.py)."""
    with _cycle_lock:
        started_at = time.time()
        auto_close_valve_if_overtime()  # Safety Rule 3, kiem tra doc lap voi GRU

        samples = fetch_last_n_samples(GRU_WINDOW)
        if len(samples) < GRU_WINDOW:
            msg = f"Chua du {GRU_WINDOW} mau (hien co {len(samples)}), bo qua chu ky nay."
            print(f"[GRU] {msg}")
            _x_event("CYCLE_SKIPPED", msg, len(samples))
            return {"ok": False, "error": msg}

        db_count_at_start = fetch_total_sample_count()
        if advance_minutes:
            with _state_lock:
                runtime_state["last_cloud_call_time"] -= advance_minutes * 60.0
            print(f"[TEST] Tua nhanh dong ho cooldown them {advance_minutes} phut.")

        _cloud_tls.calls = []   # [V3] bat dau ghi cac cuoc goi Cloud cua chu ky nay
        try:
            gru_result = run_gru_classifier(samples)
            t_gru = time.time()
            print("\n----- GRU Classifier -----")
            print(json.dumps(gru_result, indent=2, ensure_ascii=False))

            update_status_led(gru_result["class"])  # LED theo GRU, bat ngay truoc khi goi Cloud

            with _state_lock:
                runtime_state["last_gru_result"] = gru_result
                if gru_result["class"] in ("Warning", "Danger"):
                    runtime_state["consecutive_warning"] = min(
                        runtime_state["consecutive_warning"] + 1, int(MAX_CONSEC)
                    )
                else:
                    runtime_state["consecutive_warning"] = 0
                consec_after = runtime_state["consecutive_warning"]

            if gru_result["class"] == "Danger":
                print("[SAFETY] GRU phat hien DANGER -> LED do da bat, canh bao Edge ngay.")

            state_7d = build_state_7d(gru_result)
            action, state_debug, q_debug = run_dqn_caeco(state_7d)
            t_dec = time.time()
            shade_before = get_shade_state()
            set_lcd_status(gru_result["class"], action)  # LCD dong 4: class + P0-P3
            handle_action(action, gru_result, samples[-1])
            irrigation = ""
            if action != "P3_EMERGENCY":      # P3 da tu xu ly luat dat kho; tranh tuoi 2 lan trong 1 chu ky
                try:
                    irrigation = auto_irrigation_check(samples)
                except Exception as e:
                    print(f"[TUOI BAO VE] LOI: {e}")
            t_act = time.time()
            cloud_calls = list(getattr(_cloud_tls, "calls", None) or [])
        finally:
            _cloud_tls.calls = None

        # Day lich su GRU + DQN len Cloud Database.
        gru_dqn_body = {"node_id": NODE_ID, "gru_class": gru_result["class"], "dqn_action": action}
        threading.Thread(target=lambda: _send_gru_dqn_log(gru_dqn_body), daemon=True).start()

        try:   # [V3] log thuc nghiem - khong bao gio lam hong chu ky
            _log_experiment_cycle(source=source, started_at=started_at, t_gru=t_gru, t_dec=t_dec, t_act=t_act,
                                  samples=samples, gru_result=gru_result, state_debug=state_debug, q_debug=q_debug,
                                  action=action, consec_after=consec_after, shade_before=shade_before,
                                  cloud_calls=cloud_calls, irrigation=irrigation)
        except Exception as e:
            print(f"[EXPERIMENT LOG] Loi ghi log chu ky: {e}")

        with _state_lock:
            runtime_state["cycle_id"] += 1
            cycle = {
                "id": runtime_state["cycle_id"], "source": source,
                "started_at": started_at, "finished_at": time.time(),
                "db_count_at_start": db_count_at_start, "advance_minutes": advance_minutes,
                "gru_result": gru_result, "state": state_debug, "q_values": q_debug,
                "action": action, "consecutive_warning": consec_after,
            }
            runtime_state["last_cycle"] = cycle
        return {"ok": True, "cycle": cycle}


def monitoring_loop():
    while True:
        time.sleep(GRU_INTERVAL_SEC)
        try:
            run_monitoring_cycle(source="timer")
        except Exception as e:
            print(f"[CHU KY GRU/DQN] LOI: {e}")   # khong de luong giam sat chet vi 1 loi


# ============================================================
# 9. FLASK APP - nhan du lieu tu ESP32
# ============================================================

def queue_for_retry(path: str, body: dict):
    """Xep 1 request that bai vao hang doi de gui bu sau (Pipeline 8)."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO cloud_retry_queue (path, body_json, created_at) VALUES (?, ?, ?)",
        (path, json.dumps(body, ensure_ascii=False), datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()


def cloud_retry_loop():
    """Chay nen, moi 30 giay thu gui lai cac request dang xep hang - Pipeline 8:
    'co mang tro lai -> gui bu theo timestamp'. Gui theo dung thu tu da xep
    hang (ORDER BY id = thu tu thoi gian tao)."""
    while True:
        time.sleep(30)
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM cloud_retry_queue ORDER BY id LIMIT 50").fetchall()
        for row in rows:
            body = json.loads(row["body_json"])
            ok, _ = call_cloud(row["path"], body)
            if ok:
                conn.execute("DELETE FROM cloud_retry_queue WHERE id = ?", (row["id"],))
                conn.commit()
            else:
                break  # van con mat mang -> dung, thu lai chu ky sau
        conn.close()


def sync_sample_to_cloud(sample: dict):
    """Pipeline 1: dong bo LIEN TUC len Cloud, khong phu thuoc DQN. Ten field
    trong `sample` (FEATURE_COLUMNS) da khop san voi Cloud IngestPayload,
    khong can adapter doi ten."""
    body = {
        "node_id": NODE_ID,
        "timestamp": sample["timestamp"],
        "light": sample["light"],
        "air_temperature": sample["air_temperature"],
        "air_humidity": sample["air_humidity"],
        "soil_temperature": sample["soil_temperature"],
        "soil_humidity": sample["soil_humidity"],
        "soil_pH": sample["soil_pH"],
        "soil_N": sample["soil_N"],
        "soil_P": sample["soil_P"],
        "soil_K": sample["soil_K"],
        "soil_EC": sample["soil_EC"],
        "battery_voltage": sample.get("battery_voltage"),
    }
    ok, result = call_cloud("/ingest", body)
    if not ok:
        print(f"[DONG BO CLOUD] That bai, xep vao hang doi gui bu (Pipeline 8): {result}")
        queue_for_retry("/ingest", body)


app = Flask(__name__)

DEBUG_ENDPOINTS = os.environ.get("DEBUG_ENDPOINTS", "1") != "0"   # 0 = khoa /debug/* (ep bom, coi, chu ky...) khi chay thuc nghiem nhieu ngay


@app.before_request
def _block_debug_endpoints():
    if not DEBUG_ENDPOINTS and request.path.startswith("/debug/"):
        return jsonify({"ok": False, "error": "endpoint /debug/* dang tat (DEBUG_ENDPOINTS=0)"}), 403


def process_incoming_sample(payload: dict, origin: str = "http") -> tuple:
    """Xu ly 1 mau tu bat ky nguon nao (LoRa hoac HTTP): kiem tra, luu SQLite,
    cap nhat LCD, dong bo Cloud. Tra ve (True, None) hoac (False, ly do).
    [V3] origin = "lora" | "http" (mau bom tu menu test la "http") - ghi vao log thuc nghiem de tach du lieu that/test."""
    ok, err = validate_payload(payload)
    if not ok:
        print(f"[LOI DU LIEU] {err}")
        return False, err

    sample = preprocess_sample(payload)
    insert_sample(sample)
    _sample_origins.append(origin)
    print(f"[NHAN DU LIEU] {sample['timestamp']} - da luu SQLite.")
    refresh_lcd(sample)

    # Pipeline 1: du lieu LUON duoc dong bo len Cloud, khong phu thuoc action DQN.
    threading.Thread(target=sync_sample_to_cloud, args=(sample,), daemon=True).start()
    return True, None


@app.route("/esp32/data", methods=["POST"])
def receive_esp32_data():
    """Nhan qua HTTP - giu lai song song voi LoRa de tien test bang curl."""
    payload = request.get_json(force=True, silent=True)
    if payload is None:
        return jsonify({"ok": False, "error": "JSON khong hop le"}), 400
    ok, err = process_incoming_sample(payload)
    if not ok:
        return jsonify({"ok": False, "error": err}), 400
    return jsonify({"ok": True}), 200


# ============================================================
# AUTO MODE - Edge dinh ky doc lenh dieu khien tu Cloud (App ghi vao
# Firestore) va tu thuc thi qua Safety Rules. Dong kin luong "Lenh da xac
# thuc" trong so do kien truc tong (Layer 5 -> 4 -> 2 -> 1).
# ============================================================

CONTROL_POLL_INTERVAL_SEC = float(os.environ.get("CONTROL_POLL_INTERVAL_SEC", "2"))   # [V3.1] V3: 60s -> lenh tu App tre toi 1 phut va lenh bat-tat nhanh bi bo lo. 5s = ~17.000 lan doc Firestore/ngay (goi mien phi 50.000)


def is_time_in_window(schedule: dict) -> bool:
    """Kiem tra thoi gian hien tai co nam trong khung [start, end) cua lich
    hen gio khong. Ho tro ca truong hop qua nua dem (vd 22h -> 5h sang)."""
    if not schedule or not schedule.get("is_active"):
        return False
    now = datetime.now()
    try:
        start = now.replace(hour=int(schedule["start_hour"]), minute=int(schedule["start_minute"]), second=0, microsecond=0)
        end = now.replace(hour=int(schedule["end_hour"]), minute=int(schedule["end_minute"]), second=0, microsecond=0)
    except (KeyError, TypeError, ValueError):
        return False
    if start <= end:
        return start <= now < end
    return now >= start or now < end


def apply_pump(desired_on: bool, source: str = "MANUAL (cong tac)") -> bool:
    """Bat bom (chay PUMP_RUN_SEC roi tu tat, co qua Safety Rules) hoac dung
    ngay. Tra ve True neu da thuc thi."""
    if desired_on:
        # [V3.1] Cong tac tren App: chay LIEN TUC den khi tat (toi da PUMP_MANUAL_MAX_SEC). Hen gio / lenh khac: 1 xung PUMP_RUN_SEC
        if source.startswith("MANUAL (cong tac)"):
            return pump_pulse(source, duration=PUMP_MANUAL_MAX_SEC)
        return pump_pulse(source)
    pump_stop_now()
    print(f"[BOM - {source}] Lenh TAT: dung bom.")
    return True


def apply_shade(desired_open: bool, source: str = "MANUAL (cong tac)") -> bool:
    """Mo/dong mai che bang M1 theo thoi gian co dinh. Tra ve True neu da bat
    dau chay."""
    rows = fetch_last_n_samples(1)
    if not rows:
        print("[MAI CHE] Chua co du lieu cam bien, bo qua lenh mai che ky nay.")
        return False
    safe, reason = check_safety_before_shade(rows[-1])
    if not safe:
        print(f"[MAI CHE - {source}] Tu choi: {reason}")
        return False
    return shade_move(desired_open, source)


def control_poll_once(ctx: dict) -> str:
    """Doc 1 lan lenh dieu khien tu Cloud va thuc thi. ctx giu trang thai giua cac lan doc. Tra ve nhan ngan (de test)."""
    ok, result = call_cloud(f"/control/{NODE_ID}", method="GET")
    if not ok or not isinstance(result, dict) or not result.get("ok"):
        print(f"[AUTO CONTROL] Khong lay duoc lenh dieu khien tu Cloud: {result}")
        return "no_cloud"

    data = result.get("data", {}) or {}
    pump_schedule = data.get("pump_schedule")
    shade_schedule = data.get("shade_schedule")

    pump_is_auto = bool(pump_schedule and pump_schedule.get("is_active"))
    desired_pump = is_time_in_window(pump_schedule) if pump_is_auto else bool(data.get("pump", 0))

    shade_is_auto = bool(shade_schedule and shade_schedule.get("is_active"))
    desired_shade = is_time_in_window(shade_schedule) if shade_is_auto else bool(data.get("shade", 0))

    if not ctx.get("baseline_done"):
        ctx["last_pump_state"], ctx["last_shade_state"] = desired_pump, desired_shade
        ctx["baseline_done"] = True
        print(f"[AUTO CONTROL] Lan doc dau sau khoi dong: ghi nhan App dang dat "
              f"bom={desired_pump}, mai che={'mo' if desired_shade else 'dong'} (khong thuc thi).")
        return "baseline"

    did = []
    if desired_pump != ctx["last_pump_state"]:
        src = "AUTO (hen gio)" if pump_is_auto else "MANUAL (cong tac)"
        print(f"[AUTO CONTROL] App doi: BOM -> {'BAT' if desired_pump else 'TAT'} ({src})")
        _x_event("APP_CMD", f"pump:{'on' if desired_pump else 'off'}", src)
        apply_pump(desired_pump, source=src)
        ctx["last_pump_state"] = desired_pump
        did.append("pump")

    if desired_shade != ctx["last_shade_state"]:
        src = "AUTO (hen gio)" if shade_is_auto else "MANUAL (cong tac)"
        print(f"[AUTO CONTROL] App doi: MAI CHE -> {'MO' if desired_shade else 'DONG'} ({src}); Edge dang nho mai che = '{get_shade_state()}'")
        _x_event("APP_CMD", f"shade:{'open' if desired_shade else 'close'}", f"{src}; edge_shade_state={get_shade_state()}")
        started = apply_shade(desired_shade, source=src)
        with _state_lock:
            busy = runtime_state["shade_busy"]
        if (not started) and busy and ctx.get("shade_retries", 0) < 6:
            # [V3.1] Mai che dang chay lenh truoc: KHONG ghi nhan la da xu ly, thu lai o lan doc sau (V3 bo mat lenh nay)
            ctx["shade_retries"] = ctx.get("shade_retries", 0) + 1
            print(f"[AUTO CONTROL] Mai che dang chay, se thu lai lenh o lan doc sau ({ctx['shade_retries']}/6).")
        else:
            ctx["last_shade_state"] = desired_shade
            ctx["shade_retries"] = 0
        did.append("shade")
    return "+".join(did) or "no_change"


def control_polling_loop():
    """Chay nen, dinh ky goi GET /control/{NODE_ID} tren Cloud lay trang thai mong muon tu App roi thuc thi.
    Lich hen gio (is_active) quyet dinh hoan toan neu dang bat; neu khong dung cong tac thu cong.

    Cong tac BOM tren App: bat -> bom chay lien tuc cho den khi tat (toi da PUMP_MANUAL_MAX_SEC); hen gio -> 1 xung.
    Cong tac MAI CHE: chay SHADE_TRAVEL_SEC theo chieu mo/dong. Chi hanh dong khi trang thai mong muon THAY DOI.
    Lan doc dau tien sau khoi dong chi ghi nhan trang thai, KHONG thuc thi, de bom/mai che khong tu chay luc vua khoi dong."""
    ctx = {"baseline_done": False, "last_pump_state": None, "last_shade_state": None, "shade_retries": 0}
    while True:
        time.sleep(CONTROL_POLL_INTERVAL_SEC)
        try:
            control_poll_once(ctx)
        except Exception as e:   # [V3.1] mot loi khong duoc lam chet luong doc lenh App
            print(f"[AUTO CONTROL] LOI: {e}")


@app.route("/valve/manual", methods=["POST"])
def manual_valve_control():
    body = request.get_json(force=True, silent=True) or {}
    command = body.get("command", "open")

    samples = fetch_last_n_samples(1)
    if not samples:
        return jsonify({"ok": False, "error": "Chua co du lieu cam bien"}), 400

    if command == "open":
        safe, reason = check_safety_before_irrigation(samples[-1])
        if not safe:
            print(f"[SAFETY RULES] Tu choi lenh bat bom: {reason}")
            return jsonify({"ok": False, "error": reason}), 403
        started = apply_pump(True, source="MANUAL (API)")
        return jsonify({"ok": True, "command": command, "started": started}), 200

    apply_pump(False, source="MANUAL (API)")
    return jsonify({"ok": True, "command": command}), 200


def fetch_total_sample_count() -> int:
    conn = sqlite3.connect(DB_PATH)
    count = conn.execute("SELECT COUNT(*) FROM sensor_data").fetchone()[0]
    conn.close()
    return count


@app.route("/debug/force_action", methods=["POST"])
def debug_force_action():
    """CHI DUNG DE TEST/DEMO - KHONG PHAI HANH VI DQN THAT. Ep chay 1 action
    bang du lieu GRU that tinh tu 15 mau gan nhat, bo qua buoc DQN."""
    body = request.get_json(force=True, silent=True) or {}
    forced_action = body.get("action", "P2_DECISION")

    if forced_action not in ACTION_LABELS:
        return jsonify({"ok": False, "error": f"action phai la 1 trong: {ACTION_LABELS}"}), 400

    samples = fetch_last_n_samples(GRU_WINDOW)
    if len(samples) < GRU_WINDOW:
        return jsonify({"ok": False, "error": f"Chua du {GRU_WINDOW} mau trong DB de chay GRU"}), 400

    gru_result = run_gru_classifier(samples)
    print(f"\n===== [DEBUG/TEST] EP CHAY ACTION: {forced_action} (khong qua DQN) =====")
    update_status_led(gru_result["class"])
    set_lcd_status(gru_result["class"], forced_action)
    handle_action(forced_action, gru_result, samples[-1])

    return jsonify({"ok": True, "forced_action": forced_action, "gru_result": gru_result})


@app.route("/debug/actuator", methods=["POST"])
def debug_actuator():
    """CHI DUNG DE TEST: dieu khien truc tiep thiet bi khong can Cloud/App.
    Body: {"device": "shade", "command": "open"|"close"} hoac
          {"device": "pump",  "command": "run"|"stop"}"""
    body = request.get_json(force=True, silent=True) or {}
    device, command = body.get("device"), body.get("command")

    if device == "shade" and command in ("open", "close"):
        ok = apply_shade(command == "open", source="DEBUG")
    elif device == "pump" and command in ("run", "stop"):
        ok = apply_pump(command == "run", source="DEBUG")
    else:
        return jsonify({"ok": False, "error": "device=shade|pump, command=open|close (shade) hoac run|stop (pump)"}), 400
    return jsonify({"ok": True, "executed": ok, "shade_state": get_shade_state()})


@app.route("/debug/buzzer", methods=["POST"])
def debug_buzzer():
    """CHI DUNG DE TEST: keu buzzer theo dung kieu canh bao P3 (bip-tat ~5 giay)."""
    buzz_danger_alert()
    return jsonify({"ok": True, "gpio": GPIO_AVAILABLE})


@app.route("/debug/run_cycle", methods=["POST"])
def debug_run_cycle():
    """CHI DUNG DE TEST: chay NGAY 1 chu ky giam sat THAT (GRU -> DQN tu chon action -> thuc thi),
    KHONG ep action. Body tuy chon: {"advance_minutes": 10} de tua nhanh dong ho cooldown."""
    body = request.get_json(force=True, silent=True) or {}
    return jsonify(run_monitoring_cycle(advance_minutes=float(body.get("advance_minutes", 0) or 0), source="debug"))


@app.route("/debug/reset_state", methods=["POST"])
def debug_reset_state():
    """CHI DUNG DE TEST: dua trang thai DQN ve nhu luc vua khoi dong (consec=0, cooldown=60 phut).
    Khong dong vao mai che, DB, hay Cloud."""
    with _state_lock:
        runtime_state["consecutive_warning"] = 0
        runtime_state["last_cloud_call_time"] = time.time() - 60 * 60
        runtime_state["last_gru_result"] = None
        runtime_state["last_action"] = None
    return jsonify({"ok": True})


@app.route("/experiment/segment", methods=["POST"])
def experiment_segment():
    """Danh dau doan thuc nghiem. Vd: curl -X POST localhost:5000/experiment/segment -H 'Content-Type: application/json'
    -d '{"segment":"B_heat","source":"real","note":"dat chau ngoai nang"}'  (source: real | injected)"""
    if _xlog is None:
        return jsonify({"ok": False, "error": "log thuc nghiem chua bat (thieu experiment_logger.py)"}), 503
    body = request.get_json(force=True, silent=True) or {}
    seg = str(body.get("segment", "")).strip()
    src = str(body.get("source", "real")).strip()
    if not seg or src not in ("real", "injected"):
        return jsonify({"ok": False, "error": "can 'segment' va source = real|injected"}), 400
    _xlog.set_segment(seg, src, str(body.get("note", "")))
    return jsonify({"ok": True, **_xlog.status()})


@app.route("/experiment/note", methods=["POST"])
def experiment_note():
    """Ghi 1 ghi chu cua nguoi van hanh vao <exp_id>_events.csv. Body: {"note": "..."}"""
    if _xlog is None:
        return jsonify({"ok": False, "error": "log thuc nghiem chua bat"}), 503
    body = request.get_json(force=True, silent=True) or {}
    note = str(body.get("note", "")).strip()
    if not note:
        return jsonify({"ok": False, "error": "thieu 'note'"}), 400
    _xlog.log_event("NOTE", note, "")
    return jsonify({"ok": True})


@app.route("/experiment/status", methods=["GET"])
def experiment_status():
    if _xlog is None:
        return jsonify({"ok": False, "error": "log thuc nghiem chua bat"}), 503
    return jsonify({"ok": True, **_xlog.status(), "actuators_enabled": ACTUATORS_ENABLED,
                    "pump_run_sec": PUMP_RUN_SEC, "pump_max_per_hour": PUMP_MAX_PER_HOUR})


@app.route("/status", methods=["GET"])
def status():
    with _state_lock:
        return jsonify({
            "last_gru_result": runtime_state["last_gru_result"],
            "last_action": runtime_state["last_action"],
            "consecutive_warning": runtime_state["consecutive_warning"],
            "cooldown_minutes_since_last_call": round((time.time() - runtime_state["last_cloud_call_time"]) / 60.0, 2),
            "cycle_id": runtime_state["cycle_id"],
            "last_cycle": runtime_state["last_cycle"],
            "shade_state": runtime_state["shade_state"],
            "shade_busy": runtime_state["shade_busy"],
            "pump_busy": runtime_state["pump_busy"],
            "buffer_count (gioi han hien thi)": len(fetch_last_n_samples(BUFFER_SIZE)),
            "total_samples_in_db": fetch_total_sample_count(),
            "experiment": _xlog.status() if _xlog is not None else None,
            "actuators_enabled": ACTUATORS_ENABLED,
        })


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    init_db()
    print(f"[INIT] SQLite san sang tai {DB_PATH}")
    print(f"[INIT] GRU model: {GRU_MODEL_PATH} | ton tai: {os.path.exists(GRU_MODEL_PATH)}")
    print(f"[INIT] DQN model: {DQN_MODEL_PATH} | ton tai: {os.path.exists(DQN_MODEL_PATH)}")
    print(f"[INIT] gru_config.json ton tai: {os.path.exists(GRU_CONFIG_PATH)} | labeling_config.json ton tai: {os.path.exists(LABELING_CONFIG_PATH)}")
    try:
        get_gru_feature_names()
        if any(n.endswith("_Score") or n == "HealthScore" for n in get_gru_feature_names()) and load_labeling_config() is None:
            print("[LOI NGHIEM TRONG] Model can labeling_config.json nhung khong tim thay -> GRU se bao loi moi chu ky!")
    except Exception as e:
        print(f"[LOI] Khong doc duoc cau hinh GRU: {e}")
    print(f"[INIT] Phan cung: GPIO={'OK' if GPIO_AVAILABLE else 'MO PHONG'} | "
          f"LCD={'OK' if LCD_AVAILABLE else 'MO PHONG'} | LoRa={'SAN SANG' if LORA_AVAILABLE else 'THIEU THU VIEN'}")

    if xlog is not None:
        _xlog = xlog.ExperimentLogger(EXPERIMENT_DIR, EXPERIMENT_ID or None)
        _snapshot = {
            "edge_version": "v3-experiment", "gru_interval_sec": GRU_INTERVAL_SEC, "pump_run_sec": PUMP_RUN_SEC,
            "pump_duty": PUMP_DUTY, "shade_travel_sec": SHADE_TRAVEL_SEC, "actuators_enabled": ACTUATORS_ENABLED,
            "pump_max_per_hour": PUMP_MAX_PER_HOUR, "pump_min_interval_sec": PUMP_MIN_INTERVAL_SEC,
            "pump_manual_max_sec": PUMP_MANUAL_MAX_SEC, "control_poll_sec": CONTROL_POLL_INTERVAL_SEC,
            "cooldown_semantics": COOLDOWN_SEMANTICS, "auto_irrigation": AUTO_IRRIGATION, "irrigate_below": IRRIGATE_BELOW, "irrigation_block_above": SAFETY_MAX_SOIL_HUMIDITY_FOR_IRRIGATION, "heat_escalation_pump": HEAT_ESCALATION_PUMP, "debug_endpoints": DEBUG_ENDPOINTS,
            "cloud_hosts": [CLOUD_LAN_HOST, CLOUD_WIFI_HOST],
            "sha12": {os.path.basename(f): xlog.file_sha12(f) for f in
                      (GRU_MODEL_PATH, GRU_CONFIG_PATH, LABELING_CONFIG_PATH, DQN_MODEL_PATH, os.path.abspath(__file__))},
        }
        _xlog.log_event("BOOT", json.dumps(_snapshot, ensure_ascii=False), "")
        print(f"[EXPERIMENT] Ghi log vao {EXPERIMENT_DIR} (exp_id={_xlog.experiment_id}, doan='{_xlog.segment}'), "
              f"che do thiet bi: {'BINH THUONG' if ACTUATORS_ENABLED else 'CHI GIAM SAT'}, xung bom {PUMP_RUN_SEC}s, toi da {PUMP_MAX_PER_HOUR}/gio")
    hardware_selftest()
    shade_startup_check()   # hoi nguoi van hanh kiem tra mai che (co timeout, khong treo neu chay nen)
    _lcd_write([_pad20("EDGE KHOI DONG"), _pad20("Cho du lieu Node..."), _pad20(""), _pad20("")])

    threading.Thread(target=monitoring_loop, daemon=True).start()
    threading.Thread(target=cloud_retry_loop, daemon=True).start()
    threading.Thread(target=control_polling_loop, daemon=True).start()
    threading.Thread(target=lora_receiver_loop, daemon=True).start()
    print(f"[INIT] Da khoi dong: GRU+DQN (moi {GRU_INTERVAL_SEC // 60} phut), gui bu Cloud (30s), doc lenh App ({CONTROL_POLL_INTERVAL_SEC:g}s), nhan LoRa")

    app.run(host="0.0.0.0", port=5000, debug=False)