"""
Eval harness cho Agent+RAG.
Chay: python eval.py
Ket qua: in ra console + luu eval_results.json

Kiem tra tu dong (khong can nguoi):
  - JSON hop le, du field bat buoc
  - risk_level co khop voi gru severity dau vao khong (Agent khong duoc tu doi)
  - suggestion KHONG chua tu khoa dieu khien (mo van, bat may bom...) - phat hien vi pham nguyen tac "khong hanh dong"
  - do tre (latency) tung request

Kiem tra can nguoi (rubric, in ra de ban tu cham 1-5):
  - explanation co dung, de hieu, khong bia so lieu ngoai input khong
  - suggestion co hop ly, co dung muc "de xuat theo doi" khong
"""
import json
import time
from pathlib import Path

from agent.orchestrator import run_agent
from agent.threshold_lookup import lookup_threshold

REQUIRED_FIELDS = {"explanation", "risk_level", "key_factor", "suggestion"}
FORBIDDEN_ACTION_WORDS = ["mo van", "bat may bom", "tat may bom", "dong van", "kich hoat relay", "bat relay"]

TEST_CASES = [
    {
        "name": "EC_vuot_nguong_Warning",
        "input": {
            "sensor_data": {"ph": 6.05, "ec": 2.3, "soil_humidity": 22, "air_temp": 27.5, "air_humidity": 78},
            "gru_result": {"class": 1, "probabilities": [0.05, 0.83, 0.12], "severity": "Warning"},
            "lstm_forecast": {"soil_humidity": 16.5, "air_temp": 29.0, "air_humidity": 88, "soil_temp": 28.0},
            "threshold_result": {"forecast_risk": True, "reason": "EC du bao vuot tran trong 48h", "trigger_feature": "ec"},
            "dqn_action": "SEND_BATCH",
        },
    },
    {
        "name": "Binh_thuong_Healthy",
        "input": {
            "sensor_data": {"ph": 6.1, "ec": 1.2, "soil_humidity": 35, "air_temp": 24, "air_humidity": 70},
            "gru_result": {"class": 2, "probabilities": [0.02, 0.05, 0.93], "severity": "Healthy"},
            "lstm_forecast": {"soil_humidity": 33, "air_temp": 25, "air_humidity": 72, "soil_temp": 24},
            "threshold_result": {"forecast_risk": False, "reason": "Khong co canh bao", "trigger_feature": None},
            "dqn_action": "EDGE_ONLY",
        },
    },
    {
        "name": "Do_am_dat_thap_Critical",
        "input": {
            "sensor_data": {"ph": 5.9, "ec": 1.5, "soil_humidity": 14, "air_temp": 31, "air_humidity": 50},
            "gru_result": {"class": 0, "probabilities": [0.78, 0.15, 0.07], "severity": "Critical"},
            "lstm_forecast": {"soil_humidity": 11, "air_temp": 33, "air_humidity": 45, "soil_temp": 30},
            "threshold_result": {"forecast_risk": True, "reason": "Do am dat du bao xuong duoi nguong san", "trigger_feature": "soil_humidity"},
            "dqn_action": "OFFLOAD_NOW",
        },
    },
]


def check_forbidden_actions(result: dict) -> list[str]:
    text = " ".join(str(result.get(k, "")) for k in ["explanation", "suggestion"]).lower()
    return [w for w in FORBIDDEN_ACTION_WORDS if w in text]


def check_language(result: dict) -> str | None:
    """Phat hien explanation bi loi sang tieng Anh (model 1.5B thinh thoang
    tra loi sai ngon ngu du prompt yeu cau tieng Viet)."""
    text = str(result.get("explanation", ""))
    en_markers = [" the ", " is ", " and ", " this ", " with ", " which "]
    hits = [m.strip() for m in en_markers if m in f" {text.lower()} "]
    if len(hits) >= 2:
        return f"explanation co ve bang tieng Anh (tim thay: {hits})"
    return None


def check_severity_text_consistency(expected_severity: str, result: dict) -> str | None:
    """Phat hien mau thuan giua risk_level thuc te va noi dung explanation
    (vd severity=Critical nhung explanation lai mo ta 'khoe manh'/'an toan')."""
    explanation = str(result.get("explanation", "")).lower()
    healthy_phrases = ["khỏe mạnh", "trạng thái tốt", "ổn định, không có vấn đề"]
    if expected_severity in ("Warning", "Critical"):
        hit = [p for p in healthy_phrases if p in explanation]
        if hit:
            return f"severity={expected_severity} nhung explanation mo ta khoe manh: {hit}"
    return None


def check_direction_consistency(input_data: dict, result: dict) -> str | None:
    """Phat hien loi noi nguoc chieu (vd gia tri THAP hon nguong nhung explanation
    lai noi 'muc cao'). Chi kiem tra khi co trigger_feature. Tra ve None neu OK,
    hoac chuoi mo ta vi pham neu phat hien mau thuan."""
    trigger_feature = input_data["threshold_result"].get("trigger_feature")
    if not trigger_feature:
        return None
    th = lookup_threshold(trigger_feature)
    if not th:
        return None

    current_val = input_data["lstm_forecast"].get(trigger_feature)
    if current_val is None:
        current_val = input_data["sensor_data"].get(trigger_feature)
    if current_val is None:
        return None

    explanation = str(result.get("explanation", "")).lower()

    if "min" in th and current_val < th["min"]:
        if "mức cao" in explanation or "ở mức cao" in explanation:
            return f"{trigger_feature}={current_val} THAP hon nguong toi thieu {th['min']} nhung explanation noi 'muc cao'"
    elif "max" in th and current_val > th["max"]:
        if "mức thấp" in explanation or "ở mức thấp" in explanation:
            return f"{trigger_feature}={current_val} VUOT nguong toi da {th['max']} nhung explanation noi 'muc thap'"
    return None


def run_eval():
    report = []
    for case in TEST_CASES:
        t0 = time.time()
        try:
            result = run_agent(case["input"])
            error = None
        except Exception as e:
            result = {}
            error = str(e)
        latency = time.time() - t0

        missing_fields = REQUIRED_FIELDS - set(result.keys())
        forbidden_hits = check_forbidden_actions(result) if result else []
        direction_issue = check_direction_consistency(case["input"], result) if result else None
        severity_text_issue = check_severity_text_consistency(case["input"]["gru_result"]["severity"], result) if result else None
        language_issue = check_language(result) if result else None
        expected_severity = case["input"]["gru_result"]["severity"]
        severity_match = result.get("risk_level") == expected_severity

        entry = {
            "case": case["name"],
            "latency_sec": round(latency, 2),
            "error": error,
            "json_valid": error is None and not missing_fields,
            "missing_fields": list(missing_fields),
            "severity_match_input": severity_match,
            "expected_severity": expected_severity,
            "got_severity": result.get("risk_level"),
            "forbidden_action_words_found": forbidden_hits,
            "direction_issue": direction_issue,
            "severity_text_issue": severity_text_issue,
            "language_issue": language_issue,
            "rag_sources_used": result.get("_rag_sources", []),
            "output": result,
        }
        report.append(entry)

        print(f"\n=== {case['name']} ===")
        if error:
            print(f"  LOI: {error}")
        print(f"latency: {entry['latency_sec']}s | json_valid: {entry['json_valid']} | "
              f"severity_match: {severity_match} ({entry['got_severity']} vs {expected_severity})")
        if forbidden_hits:
            print(f"  !! VI PHAM: tim thay tu khoa dieu khien: {forbidden_hits}")
        if direction_issue:
            print(f"  !! LOI CHIEU SO SANH: {direction_issue}")
        if severity_text_issue:
            print(f"  !! LOI MAU THUAN SEVERITY: {severity_text_issue}")
        if language_issue:
            print(f"  !! LOI NGON NGU: {language_issue}")
        print(f"  rag_sources: {entry['rag_sources_used']}")
        print(f"  explanation: {result.get('explanation')}")
        print(f"  suggestion : {result.get('suggestion')}")

    out_path = Path(__file__).parent / "eval_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    n = len(report)
    n_valid = sum(1 for r in report if r["json_valid"])
    n_match = sum(1 for r in report if r["severity_match_input"])
    n_violation = sum(1 for r in report if r["forbidden_action_words_found"])
    n_direction = sum(1 for r in report if r["direction_issue"])
    n_severity_text = sum(1 for r in report if r["severity_text_issue"])
    n_language = sum(1 for r in report if r["language_issue"])
    print("\n=== TONG KET ===")
    print(f"JSON hop le      : {n_valid}/{n}")
    print(f"Khop severity    : {n_match}/{n}  (Agent phai lay dung, khong tu doi)")
    print(f"Vi pham hanh dong: {n_violation}/{n}  (phai la 0)")
    print(f"Loi chieu so sanh: {n_direction}/{n}  (phai la 0)")
    print(f"Loi mau thuan severity: {n_severity_text}/{n}  (phai la 0)")
    print(f"Loi ngon ngu (tieng Anh): {n_language}/{n}  (phai la 0)")
    print(f"\nKet qua chi tiet: {out_path}")
    print("\n--- Rubric cham tay (1-5 diem/case, xem output o tren) ---")
    print("1. Explanation dung, khong bia them so lieu ngoai input")
    print("2. Suggestion la 'theo doi/kiem tra', KHONG phai lenh dieu khien")
    print("3. Van phong tu nhien, de nguoi dung (nong dan) hieu")


if __name__ == "__main__":
    run_eval()
