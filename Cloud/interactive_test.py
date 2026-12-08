"""
Test rieng Agent+LLM, KHONG dinh lien quan gi den GRU/LSTM/DQN that.
Dung de xem model phan hoi ra sao voi nhieu tinh huong khac nhau, truoc khi
tich hop vao pipeline chinh.

Chay: python interactive_test.py
Chon preset co san hoac tu nhap JSON.
"""
import json
from agent.orchestrator import run_agent

PRESETS = {
    "1": {
        "name": "EC vuot nguong (Warning)",
        "input": {
            "sensor_data": {"ph": 6.05, "ec": 2.3, "soil_humidity": 22, "air_temp": 27.5, "air_humidity": 78},
            "gru_result": {"class": 1, "probabilities": [0.05, 0.83, 0.12], "severity": "Warning"},
            "lstm_forecast": {"soil_humidity": 16.5, "air_temp": 29.0, "air_humidity": 88, "soil_temp": 28.0},
            "threshold_result": {"forecast_risk": True, "reason": "EC du bao vuot tran trong 48h", "trigger_feature": "ec"},
            "dqn_action": "SEND_BATCH",
        },
    },
    "2": {
        "name": "Binh thuong (Healthy)",
        "input": {
            "sensor_data": {"ph": 6.1, "ec": 1.2, "soil_humidity": 35, "air_temp": 24, "air_humidity": 70},
            "gru_result": {"class": 2, "probabilities": [0.02, 0.05, 0.93], "severity": "Healthy"},
            "lstm_forecast": {"soil_humidity": 33, "air_temp": 25, "air_humidity": 72, "soil_temp": 24},
            "threshold_result": {"forecast_risk": False, "reason": "Khong co canh bao", "trigger_feature": None},
            "dqn_action": "EDGE_ONLY",
        },
    },
    "3": {
        "name": "Do am dat thap (Critical)",
        "input": {
            "sensor_data": {"ph": 5.9, "ec": 1.5, "soil_humidity": 14, "air_temp": 31, "air_humidity": 50},
            "gru_result": {"class": 0, "probabilities": [0.78, 0.15, 0.07], "severity": "Critical"},
            "lstm_forecast": {"soil_humidity": 11, "air_temp": 33, "air_humidity": 45, "soil_temp": 30},
            "threshold_result": {"forecast_risk": True, "reason": "Do am dat du bao xuong duoi nguong san", "trigger_feature": "soil_humidity"},
            "dqn_action": "OFFLOAD_NOW",
        },
    },
    "4": {
        "name": "pH sensor loi (cam bien hong, cam bien luon ~5.8)",
        "input": {
            "sensor_data": {"ph": 5.8, "ec": 1.6, "soil_humidity": 30, "air_temp": 26, "air_humidity": 65},
            "gru_result": {"class": 2, "probabilities": [0.10, 0.15, 0.75], "severity": "Healthy"},
            "lstm_forecast": {"soil_humidity": 29, "air_temp": 27, "air_humidity": 66, "soil_temp": 26},
            "threshold_result": {"forecast_risk": False, "reason": "pH trong nguong nhung sensor duoc biet la co the loi", "trigger_feature": None},
            "dqn_action": "EDGE_ONLY",
        },
    },
}


def print_result(result: dict):
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    print("=== Test Agent+RAG rieng (chua gan GRU/LSTM/DQN that) ===")
    while True:
        print("\nChon 1 trong cac lua chon:")
        for k, v in PRESETS.items():
            print(f"  {k}. {v['name']}")
        print("  j. Nhap JSON tuy y (dan input_data day du)")
        print("  q. Thoat")
        choice = input("> ").strip().lower()

        if choice == "q":
            break
        elif choice == "j":
            print("Dan JSON input_data (1 dong, Enter de chay):")
            raw = input("> ")
            try:
                input_data = json.loads(raw)
            except json.JSONDecodeError as e:
                print(f"JSON loi: {e}")
                continue
        elif choice in PRESETS:
            input_data = PRESETS[choice]["input"]
        else:
            print("Lua chon khong hop le.")
            continue

        print("\n--- Dang goi Agent ---")
        try:
            result = run_agent(input_data)
            print_result(result)
        except Exception as e:
            print(f"Loi khi chay agent: {e}")


if __name__ == "__main__":
    main()
