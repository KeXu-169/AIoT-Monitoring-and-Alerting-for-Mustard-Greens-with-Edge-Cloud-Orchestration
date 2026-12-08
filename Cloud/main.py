"""Chay thu Agent voi 1 input mau (Buoc A-D da co san)."""
import json
from agent.orchestrator import run_agent

sample_input = {
    "sensor_data": {"ph": 6.05, "ec": 2.3, "soil_humidity": 22, "air_temp": 27.5, "air_humidity": 78},
    "gru_result": {"class": 1, "probabilities": [0.05, 0.83, 0.12], "severity": "Warning"},
    "lstm_forecast": {"soil_humidity": 16.5, "air_temp": 29.0, "air_humidity": 88, "soil_temp": 28.0},
    "threshold_result": {
        "forecast_risk": True,
        "reason": "EC du bao vuot tran toi uu trong 48h toi",
        "trigger_feature": "ec",
    },
    "dqn_action": "SEND_BATCH",
}

if __name__ == "__main__":
    result = run_agent(sample_input)
    print(json.dumps(result, ensure_ascii=False, indent=2))
