# AIoT Smart Agriculture – Graduation Thesis

This repository contains the source code, machine learning models, training notebooks, datasets, and experimental results for a graduation thesis on an AIoT-based monitoring and early warning system for mustard greens (*Brassica juncea*).

The project integrates Edge–Cloud computing, deep learning, and reinforcement learning to monitor environmental conditions, predict agricultural risks, and optimize AI service orchestration.

## Repository Structure

```text
.
├── Cloud/
│   ├── cloud_server_run.py
│   ├── agent/
│   ├── chatbot/
│   ├── data/
│   ├── labeling_config.json
│   ├── lstm_forecaster.pth
│   ├── analysis_exp1/
│   └── experiment_logs/
│
├── DQN-CAECO_train/
│   ├── train.py
│   ├── env.py
│   ├── config.py
│   ├── baseline.py
│   ├── evaluate.py
│   ├── sanity_check.py
│   ├── demo.py
│   ├── export_onnx.py
│   ├── export_dqn_header.py
│   ├── esp32_eval.py
│   ├── pi_eval.py
│   └── models/
│
└── GRU_LSTM_train/
    ├── GRU_training.ipynb
    ├── LSTM_training.ipynb
    ├── common.py
    ├── labeling_config.json
    ├── dataset_labeled.csv
    ├── final_models/
    └── results_reference/
```

## Main Components

### 1. Cloud System

The Cloud component provides forecasting, chatbot, RAG, and AI Agent functionalities.

- `cloud_server_run.py`: Main server with `/forecast` and `/chat` endpoints.
- `agent/`: AI Agent orchestration, RAG integration, threshold lookup, and LLM client.
- `chatbot/`: RAG-based chatbot and RAGAS/category evaluation.
- `data/`: Knowledge base, FAISS index, and agricultural threshold configuration.
- `labeling_config.json`: Labeling configuration.
- `lstm_forecaster.pth`: LSTM forecasting model.
- `analysis_exp1/` and `experiment_logs/`: Experimental analysis and logs from the 20-hour evaluation.

### 2. DQN-CAECO Training

This component implements the Deep Q-Network-based CAECO orchestration algorithm.

Main files:

- `train.py`: Main DQN training script.
- `env.py`: Reinforcement learning environment.
- `config.py`: Training and environment configurations.
- `baseline.py`: Baseline evaluation.
- `evaluate.py`: Model evaluation.
- `sanity_check.py`: Environment and model validation.
- `demo.py`: Demonstration script.
- `export_onnx.py`: ONNX model export.
- `export_dqn_header.py`: Header generation for embedded deployment.
- `esp32_eval.py` and `pi_eval.py`: Model evaluation on ESP32-S3 and Raspberry Pi 5.

The training environment models five agricultural risk levels and three network conditions.

The `models/` directory contains previous experimental models (V1–V6) and the final model (V7).

### 3. GRU and LSTM Training

This component contains the training notebooks, dataset, configurations, and final models.

- `GRU_training.ipynb`: GRU model training for Edge-side risk classification.
- `LSTM_training.ipynb`: LSTM model training for Cloud-side forecasting.
- `common.py`: Shared functions for data loading, dataset splitting, and normalization.
- `labeling_config.json`: Shared labeling thresholds and weights.
- `dataset_labeled.csv`: Labeled dataset containing 52,958 records.
- `final_models/`: Final GRU and LSTM model artifacts and configurations.
- `results_reference/`: Training logs, test reports, and dataset statistics for reference.

## Models and Experimental Results

The repository includes:

- GRU classification models for Edge-side risk assessment.
- LSTM forecasting model for Cloud-side prediction.
- DQN-CAECO reinforcement learning models for adaptive Edge–Cloud orchestration.
- ONNX model artifacts for deployment and evaluation.
- Training logs, evaluation reports, and experimental analysis.

## Security and Data Management

For security reasons, sensitive credentials and runtime database files must not be committed to this public repository.

In particular, do not upload:

- Firebase service account keys or other private credentials.
- Runtime databases containing operational or personal data.
- Local configuration files containing API keys or access tokens.

Required credentials and runtime databases should be configured separately in the local deployment environment.

## Project Scope

This repository is part of an academic graduation thesis project focusing on AIoT-based smart agriculture, deep learning-based monitoring and forecasting, and reinforcement learning-based Edge–Cloud orchestration.