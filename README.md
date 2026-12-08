# AIoT Smart Agriculture Monitoring System

This repository contains the source code, datasets, trained models, and experimental results of an AIoT-based smart agriculture monitoring and early warning system for mustard greens (*Brassica juncea*).

The system integrates ESP32 sensor nodes, Raspberry Pi Edge computing, Cloud services, deep learning models, and Deep Q-Network-based Edge–Cloud orchestration.

## Repository Structure

```text
.
├── App/
│   └── aiot_V2_final/
│       ├── app/
│       │   └── src/
│       │       ├── main/
│       │       │   ├── java/com/example/aiot/
│       │       │   ├── res/
│       │       │   └── AndroidManifest.xml
│       │       └── test/
│       ├── gradle/
│       ├── build.gradle.kts
│       ├── settings.gradle.kts
│       └── gradle.properties
│
├── Cloud/
│   ├── agent/
│   ├── chatbot/
│   ├── data/
│   ├── analyze_experiment.py
│   ├── cloud_server_run.py
│   ├── eval.py
│   ├── interactive_test.py
│   ├── main.py
│   ├── labeling_config.json
│   ├── lstm_forecaster.pth
│   └── README.md
│
├── DATA for KLTN and Research/
│   ├── calibration_params.json
│   ├── data_thang_6_7_merged.csv
│   ├── data_thang_6_synthetic.csv
│   ├── ph_distribution.csv
│   ├── evaluate.py
│   ├── gen_june.py
│   ├── split_dataset.py
│   └── Experimental figures (.png, .svg)
│
├── Edge/
│   ├── Edge_system.py
│   ├── dqn_caeco.onnx
│   ├── gru_classifier.onnx
│   ├── gru_config.json
│   └── labeling_config.json
│
├── Node/
│   └── Raw_node_esp32.ino
│
└── Train_ model/
    ├── DQN-CAECO_train/
    │   ├── esp32_dqn/
    │   ├── logs/
    │   ├── models/
    │   ├── baseline.py
    │   ├── config.py
    │   ├── env.py
    │   ├── train.py
    │   ├── evaluate.py
    │   ├── export_onnx.py
    │   ├── esp32_eval.py
    │   └── pi_eval.py
    │
    └── GRU_LSTM_train/
        ├── final_models/
        ├── results_reference/
        ├── common.py
        ├── dataset_labeled.csv
        ├── GRU_training.ipynb
        ├── LSTM_training.ipynb
        └── labeling_config.json
```

## Main Components

### 1. Android Application

**Location:** `App/aiot_V2_final/`

Android application developed using Kotlin and Gradle.

The application provides the user interface for interacting with the agricultural monitoring system.

Main functionalities include:

- User authentication and profile management.
- Sensor node monitoring and environmental data visualization.
- Historical data monitoring.
- Notifications and warning management.
- Agricultural disease information management.
- AI chatbot interaction.
- Environmental threshold configuration.

### 2. Cloud System

**Location:** `Cloud/`

Cloud-side services provide AI forecasting, chatbot, RAG, and AI Agent functionalities.

- `cloud_server_run.py`: Main Cloud server.
- `agent/`: AI Agent orchestration, LLM client, RAG, and threshold lookup.
- `chatbot/`: RAG-based chatbot and evaluation scripts.
- `data/`: Knowledge base, FAISS index, and agricultural threshold data.
- `lstm_forecaster.pth`: LSTM forecasting model.
- Experiment analysis and evaluation scripts.

### 3. Dataset and Experimental Data

**Location:** `DATA for KLTN and Research/`

Contains datasets, calibration parameters, data processing scripts, and experimental visualization files used in the research.

Main files:

- `data_thang_6_7_merged.csv`
- `data_thang_6_synthetic.csv`
- `calibration_params.json`
- `ph_distribution.csv`
- `evaluate.py`
- `gen_june.py`
- `split_dataset.py`

### 4. Edge Computing

**Location:** `Edge/`

Contains the Raspberry Pi Edge-side implementation and deployed AI models.

- `Edge_system.py`: Main Edge system implementation.
- `gru_classifier.onnx`: GRU risk classification model.
- `dqn_caeco.onnx`: DQN-CAECO orchestration model.
- `gru_config.json`: GRU model configuration.
- `labeling_config.json`: Risk labeling configuration.

### 5. ESP32 Sensor Node

**Location:** `Node/`

Contains ESP32 firmware for sensor data acquisition and communication.

- `Raw_node_esp32.ino`: ESP32 sensor node firmware.

### 6. Model Training and Evaluation

**Location:** `Train_ model/`

Contains training, evaluation, model export, and experimental artifacts.

**DQN-CAECO**

`DQN-CAECO_train/` contains:

- DQN training environment and configuration.
- Training and evaluation scripts.
- Baseline comparison.
- ONNX export utilities.
- ESP32 and Raspberry Pi evaluation scripts.
- Model checkpoints and training logs.
- ESP32 DQN implementation.

**GRU and LSTM**

`GRU_LSTM_train/` contains:

- `GRU_training.ipynb`: GRU model training.
- `LSTM_training.ipynb`: LSTM model training.
- `common.py`: Shared data processing utilities.
- `dataset_labeled.csv`: Labeled training dataset.
- `final_models/`: Final trained model artifacts.
- `results_reference/`: Training logs and evaluation reports.

## Technologies

- **Embedded Systems:** ESP32
- **Edge Computing:** Raspberry Pi
- **Mobile Development:** Android, Kotlin, Gradle
- **Cloud Computing:** Python-based Cloud services
- **Deep Learning:** GRU, LSTM
- **Reinforcement Learning:** Deep Q-Network (DQN)
- **Model Deployment:** ONNX
- **AI Applications:** LLM, RAG, AI Agent
- **Vector Search:** FAISS

## Security Notice

Sensitive credentials and runtime data must not be committed to a public repository.

Before publishing, ensure that the following files are excluded:

- `google-services.json` if it contains project credentials or configuration that should remain private.
- `local.properties`
- `edge_data.db` and other runtime databases.
- Firebase service account keys.
- API keys, access tokens, and other private credentials.
- Local build artifacts, caches, and IDE-specific files.

Use environment variables or local configuration files for sensitive settings.

## Project Purpose

This repository serves as the implementation and experimental resource for an academic graduation thesis on AIoT-based smart agriculture, focusing on environmental monitoring, agricultural risk prediction, and adaptive Edge–Cloud AI orchestration.