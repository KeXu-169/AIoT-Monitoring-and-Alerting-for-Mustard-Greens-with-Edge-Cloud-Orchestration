# train.py
import os
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from env import CAECOEnv

TOTAL_TIMESTEPS = 300_000
EVAL_FREQ       = 10_000
EVAL_EPISODES   = 50
MODEL_DIR       = "models/"
LOG_DIR         = "logs/"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR,   exist_ok=True)

train_env = Monitor(CAECOEnv(), filename=os.path.join(LOG_DIR, "train"))
eval_env  = Monitor(CAECOEnv())

eval_cb = EvalCallback(
    eval_env,
    best_model_save_path = MODEL_DIR,
    log_path             = LOG_DIR,
    eval_freq            = EVAL_FREQ,
    n_eval_episodes      = EVAL_EPISODES,
    deterministic        = True,
    verbose              = 1,
)

model = DQN(
    policy                 = "MlpPolicy",
    env                    = train_env,
    learning_rate          = 5e-4,
    buffer_size            = 100_000,
    learning_starts        = 2_000,
    batch_size             = 128,
    gamma                  = 0.95,
    target_update_interval = 1_000,
    exploration_fraction   = 0.4,
    exploration_final_eps  = 0.05,
    policy_kwargs          = dict(net_arch=[128, 128]),
    verbose                = 1,
    tensorboard_log        = LOG_DIR,
    seed                   = 42,
)

print(f"DQN-CAECO | State: 7D | Action: 4 | Net: [128,128]")
print(f"Total timesteps: {TOTAL_TIMESTEPS:,}")
model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    callback=eval_cb,
    progress_bar=True,
)
model.save(os.path.join(MODEL_DIR, "dqn_caeco_final"))
print("Done.")