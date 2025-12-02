from pathlib import Path


DATA_PATH = Path.cwd() / "traces/pai"
TRAIN_VAL_PATH = DATA_PATH / "train_val.csv"
TEST_PATH = DATA_PATH / "test.csv"
MODEL_PATH = Path.cwd() / "models"
MODEL_NO_TRANS_PATH = Path.cwd() / "models_no_trans"

feature_cols = [
    "num_gpu",
    "num_cpu",
    "num_pod",
    "wait_time",
    "user_dur",
    "group_dur",
    "group_gpu_dur",
]

target_col = "duration"