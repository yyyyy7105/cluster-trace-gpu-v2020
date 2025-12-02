import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from ml.config import *


def naive_data_split(csv_path = DATA_PATH / "pai_job_duration_estimate_100K.csv"):
    if TRAIN_VAL_PATH.exists() and TEST_PATH.exists():
        print(f"train_val and test csv are already generated under {DATA_PATH}")
        return 
    
    df = pd.read_csv(csv_path)

    N = len(df)
    test_size = int(0.2 * N)

    # make a random permutation of row indices
    rng = np.random.default_rng(42)
    perm = rng.permutation(N)

    test_idx = perm[:test_size]
    train_val_idx = perm[test_size:]

    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    train_val_df.to_csv(TRAIN_VAL_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)
    
    
def filter_df(df):
    df.dropna()
    df = df[df["wait_time"] > -1]
    return df


def data_transformation(arr):
    # return np.log1p(arr)
    return arr


def data_inverse_transformation(arr):
    # return np.expm1(arr)
    return arr
    
    
def data_preprocessing(
    train_val_path: Path = TRAIN_VAL_PATH,
    # df: pd.DataFrame,
    val_frac: float = 0.2
):
    df = pd.read_csv(train_val_path).dropna()
    df = df[feature_cols + [target_col]]
    df = filter_df(df)

    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy(dtype=float)

    X = data_transformation(X)
    y = data_transformation(y)
    # # normalize features
    # X_mean = X.mean(axis=0, keepdims=True)
    # X_std = X.std(axis=0, keepdims=True) + 1e-8
    # X_norm = (X - X_mean) / X_std

    # split into train/val
    N = X.shape[0]
    rng = np.random.default_rng(123)
    indices = rng.permutation(N)

    val_size = int(val_frac * N)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    # norm_stats = {
    #     "X_mean": X_mean,
    #     "X_std": X_std
    # }
    
    return X_train, y_train, X_val, y_val


class CustomDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        X: numpy array of shape (N, d)
        y: numpy array of shape (N,)
        """
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float().view(-1, 1)  # (N, 1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
    
    
def make_dataloaders(batch_size: int = 256):
    X_train, y_train, X_val, y_val = data_preprocessing()
    
    train_ds = CustomDataset(X_train, y_train)
    val_ds = CustomDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


if __name__ == "__main__":
    naive_data_split()

    df = pd.read_csv(TRAIN_VAL_PATH)
    df = df[feature_cols + [target_col]]
    print(df.isna().sum())
    df = data_transformation(df)
    print(df.isna().sum())
    # df.hist(bins=30, figsize=(12, 8))