import torch
from pathlib import Path
import xgboost as xgb
from torch import nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import Any
import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
from typing import List, Dict, Optional
import numpy as np


from ml.data_utils import (
    data_preprocessing,
    make_dataloaders,
    data_transformation,
    data_inverse_transformation,
)
from ml.config import MODEL_PATH, feature_cols, target_col


input_dim = len(feature_cols)


def _safe_float(v, default=0.0):
    try:
        if v is None or v == "" or str(v).lower() == "none":
            return default
        return float(v)
    except Exception:
        return default


class ModelWrapper:
    model: Any
    model_name: str
    
    @property
    def model_path(self) -> Path:
        return MODEL_PATH / self.model_name

    @classmethod
    def get_model_path(cls) -> Path:
        # same path, but available at class level (for load)
        return MODEL_PATH / cls.model_name

    @abstractmethod
    def fit(self, plot=False, **kwargs):
        ...

    @abstractmethod
    def predict(self, X):
        ...

    @abstractmethod
    def save(self) -> None:
        ...

    @classmethod
    @abstractmethod
    def load(cls, **kwargs) -> "ModelWrapper":
        ...
        
    def batch_predict(self, job_list: List[Dict]):
        preds = {}
        if not job_list:
            return preds
        X = []
        ids = []
        for job in job_list:
            feats = []
            for f in feature_cols:
                if f == "num_inst":
                    feats.append(_safe_float(job.get("num_inst", job.get("num_pod", 1)), 1.0))
                else:
                    feats.append(_safe_float(job.get(f), 0.0))
            X.append(feats)
            ids.append(job.get("job_id"))
        X = np.array(X, dtype=float)
        X = data_transformation(X)
        y_pred = self.predict(X)
        for jid, pred in zip(ids, y_pred):
            preds[jid] = float(pred)
        return preds


class LinearRegressorWrapper(ModelWrapper):
    model_name = "lin_reg.pt"

    class LinearRegressor(nn.Module):
        def __init__(self, in_dim: int):
            super().__init__()
            self.input_dim = in_dim
            self.linear1 = nn.Linear(in_dim, 128)
            self.linear2 = nn.Linear(128, 1)

        def forward(self, x):
            z = self.linear1(x)
            z = F.relu(z)
            return self.linear2(z)

    def __str__(self):
        return "lin_reg"

    def __init__(self, input_dim: int = input_dim, device: str = "cpu") -> None:
        self.device = device
        self.input_dim = input_dim
        self.model = self.LinearRegressor(input_dim).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def fit(self, num_epochs: int = 100, plot=False, plot_every=5):
        train_loader, val_loader = make_dataloaders()
        len_train = len(train_loader.dataset)
        len_val = len(val_loader.dataset)
        
        epochs = []
        train_losses = []
        val_losses = []

        for epoch in range(num_epochs):
            self.model.train()
            train_loss = 0.0
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                preds = self.model(batch_X)
                loss = self.criterion(preds, batch_y)
                loss.backward()
                self.optimizer.step()

                train_loss += loss.item() * batch_X.size(0)

            train_loss /= len_train

            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    preds = self.model(batch_X)
                    loss = self.criterion(preds, batch_y)
                    val_loss += loss.item() * batch_X.size(0)

            val_loss /= len_val
            
            if plot and (epoch + 1) % plot_every == 0:
                epochs.append(epoch)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                
            print(
                f"Epoch {epoch+1:03d} | train MSE: {train_loss:.4f} | val MSE: {val_loss:.4f}"
            )
        
        if plot:
            plt.figure()
            plt.plot(epochs, train_losses, label="Train MSE")
            plt.plot(epochs, val_losses, label="Val MSE")
            plt.xlabel("Epoch")
            plt.ylabel("MSE")
            plt.title("Training / Validation MSE")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            # plt.show()
            plt.savefig(MODEL_PATH / (str(self) + "_loss.png"))
            plt.close()

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(X).float().to(self.device)
            preds = self.model(X_t).cpu().numpy().reshape(-1)
            preds = data_inverse_transformation(preds)
        return preds

    def save(self) -> None:
        """
        Save model weights + optimizer state + hyperparams.
        """
        path = self.model_path
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_type": str(self),
            "input_dim": self.input_dim,
            "state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, device: str = "cpu") -> Optional["LinearRegressorWrapper"]:
        """
        Load a saved LinearRegressorWrapper from disk.
        """
        path = cls.get_model_path()
        if not path.exists():
            return None
        
        checkpoint = torch.load(path, map_location=device)

        input_dim = checkpoint["input_dim"]
        obj = cls(input_dim=input_dim, device=device)
        obj.model.load_state_dict(checkpoint["state_dict"])
        obj.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        obj.model.to(device)
        obj.device = device
        return obj


class XGBoostWrapper(ModelWrapper):
    model_name = "xgb.json"
    
    def __init__(self, device: str = "cpu", **kwargs) -> None:
        self.device = device
        extra = {}

        if self.device:
            extra.update({
                "tree_method": "hist",
                "device": "cuda",
                "predictor": "gpu_predictor",
            })
        else:
            extra.update({
                "tree_method": "hist",
                # "device": "cpu"  # implicit
            })
        
        self.model = xgb.XGBRegressor(
            n_estimators=3000,
            learning_rate=0.01,      # keep small
            max_depth=8,             # deeper trees
            min_child_weight=1,      # allow small leaves
            subsample=0.9,
            colsample_bytree=0.9,
            gamma=0.0,
            reg_lambda=0.8,          # slightly weaker L2
            reg_alpha=0.0,
            early_stopping_rounds=100,
            tree_method="hist",
            objective="reg:squarederror",
            eval_metric="rmse",
        )

    def __str__(self):
        return "xgb"

    def fit(self, plot=False):
        X_train, y_train, X_val, y_val = data_preprocessing()
    
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=True,
        )
        evals_result = self.model.evals_result()
        best_iter = self.model.best_iteration
        best_val_rmse = evals_result["validation_1"]["rmse"][best_iter]
        print(f"Best iteration: {best_iter}, best val RMSE: {best_val_rmse:.4f}")
        
        if plot:
            train_rmse = evals_result["validation_0"]["rmse"]
            val_rmse = evals_result["validation_1"]["rmse"]

            rounds = range(1, len(train_rmse) + 1)
            plt.figure()
            plt.plot(rounds, train_rmse, label="Train RMSE")
            plt.plot(rounds, val_rmse, label="Val RMSE")
            plt.xlabel("Boosting Round")
            plt.ylabel("RMSE")
            plt.title("XGBoost Training / Validation RMSE")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            # plt.show()
            plt.savefig(MODEL_PATH / (str(self) + "_loss.png"))
            plt.close()

    def predict(self, X):
        preds = self.model.predict(X)
        preds = data_inverse_transformation(preds)
        return preds

    def save(self) -> None:
        """
        Save the XGBoost model using its native format.
        """
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(self.model_path.as_posix())

    @classmethod
    def load(cls, **kwargs) -> Optional["XGBoostWrapper"]:
        """
        Load a saved XGBoostWrapper from disk.
        """
        path = cls.get_model_path()
        if not path.exists():
            return None
        obj = cls(**kwargs)
        obj.model.load_model(path.as_posix())
        return obj


model_registry = {
    "linreg": LinearRegressorWrapper,
    "xgb": XGBoostWrapper,
}
