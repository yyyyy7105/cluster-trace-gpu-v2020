import pickle
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Any, List, Dict, Optional
import time
import pandas as pd

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import matplotlib
# matplotlib.use("Agg")
import matplotlib.pyplot as plt

import xgboost as xgb
import lightgbm as lgb

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier

from ml.data_utils import (
    data_preprocessing,
    make_dataloaders,
    data_transformation,
    data_inverse_transformation,
)
from ml.config import MODEL_NO_TRANS_PATH, feature_cols, target_col


input_dim = len(feature_cols)


def _safe_float(v, default: float = 0.0) -> float:
    try:
        if v is None or v == "" or str(v).lower() == "none":
            return default
        return float(v)
    except Exception:
        return default
    
    
def _predict_lgbm_batch(model, X_batch: np.ndarray) -> np.ndarray:
    """
    Helper to call LightGBM's predict robustly:
    - ensures 2D float np.ndarray
    - if model has feature_names_in_, wraps X as a DataFrame with those columns
      to avoid sklearn's 'X does not have valid feature names' warning.
    """
    X_arr = np.asarray(X_batch, dtype=float)

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None and X_arr.ndim == 2 and X_arr.shape[1] == len(feature_names):
        X_in = pd.DataFrame(X_arr, columns=list(feature_names))
    else:
        X_in = X_arr

    return model.predict(X_in)


class ModelWrapper(ABC):
    model: Any
    model_name: str

    @property
    def model_path(self) -> Path:
        return MODEL_NO_TRANS_PATH / self.model_name

    @classmethod
    def get_model_path(cls) -> Path:
        # same path, but available at class level (for load)
        return MODEL_NO_TRANS_PATH / cls.model_name

    @abstractmethod
    def fit(self, plot: bool = False, **kwargs):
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

    def batch_predict(self, job_list: List[Dict], timing: bool = False):
        """
        job_list: list of dicts with at least feature_cols + 'job_id' (and maybe num_pod).
        If `timing=True`, print a breakdown of where time is spent.
        """
        start_total = time.perf_counter()

        preds: Dict[Any, float] = {}
        if not job_list:
            return preds

        # 1) Feature extraction + transform
        t0 = time.perf_counter()

        X = []
        ids = []
        for job in job_list:
            feats = []
            for f in feature_cols:
                if f == "num_inst":
                    feats.append(
                        _safe_float(job.get("num_inst", job.get("num_pod", 1)), 1.0)
                    )
                else:
                    feats.append(_safe_float(job.get(f), 0.0))
            X.append(feats)
            ids.append(job.get("job_id"))

        X = np.array(X, dtype=float)
        # global feature transform (e.g., log, scaling), defined by you
        X = data_transformation(X)

        t_feat = time.perf_counter() - t0

        # 2) Model prediction
        t1 = time.perf_counter()
        y_pred = self.predict(X)
        t_pred = time.perf_counter() - t1

        # 3) Collect results
        for jid, pred in zip(ids, y_pred):
            preds[jid] = float(pred)

        if timing:
            total = time.perf_counter() - start_total
            n_jobs = len(job_list)
            model_name = getattr(self, "model_name", str(self.__class__.__name__))
            print(
                f"[batch_predict] model={model_name} | n_jobs={n_jobs} | "
                f"feat+transform={t_feat:.4f}s | predict={t_pred:.4f}s | total={total:.4f}s"
            )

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
        self.criterion = nn.L1Loss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def fit(self, num_epochs: int = 100, plot: bool = False, plot_every: int = 5):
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
                f"Epoch {epoch+1:03d} | train MAE: {train_loss:.4f} | val MAE: {val_loss:.4f}"
            )

        if plot:
            plt.figure()
            plt.plot(epochs, train_losses, label="Train MAE")
            plt.plot(epochs, val_losses, label="Val MAE")
            plt.xlabel("Epoch")
            plt.ylabel("MAE")
            plt.title("Training / Validation MAE")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(MODEL_NO_TRANS_PATH / (str(self) + "_loss.png"))
            plt.close()

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X_t = torch.from_numpy(X).float().to(self.device)
            preds = self.model(X_t).cpu().numpy().reshape(-1)
            preds = data_inverse_transformation(preds)
        return preds

    def save(self) -> None:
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

        if self.device and self.device != "cpu":
            extra.update(
                {
                    "tree_method": "hist",
                    "device": "cuda",
                    "predictor": "gpu_predictor",
                }
            )
        else:
            extra.update(
                {
                    "tree_method": "hist",
                    # "device": "cpu"  # implicit
                }
            )

        self.model = xgb.XGBRegressor(
            n_estimators=3000,
            learning_rate=0.01,  # keep small
            max_depth=8,  # deeper trees
            min_child_weight=1,  # allow small leaves
            subsample=0.9,
            colsample_bytree=0.9,
            gamma=0.0,
            reg_lambda=0.8,  # slightly weaker L2
            reg_alpha=0.0,
            early_stopping_rounds=100,
            tree_method=extra["tree_method"],
            objective="reg:squarederror",
            eval_metric="mae",
            **{k: v for k, v in extra.items() if k != "tree_method"},
            **kwargs,
        )

    def __str__(self):
        return "xgb"

    def fit(self, plot: bool = False):
        X_train, y_train, X_val, y_val = data_preprocessing()

        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            verbose=True,
        )
        evals_result = self.model.evals_result()
        best_iter = self.model.best_iteration
        best_val_mae = evals_result["validation_1"]["mae"][best_iter]
        print(f"Best iteration: {best_iter}, best val MAE: {best_val_mae:.4f}")

        if plot:
            train_mae = evals_result["validation_0"]["mae"]
            val_mae = evals_result["validation_1"]["mae"]

            rounds = range(1, len(train_mae) + 1)
            plt.figure()
            plt.plot(rounds, train_mae, label="Train MAE")
            plt.plot(rounds, val_mae, label="Val MAE")
            plt.xlabel("Boosting Round")
            plt.ylabel("MAE")
            plt.title("XGBoost Training / Validation MAE")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(MODEL_NO_TRANS_PATH / (str(self) + "_loss.png"))
            plt.close()

    def predict(self, X):
        preds = self.model.predict(X)
        preds = data_inverse_transformation(preds)
        return preds

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(self.model_path.as_posix())

    @classmethod
    def load(cls, **kwargs) -> Optional["XGBoostWrapper"]:
        path = cls.get_model_path()
        if not path.exists():
            return None
        obj = cls(**kwargs)
        obj.model.load_model(path.as_posix())
        return obj


class LGBMWrapper(ModelWrapper):
    """
    Plain LightGBM regressor wrapper using pickle for persistence.
    """

    model_name = "lgbm.pkl"

    def __init__(self, device: str = "cpu", **kwargs) -> None:
        # device kept for API symmetry; LightGBM here is CPU-based
        self.device = device
        self.model = lgb.LGBMRegressor(
            n_estimators=3000,
            learning_rate=0.01,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.0,
            reg_lambda=0.8,
            objective="regression",
            n_jobs=-1,
            **kwargs,
        )

    def __str__(self):
        return "lgbm"

    def fit(self, plot: bool = False):
        X_train, y_train, X_val, y_val = data_preprocessing()

        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            eval_names=["train", "valid"],
            eval_metric="mae",
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=True),
                lgb.log_evaluation(period=10),
            ],
        )

        best_iter = self.model.best_iteration_
        best_val_mae = self.model.best_score_["valid"]["l1"]
        print(f"[LGBM] Best iteration: {best_iter}, best val MAE: {best_val_mae:.4f}")

        if plot:
            evals_result = self.model.evals_result_
            train_mae = evals_result["train"]["l1"]
            val_mae = evals_result["valid"]["l1"]

            rounds = range(1, len(train_mae) + 1)
            plt.figure()
            plt.plot(rounds, train_mae, label="Train MAE")
            plt.plot(rounds, val_mae, label="Val MAE")
            plt.xlabel("Boosting Round")
            plt.ylabel("MAE")
            plt.title("LightGBM Training / Validation MAE")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(MODEL_NO_TRANS_PATH / (str(self) + "_loss.png"))
            plt.close()

    def predict(self, X):
        raw = _predict_lgbm_batch(self.model, X)
        preds = data_inverse_transformation(raw)
        return preds

    def save(self) -> None:
        """
        Save the LightGBM model via pickle.
        """
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(self.model, f)

    @classmethod
    def load(cls, **kwargs) -> Optional["LGBMWrapper"]:
        """
        Load a saved LGBMWrapper from disk.
        """
        path = cls.get_model_path()
        if not path.exists():
            return None

        obj = cls(**kwargs)
        with open(path, "rb") as f:
            obj.model = pickle.load(f)
        return obj


class CRRPlusLGBMWrapper(ModelWrapper):
    """
    M2 — CRR++ (KMeans on train + router + per-family LGBM experts).

    Assumptions:
      - data_preprocessing() returns (X_train, y_train, X_val, y_val),
        where X_* are already passed through your feature pipeline
        (e.g., log transform via data_transformation).
      - data_inverse_transformation(y_pred) maps predictions from
        the transformed target space back to original.
    """

    model_name = "crr_lgbm.pkl"

    def __init__(
        self,
        K: int = 5,
        min_family: int = 1500,
        rng: int = 2024,
        **kwargs,
    ) -> None:
        self.K = K
        self.min_family = min_family
        self.rng = rng

        self.scaler: Optional[StandardScaler] = None
        self.kmeans: Optional[KMeans] = None
        self.router: Optional[RandomForestClassifier] = None
        self.fallback: Optional[lgb.LGBMRegressor] = None
        self.experts: Dict[int, lgb.LGBMRegressor] = {}

        # to satisfy ModelWrapper; we treat "model" as fallback
        self.model = None

    def __str__(self):
        return "crr_lgbm"

    def fit(self, plot: bool = False):
        """
        Fit CRR++ pipeline:
          - StandardScaler on X_tr (already transformed features)
          - KMeans on scaled features
          - router RF on scaled features with k-means labels
          - fallback + per-family LGBM experts on unscaled (but transformed) X_*.

        If plot=True, also plot MAE curves (valid/train) for:
          - fallback,
          - each expert,
        on a single figure: 'crr_lgbm_experts_mae.png'.
        """
        X_tr, y_tr, X_va, y_va = data_preprocessing()

        # 1) Standardize transformed features for k-means + router
        scaler = StandardScaler().fit(X_tr)
        Z_tr = scaler.transform(X_tr)
        Z_va = scaler.transform(X_va)

        # 2) KMeans on TRAIN to define families
        kmeans = KMeans(
            n_clusters=self.K,
            n_init=10,
            random_state=self.rng,
        ).fit(Z_tr)
        fam_tr = kmeans.labels_
        fam_va = kmeans.predict(Z_va)

        # 3) Router: RF classifier mimicking k-means partition
        router = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight="balanced",
            n_jobs=-1,
            random_state=self.rng,
        )
        router.fit(Z_tr, fam_tr)

        # storage for curves if plotting
        curves: Dict[str, List[float]] = {}

        # 4) Global fallback regressor (LGBM) on unscaled X_tr
        fallback = lgb.LGBMRegressor(
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.rng,
            n_jobs=-1,
        )
        fallback.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_names=["valid"],
            eval_metric="l1",
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=True),
                lgb.log_evaluation(period=10),
            ],
        )

        if plot and hasattr(fallback, "evals_result_"):
            fb_res = fallback.evals_result_
            if "valid" in fb_res and "l1" in fb_res["valid"]:
                curves["fallback_valid"] = fb_res["valid"]["l1"]

        # 5) Per-family experts
        experts: Dict[int, lgb.LGBMRegressor] = {}
        for k in range(self.K):
            mask_tr = (fam_tr == k)
            if mask_tr.sum() < self.min_family:
                # too few samples → no expert; rely on fallback
                continue

            model = lgb.LGBMRegressor(
                n_estimators=600,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.rng + 100 + k,
                n_jobs=-1,
            )

            mask_va = (fam_va == k)
            if mask_va.sum() >= 200:
                # Use validation subset for this family
                model.fit(
                    X_tr[mask_tr],
                    y_tr[mask_tr],
                    eval_set=[(X_va[mask_va], y_va[mask_va])],
                    eval_names=["valid"],
                    eval_metric="l1",
                    callbacks=[
                        lgb.early_stopping(stopping_rounds=50, verbose=True),
                        lgb.log_evaluation(period=10),
                    ],
                )

                if plot and hasattr(model, "evals_result_"):
                    res = model.evals_result_
                    if "valid" in res and "l1" in res["valid"]:
                        curves[f"expert_{k}_valid"] = res["valid"]["l1"]
            else:
                # No proper validation subset; optionally log train curve if plot=True
                if plot:
                    model.fit(
                        X_tr[mask_tr],
                        y_tr[mask_tr],
                        eval_set=[(X_tr[mask_tr], y_tr[mask_tr])],
                        eval_names=["train"],
                        eval_metric="l1",
                    )
                    if hasattr(model, "evals_result_"):
                        res = model.evals_result_
                        if "train" in res and "l1" in res["train"]:
                            curves[f"expert_{k}_train"] = res["train"]["l1"]
                else:
                    model.fit(X_tr[mask_tr], y_tr[mask_tr])

            experts[k] = model

        # stash everything
        self.scaler = scaler
        self.kmeans = kmeans
        self.router = router
        self.fallback = fallback
        self.experts = experts
        self.model = fallback  # for interface symmetry

        # 6) Plot all LGBM curves on a single figure
        if plot and curves:
            plt.figure(figsize=(10, 6))
            for label, mae_seq in curves.items():
                rounds = range(1, len(mae_seq) + 1)
                plt.plot(rounds, mae_seq, label=label)

            plt.xlabel("Boosting Round")
            plt.ylabel("MAE")
            plt.title("CRR++ LGBM Fallback & Expert MAE Curves")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            out_path = MODEL_NO_TRANS_PATH / "crr_lgbm_experts_mae.png"
            plt.savefig(out_path)
            plt.close()
            print(f"[CRRPlusLGBMWrapper] Saved expert MAE plot to: {out_path}")

    def predict(self, X):
        """
        X should already be in the transformed feature space
        (same as X_tr from data_preprocessing()).
        """
        if self.scaler is None or self.router is None or self.fallback is None:
            raise RuntimeError("CRRPlusLGBMWrapper is not fitted yet.")

        # Ensure NumPy array (N, D)
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]

        # 1) Route: scale + router → family ids
        Z = self.scaler.transform(X)
        fam_hat = self.router.predict(Z)

        # 2) Prepare output and a mask tracking which rows still need fallback
        y_pred_transformed = np.zeros(n_samples, dtype=float)
        use_fallback = np.ones(n_samples, dtype=bool)

        # 3) Per-expert batch prediction
        for k, expert in self.experts.items():
            idx = np.where(fam_hat == k)[0]
            if idx.size == 0:
                continue

            X_k = X[idx]  # (n_k, D)
            y_k = _predict_lgbm_batch(expert, X_k)

            y_pred_transformed[idx] = y_k
            use_fallback[idx] = False

        # 4) Fallback for remaining samples (no expert for their family)
        if np.any(use_fallback):
            X_fb = X[use_fallback]
            y_fb = _predict_lgbm_batch(self.fallback, X_fb)
            y_pred_transformed[use_fallback] = y_fb

        # 5) Map back to original target scale
        yhat = data_inverse_transformation(y_pred_transformed)
        return yhat

    def save(self) -> None:
        """
        Save the entire CRR++ stack: scaler, kmeans, router, fallback, experts.
        """
        if self.scaler is None or self.router is None or self.fallback is None:
            raise RuntimeError("Cannot save before fitting CRRPlusLGBMWrapper.")

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "K": self.K,
            "min_family": self.min_family,
            "rng": self.rng,
            "scaler": self.scaler,
            "kmeans": self.kmeans,
            "router": self.router,
            "fallback": self.fallback,
            "experts": self.experts,
        }
        with open(self.model_path, "wb") as f:
            pickle.dump(state, f)

    @classmethod
    def load(cls, **kwargs) -> Optional["CRRPlusLGBMWrapper"]:
        path = cls.get_model_path()
        if not path.exists():
            return None

        with open(path, "rb") as f:
            state = pickle.load(f)

        obj = cls(
            K=state["K"],
            min_family=state["min_family"],
            rng=state["rng"],
            **kwargs,
        )
        obj.scaler = state["scaler"]
        obj.kmeans = state["kmeans"]
        obj.router = state["router"]
        obj.fallback = state["fallback"]
        obj.experts = state["experts"]
        obj.model = obj.fallback
        return obj


model_registry = {
    "linreg": LinearRegressorWrapper,
    "xgb": XGBoostWrapper,
    "lgbm": LGBMWrapper,
    "crr_lgbm": CRRPlusLGBMWrapper,
}
