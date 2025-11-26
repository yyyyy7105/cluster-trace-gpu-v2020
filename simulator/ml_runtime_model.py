"""
Lightweight runtime predictor using numpy-based linear regression.

Goals:
- No external ML deps (only numpy).
- Train from the existing trace CSV and persist to .npz.
- Provide batch_predict(job_list) for the scheduler.
"""

import csv
import math
from pathlib import Path
from typing import Dict, List

import numpy as np


DEFAULT_FEATURES = [
    "num_gpu",
    "num_cpu",
    "num_inst",
    "user_dur",
    "group_dur",
    "group_gpu_dur",
]


def _safe_float(v, default=0.0):
    try:
        if v is None or v == "" or str(v).lower() == "none":
            return default
        return float(v)
    except Exception:
        return default


class RuntimeLinearModel:
    def __init__(self, feature_names: List[str], weights: np.ndarray, bias: float,
                 mean: np.ndarray, std: np.ndarray, log_min: float, log_max: float, fallback: float):
        self.feature_names = feature_names
        self.weights = weights  # shape [d]
        self.bias = bias
        self.mean = mean
        self.std = std
        self.log_min = log_min
        self.log_max = log_max
        self.fallback = fallback

    @staticmethod
    def _build_matrix(rows: List[Dict[str, str]], feature_names: List[str]):
        X = []
        y = []
        submit = []
        for r in rows:
            feats = []
            for f in feature_names:
                if f == "num_inst":
                    feats.append(_safe_float(r.get("num_inst", r.get("num_pod", 1)), 1.0))
                else:
                    feats.append(_safe_float(r.get(f), 0.0))
            X.append(feats)
            y.append(_safe_float(r.get("duration"), 0.0))
            submit.append(_safe_float(r.get("submit_time"), 0.0))
        return np.array(X, dtype=float), np.array(y, dtype=float), np.array(submit, dtype=float)

    @classmethod
    def train_from_csv(cls, csv_path: Path, feature_names: List[str] = None, l2: float = 1e-3, train_ratio: float = 0.8):
        feature_names = feature_names or DEFAULT_FEATURES
        with csv_path.open() as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        X, y, submit = cls._build_matrix(rows, feature_names)

        # sort by submit_time to avoid leak; then split
        order = np.argsort(submit)
        X, y = X[order], y[order]
        split = int(len(y) * train_ratio)
        X_train, y_train = X[:split], y[:split]
        X_test, y_test = X[split:], y[split:]

        # log1p target to reduce skew
        y_train_t = np.log1p(y_train)

        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0)
        std[std == 0] = 1.0
        Xn = (X_train - mean) / std
        # augment intercept
        Xn_aug = np.concatenate([Xn, np.ones((Xn.shape[0], 1))], axis=1)

        # Ridge closed form on augmented matrix
        xtx = Xn_aug.T @ Xn_aug
        xtx += l2 * np.eye(xtx.shape[0])
        w_aug = np.linalg.solve(xtx, Xn_aug.T @ y_train_t)
        w = w_aug[:-1]
        bias = float(w_aug[-1])

        log_min = float(np.percentile(y_train_t, 1))
        log_max = float(np.percentile(y_train_t, 99))
        fallback = float(np.expm1(np.median(y_train_t)))

        model = cls(feature_names, w, bias, mean, std, log_min, log_max, fallback)

        # simple eval
        if len(y_test) > 0:
            preds = model._predict_matrix((X_test - mean) / std)
            mae = np.mean(np.abs(preds - y_test))
            print(f"[RuntimeLinearModel] Held-out MAE (seconds): {mae:.2f} on {len(y_test)} samples")
        return model

    @classmethod
    def train_from_arrays(cls, X: np.ndarray, y: np.ndarray, feature_names: List[str], l2: float = 1e-3):
        assert X.shape[0] == y.shape[0]
        if X.shape[0] < len(feature_names):
            raise ValueError("Not enough samples to train runtime model")

        y = np.array(y, dtype=float)
        y = np.clip(y, 1.0, None)
        y_log = np.log1p(y)

        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
        Xn = (X - mean) / std
        Xn_aug = np.concatenate([Xn, np.ones((Xn.shape[0], 1))], axis=1)

        xtx = Xn_aug.T @ Xn_aug
        xtx += l2 * np.eye(xtx.shape[0])
        w_aug = np.linalg.solve(xtx, Xn_aug.T @ y_log)
        w = w_aug[:-1]
        bias = float(w_aug[-1])

        log_min = float(np.percentile(y_log, 1))
        log_max = float(np.percentile(y_log, 99))
        fallback = float(np.expm1(np.median(y_log)))

        return cls(feature_names, w, bias, mean, std, log_min, log_max, fallback)

    def _predict_matrix(self, Xn: np.ndarray):
        # Xn is already normalized
        y_log = Xn @ self.weights + self.bias
        y_log = np.clip(y_log, self.log_min, self.log_max)
        return np.expm1(y_log).clip(min=1.0)

    def predict(self, job: Dict):
        feats = []
        for f in self.feature_names:
            if f == "num_inst":
                feats.append(_safe_float(job.get("num_inst", job.get("num_pod", 1)), 1.0))
            else:
                feats.append(_safe_float(job.get(f), 0.0))
        X = np.array(feats, dtype=float)
        Xn = (X - self.mean) / self.std
        pred = float(self._predict_matrix(Xn))
        if math.isnan(pred) or pred <= 0:
            return self.fallback
        return pred

    def batch_predict(self, job_list: List[Dict]):
        preds = {}
        if not job_list:
            return preds
        X = []
        ids = []
        for job in job_list:
            feats = []
            for f in self.feature_names:
                if f == "num_inst":
                    feats.append(_safe_float(job.get("num_inst", job.get("num_pod", 1)), 1.0))
                else:
                    feats.append(_safe_float(job.get(f), 0.0))
            X.append(feats)
            ids.append(job.get("job_id"))
        X = np.array(X, dtype=float)
        Xn = (X - self.mean) / self.std
        y_pred = self._predict_matrix(Xn)
        for jid, pred in zip(ids, y_pred):
            preds[jid] = float(pred)
        return preds

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            feature_names=self.feature_names,
            weights=self.weights,
            bias=self.bias,
            mean=self.mean,
            std=self.std,
            log_min=self.log_min,
            log_max=self.log_max,
            fallback=self.fallback,
        )

    @classmethod
    def load(cls, path: Path):
        data = np.load(path, allow_pickle=True)
        feature_names = list(data["feature_names"])
        return cls(
            feature_names=feature_names,
            weights=data["weights"],
            bias=float(data["bias"]),
            mean=data["mean"],
            std=data["std"],
            log_min=float(data["log_min"]),
            log_max=float(data["log_max"]),
            fallback=float(data["fallback"]),
        )


class OnlineRuntimeTrainer:
    """
    Wraps a RuntimeLinearModel and updates it periodically with completed jobs.
    """

    def __init__(self, base_model: RuntimeLinearModel, feature_names: List[str] = None,
                 update_interval: int = 500, max_samples: int = 20000, l2: float = 1e-3):
        self.model = base_model
        self.feature_names = feature_names or base_model.feature_names
        self.update_interval = update_interval
        self.max_samples = max_samples
        self.l2 = l2
        self.samples_X = []
        self.samples_y = []
        self._since_update = 0

    def observe(self, job: Dict):
        """
        Add a completed job to the sample buffer.
        """
        try:
            feats = []
            for f in self.feature_names:
                if f == "num_inst":
                    feats.append(_safe_float(job.get("num_inst", job.get("num_pod", 1)), 1.0))
                else:
                    feats.append(_safe_float(job.get(f), 0.0))
            self.samples_X.append(feats)
            self.samples_y.append(_safe_float(job.get("duration"), 1.0))
            if len(self.samples_X) > self.max_samples:
                self.samples_X = self.samples_X[-self.max_samples:]
                self.samples_y = self.samples_y[-self.max_samples:]
            self._since_update += 1
            if self._since_update >= self.update_interval:
                self._retrain()
                self._since_update = 0
        except Exception:
            # Keep simulation robust; ignore bad samples
            pass

    def _retrain(self):
        X = np.array(self.samples_X, dtype=float)
        y = np.array(self.samples_y, dtype=float)
        if len(y) < len(self.feature_names):
            return
        self.model = RuntimeLinearModel.train_from_arrays(X, y, self.feature_names, l2=self.l2)

    # Expose prediction interface used by scheduler
    def batch_predict(self, job_list: List[Dict]):
        return self.model.batch_predict(job_list)

    def predict(self, job: Dict):
        return self.model.predict(job)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train a simple runtime predictor (linear, numpy-only).")
    parser.add_argument("--csv", type=Path, default=Path(__file__).parent / "traces/pai/pai_job_duration_estimate_100K.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "models/runtime_linear.npz")
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    args = parser.parse_args()

    model = RuntimeLinearModel.train_from_csv(args.csv, l2=args.l2, train_ratio=args.train_ratio)
    model.save(args.out)
    print(f"Saved model to {args.out}")
