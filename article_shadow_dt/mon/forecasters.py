"""Non-LLM forecasters for the monitor (plan, section 6.2: F0 and F1).

Every forecaster returns a prediction frame with columns stay_id, t and
"{var}__p{lead}" for each core variable and lead 1..H. LLM arms write the
same format, so the detector and evaluation treat all forecasters alike.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mon.origins import feature_columns

log = logging.getLogger("mon.forecasters")


def _frame(o: pd.DataFrame, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    out = o[["stay_id", "t"]].copy()
    for k, v in preds.items():
        out[k] = v
    return out


class LastValue:
    """F0a: last observed value, carried forward to every lead."""
    name = "last_value"

    def fit(self, o, cfg):
        return self

    def predict(self, o, cfg):
        return _frame(o, {f"{v}__p{l}": o[f"{v}__last"].to_numpy()
                          for v in cfg["core_vars"] for l in range(1, cfg["horizon_h"] + 1)})


class RecentMean:
    """F0b: mean of the observations in the last 6 h (last value if there are none)."""
    name = "recent_mean"

    def fit(self, o, cfg):
        return self

    def predict(self, o, cfg):
        p = {}
        for v in cfg["core_vars"]:
            m = o[f"{v}__mean6"].fillna(o[f"{v}__last"]).to_numpy()
            for l in range(1, cfg["horizon_h"] + 1):
                p[f"{v}__p{l}"] = m
        return _frame(o, p)


class GBM:
    """F1: gradient boosting, one model per (variable, lead), direct multi-horizon.

    It predicts the change from the last observed value; if a variable was
    never observed, from the training mean instead.
    """
    name = "gbm"

    def __init__(self, n_estimators=400, max_depth=6, learning_rate=0.05, max_train_rows=600_000,
                 threads=4, seed=42):
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                           subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=threads,
                           random_state=seed)
        self.max_train_rows = max_train_rows
        self.seed = seed
        self.models: dict[str, object] = {}
        self.means: dict[str, float] = {}
        self.features: list[str] = []

    def _base(self, o, v):
        return o[f"{v}__last"].fillna(self.means[v]).to_numpy()

    def fit(self, o, cfg, exclude: np.ndarray | None = None):
        """exclude: boolean mask of origin rows to leave out of training (the
        "stable-course" variant drops rows in the 12 h before an event and after it)."""
        import xgboost as xgb
        self.features = feature_columns(o)
        rng = np.random.default_rng(self.seed)
        X_all = o[self.features].to_numpy(dtype=np.float32)
        keep = np.ones(len(o), bool) if exclude is None else ~exclude
        for v in cfg["core_vars"]:
            self.means[v] = float(np.nanmean(o[f"{v}__last"]))
            base = self._base(o, v)
            for l in range(1, cfg["horizon_h"] + 1):
                y = o[f"{v}__y{l}"].to_numpy()
                idx = np.flatnonzero(~np.isnan(y) & keep)
                if len(idx) > self.max_train_rows:
                    idx = rng.choice(idx, self.max_train_rows, replace=False)
                t0 = time.time()
                m = xgb.XGBRegressor(**self.params)
                m.fit(X_all[idx], (y - base)[idx])
                self.models[f"{v}__p{l}"] = m
                log.info("gbm %s lead %d: %d rows, %.0f s", v, l, len(idx), time.time() - t0)
        return self

    def predict(self, o, cfg):
        X = o[self.features].to_numpy(dtype=np.float32)
        p = {}
        for v in cfg["core_vars"]:
            base = self._base(o, v)
            for l in range(1, cfg["horizon_h"] + 1):
                p[f"{v}__p{l}"] = base + self.models[f"{v}__p{l}"].predict(X)
        return _frame(o, p)

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        for k, m in self.models.items():
            m.save_model(d / f"{k}.json")
        (d / "meta.json").write_text(json.dumps({"features": self.features, "means": self.means}))

    def load(self, d: Path, cfg):
        import xgboost as xgb
        meta = json.loads((d / "meta.json").read_text())
        self.features, self.means = meta["features"], meta["means"]
        for v in cfg["core_vars"]:
            for l in range(1, cfg["horizon_h"] + 1):
                m = xgb.XGBRegressor()
                m.load_model(d / f"{v}__p{l}.json")
                self.models[f"{v}__p{l}"] = m
        return self


FORECASTERS = {"last_value": LastValue, "recent_mean": RecentMean, "gbm": GBM}


def forecast_accuracy(o: pd.DataFrame, pred: pd.DataFrame, cfg: dict) -> dict:
    """MAE per variable and lead, over cells where the target was observed (aggregate)."""
    out = {}
    for v in cfg["core_vars"]:
        out[v] = {}
        for l in range(1, cfg["horizon_h"] + 1):
            y, p = o[f"{v}__y{l}"].to_numpy(), pred[f"{v}__p{l}"].to_numpy()
            m = ~np.isnan(y) & ~np.isnan(p)
            out[v][str(l)] = {"mae": round(float(np.abs(y[m] - p[m]).mean()), 4) if m.any() else None,
                         "n": int(m.sum())}
    return out
