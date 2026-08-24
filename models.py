#!/usr/bin/env python3
import os, math, warnings, pickle, time
import numpy as np
import pandas as pd
from joblib import dump, load

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

print('This is just for something')

# Optional models
try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# ARIMA
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        from statsmodels.tsa.arima.model import ARIMA
        HAS_ARIMA = True
    except Exception:
        HAS_ARIMA = False

# ---------------- Utility ----------------
def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = y_true[:len(y_pred)]
    y_pred = y_pred[:len(y_true)]
    if len(y_true) == 0:
        return np.nan
    return math.sqrt(mean_squared_error(y_true, y_pred))

def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = y_true[:len(y_pred)]
    y_pred = y_pred[:len(y_true)]
    if len(y_true) == 0:
        return np.nan
    return mean_absolute_error(y_true, y_pred)

def mape(y_true, y_pred, eps=1e-6):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = y_true[:len(y_pred)]
    y_pred = y_pred[:len(y_true)]
    if len(y_true) == 0:
        return np.nan
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom))) * 100.0

def bias(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = y_true[:len(y_pred)]
    y_pred = y_pred[:len(y_true)]
    if len(y_true) == 0:
        return np.nan
    return float(np.mean(y_pred - y_true))

# ---------------- Base Interface ----------------
class BaseModel:
    def __init__(self, name):
        self.name = name
        self.fitted_ = False
        self.state_ = {}

    def fit(self, series):
        raise NotImplementedError

    def predict(self, horizon):
        raise NotImplementedError

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            return pickle.load(f)

# ---------------- EWMA ----------------
class EWMAModel(BaseModel):
    def __init__(self, span=5):
        super().__init__("EWMA")
        self.span = span
        self.last_smoothed = None

    def fit(self, series):
        if len(series) == 0:
            self.last_smoothed = 0.0
        else:
            s = pd.Series(series).ewm(span=self.span).mean()
            self.last_smoothed = float(s.iloc[-1])
        self.fitted_ = True
        return self

    def predict(self, horizon):
        return np.full(horizon, float(self.last_smoothed or 0.0)), None

# ---------------- ARIMA ----------------
class ARIMAModel(BaseModel):
    def __init__(self, max_p=2, max_d=1, max_q=2):
        super().__init__("ARIMA")
        self.max_p = max_p
        self.max_d = max_d
        self.max_q = max_q
        self.model_ = None

    def fit(self, series):
        if not HAS_ARIMA:
            self.fitted_ = False
            return self
        y = pd.Series(series).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        # small grid search bounded for Pi
        best_aic, best_order, best_model = np.inf, None, None
        for p in range(self.max_p+1):
            for d in range(self.max_d+1):
                for q in range(self.max_q+1):
                    if p==d==q==0: 
                        continue
                    try:
                        m = ARIMA(y, order=(p,d,q)).fit(method_kwargs={"warn_convergence": False})
                        if m.aic < best_aic:
                            best_aic, best_order, best_model = m.aic, (p,d,q), m
                    except Exception:
                        continue
        self.model_ = best_model
        self.state_["order"] = best_order
        self.fitted_ = self.model_ is not None
        return self

    def predict(self, horizon):
        if not self.fitted_ or self.model_ is None:
            return np.zeros(horizon), None
        try:
            fc = self.model_.get_forecast(steps=horizon)
            mean = fc.predicted_mean.values
            try:
                conf = fc.conf_int(alpha=0.2).values.T  # 80% band
                lower, upper = conf[0], conf[1]
            except Exception:
                lower = None; upper = None
            return mean, (lower, upper)
        except Exception:
            return np.zeros(horizon), None

# ---------------- RandomForest ----------------
class RFModel(BaseModel):
    def __init__(self, lags=6, n_estimators=120, random_state=13):
        super().__init__("RF")
        self.lags = lags
        self.reg = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state)
        self.last_values = None
        self.features_ = None

    def _build_xy(self, series):
        y = pd.Series(series).astype(float).fillna(0.0)
        df = pd.DataFrame({"y": y})
        for L in range(1, self.lags+1):
            df[f"lag{L}"] = df["y"].shift(L)
        df = df.dropna()
        X = df[[f"lag{L}" for L in range(1, self.lags+1)]].values
        y = df["y"].values
        self.features_ = [f"lag{L}" for L in range(1, self.lags+1)]
        return X, y

    def fit(self, series):
        X, y = self._build_xy(series)
        if len(y) == 0:
            self.fitted_ = False
            return self
        self.reg.fit(X, y)
        self.last_values = list(pd.Series(series).astype(float).fillna(0.0).iloc[-self.lags:])
        self.fitted_ = True
        return self

    def predict(self, horizon):
        if not self.fitted_ or self.last_values is None or len(self.last_values) < self.lags:
            return np.zeros(horizon), None
        vals = list(self.last_values)
        preds = []
        for _ in range(horizon):
            x = np.array(vals[-self.lags:])[None, :]
            yhat = float(self.reg.predict(x)[0])
            preds.append(yhat)
            vals.append(yhat)
        return np.array(preds), None

# ---------------- XGBoost (optional) ----------------
class XGBModel(BaseModel):
    def __init__(self, lags=6, n_estimators=200, learning_rate=0.1, max_depth=4, random_state=13):
        super().__init__("XGB")
        self.lags = lags
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, random_state=random_state)
        self.model = None
        self.last_values = None
        self.features_ = None

    def _build_xy(self, series):
        y = pd.Series(series).astype(float).fillna(0.0)
        df = pd.DataFrame({"y": y})
        for L in range(1, self.lags+1):
            df[f"lag{L}"] = df["y"].shift(L)
        df = df.dropna()
        X = df[[f"lag{L}" for L in range(1, self.lags+1)]].values
        y = df["y"].values
        self.features_ = [f"lag{L}" for L in range(1, self.lags+1)]
        return X, y

    def fit(self, series):
        if not HAS_XGB:
            self.fitted_ = False
            return self
        X, y = self._build_xy(series)
        if len(y) == 0:
            self.fitted_ = False
            return self
        import xgboost as xgb
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(X, y)
        self.last_values = list(pd.Series(series).astype(float).fillna(0.0).iloc[-self.lags:])
        self.fitted_ = True
        return self

    def predict(self, horizon):
        if not self.fitted_ or self.last_values is None or len(self.last_values) < self.lags:
            return np.zeros(horizon), None
        vals = list(self.last_values)
        preds = []
        for _ in range(horizon):
            x = np.array(vals[-self.lags:])[None, :]
            yhat = float(self.model.predict(x)[0])
            preds.append(yhat)
            vals.append(yhat)
        return np.array(preds), None

# ---------------- Ensemble ----------------
class EnsembleModel(BaseModel):
    def __init__(self, models):
        super().__init__("Ensemble")
        self.models = models
        self.weights = None

    def fit(self, series):
        # Fit all models
        fitted = []
        for m in self.models:
            try:
                m.fit(series)
                if getattr(m, "fitted_", False):
                    fitted.append(m)
            except Exception:
                continue
        if not fitted:
            self.models = []
            self.fitted_ = False
            return self
        # Simple validation on last 60 samples: estimate 1-step errors
        tail = min(len(series), 90)
        hist = np.asarray(series[-tail:], dtype=float)
        if tail < 20:
            # fallback equal weights
            self.models = fitted
            self.weights = np.full(len(fitted), 1.0/len(fitted))
            self.fitted_ = True
            return self
        errors = []
        for m in fitted:
            # rolling one-step forecast
            preds = []
            for i in range(tail-1):
                s = hist[:i+1]
                try:
                    m.fit(s)
                    p, _ = m.predict(1)
                    preds.append(float(p[0]))
                except Exception:
                    preds.append(0.0)
            y_true = hist[1:tail]
            e = rmse(y_true, preds)
            errors.append(e if np.isfinite(e) else 1e6)
        errors = np.array(errors)
        inv = 1.0 / np.maximum(errors, 1e-6)
        w = inv / inv.sum()
        self.models = fitted
        self.weights = w
        self.fitted_ = True
        return self

    def predict(self, horizon):
        if not self.fitted_ or not self.models:
            return np.zeros(horizon), None
        preds = []
        for m in self.models:
            p, _ = m.predict(horizon)
            preds.append(np.asarray(p, dtype=float))
        P = np.vstack(preds)
        w = self.weights.reshape(-1,1)
        combo = (P * w).sum(axis=0)
        return combo, None

def available_models(arima_ok=True, xgb_ok=True):
    out = {
        "EWMA": lambda cfg: EWMAModel(span=int(cfg.get("ewma_span", 5))),
        "RF":   lambda cfg: RFModel(lags=6),
    }
    if arima_ok and HAS_ARIMA:
        out["ARIMA"] = lambda cfg: ARIMAModel(max_p=int(cfg.get("arima_max_p",2)),
                                              max_d=int(cfg.get("arima_max_d",1)),
                                              max_q=int(cfg.get("arima_max_q",2)))
    if xgb_ok and HAS_XGB:
        out["XGB"] = lambda cfg: XGBModel(lags=6)
    return out
