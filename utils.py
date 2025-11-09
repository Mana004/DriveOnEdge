#!/usr/bin/env python3
import os, json, math
import numpy as np
import pandas as pd
from datetime import datetime

CONFIG_FILE = "config.json"

def load_config():
    with open(CONFIG_FILE, "r") as f:
        return json.load(f)

def save_config(cfg):
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)

def safe_read_csv(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path, parse_dates=["time"])
    except Exception:
        # attempt fallback without date parse
        try:
            df = pd.read_csv(path)
            if "time" in df.columns:
                df["time"] = pd.to_datetime(df["time"], errors="coerce")
            return df
        except Exception:
            return pd.DataFrame()

def sanitize_name(name):
    return "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in name).strip("_")

def csv_path_for_location(name):
    base = sanitize_name(name)
    return f"traffic_{base}.csv"

def map_to_resource_demand(df, alpha=1.0, beta=50.0, target_max=100.0):
    """
    Compute resource_demand from API signals.
    demand = alpha * max(freeFlowSpeed - currentSpeed, 0) + beta * (travelTime/freeFlowTravelTime)
    then min-max normalize to [0, target_max] using rolling window to keep stable scaling.
    """
    if df.empty:
        return df
    df = df.copy()
    for col in ["currentSpeed", "freeFlowSpeed", "currentTravelTime", "freeFlowTravelTime"]:
        if col not in df.columns:
            df[col] = np.nan
    speed_gap = (df["freeFlowSpeed"] - df["currentSpeed"]).clip(lower=0)
    ratio = (df["currentTravelTime"] / df["freeFlowTravelTime"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    demand = alpha * speed_gap + beta * ratio
    df["resource_demand_raw"] = demand

    # Rolling min-max normalization over last N (e.g., 24h ~ 1440 for 1-min polling)
    N = min(len(df), 300)  # small window for Pi
    if N > 10:
        window = df["resource_demand_raw"].tail(N)
        mn, mx = window.min(), window.max()
    else:
        mn, mx = df["resource_demand_raw"].min(), df["resource_demand_raw"].max()

    if not np.isfinite(mn): mn = 0.0
    if not np.isfinite(mx) or mx == mn: mx = mn + 1.0

    scaled = (df["resource_demand_raw"] - mn) / (mx - mn)
    df["resource_demand"] = (scaled * target_max).clip(lower=0)
    return df

def add_calendar_features(df):
    if df.empty or "time" not in df.columns:
        return df
    df = df.copy()
    t = pd.to_datetime(df["time"])
    df["minute"] = t.dt.minute
    df["hour"] = t.dt.hour
    df["dow"] = t.dt.dayofweek
    return df

def add_lag_features(df, col="resource_demand", lags=6, mas=(3,5)):
    if df.empty or col not in df.columns:
        return df
    df = df.copy()
    for L in range(1, lags+1):
        df[f"{col}_lag{L}"] = df[col].shift(L)
    for m in mas:
        df[f"{col}_ma{m}"] = df[col].rolling(m, min_periods=1).mean()
    return df

def resample_minutely(df):
    if df.empty or "time" not in df.columns:
        return df
    df = df.copy()
    df = df.set_index("time").sort_index()
    df = df.resample("1min").mean().interpolate(limit_direction="both")
    df = df.reset_index()
    return df

def aggregate_locations(dfs):
    """
    Sum the resource_demand across multiple locations at aligned timestamps (1-min).
    """
    if not dfs:
        return pd.DataFrame()
    resampled = []
    for df in dfs:
        if df.empty: 
            continue
        d = df[["time","resource_demand"]].copy()
        d = resample_minutely(d)
        d = d.rename(columns={"resource_demand": f"rd_{len(resampled)}"})
        resampled.append(d)
    if not resampled: 
        return pd.DataFrame()
    out = resampled[0]
    for i in range(1, len(resampled)):
        out = out.merge(resampled[i], on="time", how="outer")
    for c in out.columns:
        if c.startswith("rd_"):
            out[c] = out[c].interpolate(limit_direction="both")
    rd_cols = [c for c in out.columns if c.startswith("rd_")]
    out["resource_demand"] = out[rd_cols].sum(axis=1)
    return out[["time","resource_demand"]]
