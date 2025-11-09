#!/usr/bin/env python3
import os, io, base64, json, time, socket
from functools import wraps
from datetime import datetime, timedelta
from urllib.parse import urlencode

from flask import Flask, render_template, request, redirect, url_for, jsonify
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import (
    load_config, save_config, safe_read_csv, map_to_resource_demand,
    add_calendar_features, add_lag_features, resample_minutely, aggregate_locations,
    csv_path_for_location, sanitize_name
)
from models import (
    available_models, EWMAModel, ARIMAModel, RFModel, XGBModel, EnsembleModel,
    rmse, mae, mape, bias
)
from allocation import allocate_proportional, allocate_priority, allocate_min_drop

# --------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------
app = Flask(__name__, template_folder='templates', static_folder='static')

@app.get("/health")
def health():
    return "ok", 200

# --------------------------------------------------------------------------------------
# Small TTL cache helpers (keeps Pi snappy without persistent state)
# --------------------------------------------------------------------------------------
def ttl_cache(seconds=30, key_fn=None):
    store = {}
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            key = key_fn(*args, **kwargs) if key_fn else (args, tuple(sorted(kwargs.items())))
            now = time.time()
            hit = store.get(key)
            if hit and (now - hit[0] < seconds):
                return hit[1]
            val = fn(*args, **kwargs)
            store[key] = (now, val)
            return val
        return wrapper
    return deco

def _csv_mtime(name: str) -> float:
    p = csv_path_for_location(name)
    return os.path.getmtime(p) if os.path.exists(p) else 0.0

# --------------------------------------------------------------------------------------
# Launch links (clean & URL-encoded)
# --------------------------------------------------------------------------------------
def _lan_ip():
    """Robust LAN IP probe without external traffic."""
    ip = "127.0.0.1"
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packets actually sent
        ip = s.getsockname()[0]
    except Exception:
        pass
    finally:
        try:
            s.close()
        except Exception:
            pass
    return ip

def _link(base, **qs):
    return f"{base}/?{urlencode(qs, doseq=True)}"

def print_launch_links(port: int):
    cfg = load_config()
    base_local = f"http://127.0.0.1:{port}"
    base_lan   = f"http://{_lan_ip()}:{port}"

    model = "EWMA"
    horizon = 30
    capacity = cfg.get("total_resources", 100)
    policy = "Priority"

    urls = []
    urls.append(("Overview (All Locations)", _link(base_lan, location="__ALL__", tab="Overview", capacity=capacity)))
    urls.append(("Forecast & Allocation (All, EWMA/30m)", _link(base_lan, location="__ALL__", tab="Forecast & Allocation", model=model, horizon=horizon, policy=policy, capacity=capacity)))
    urls.append(("Model Comparison (All)", _link(base_lan, location="__ALL__", tab="Model Comparison")))
    urls.append(("Uncertainty & Risk (All)", _link(base_lan, location="__ALL__", tab="Uncertainty & Risk")))
    urls.append(("Settings", _link(base_lan, tab="Settings")))

    locs = cfg.get("locations", [])
    if locs:
        first = locs[0]["name"]
        urls.append((f"Overview ({first})", _link(base_lan, location=first, tab="Overview")))
        urls.append((f"Forecast & Allocation ({first}, RF/60m)", _link(base_lan, location=first, tab="Forecast & Allocation", model="RF", horizon=60, policy=policy, capacity=capacity)))

    print("\n=== Edge Resource Predictor — Server Links ===")
    print(f" Local: {base_local}")
    print(f"   LAN: {base_lan}")
    print(" Quick links:")
    for label, url in urls:
        print(f"  • {label}: {url}")
    print("=============================================\n")

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def fig_to_b64():
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

@ttl_cache(
    seconds=15,
    key_fn=lambda cfg, name: (
        json.dumps({"alpha":cfg.get("alpha",1.0),"beta":cfg.get("beta",50.0)}, sort_keys=True),
        name,
        _csv_mtime(name)
    )
)
def load_location_df(cfg, name):
    path = csv_path_for_location(name)
    raw = safe_read_csv(path)
    if raw.empty:
        return pd.DataFrame()
    df = map_to_resource_demand(raw, cfg.get("alpha",1.0), cfg.get("beta",50.0), target_max=100.0)
    df = df[["time","resource_demand"]].dropna()
    df = resample_minutely(df)
    return df

@ttl_cache(
    seconds=15,
    key_fn=lambda cfg, sel: (
        "ALL" if sel == "__ALL__" else sel,
        tuple((L["name"], _csv_mtime(L["name"])) for L in cfg.get("locations", [])),
        json.dumps({"alpha":cfg.get("alpha",1.0),"beta":cfg.get("beta",50.0)}, sort_keys=True),
    )
)
def load_series_for_selection(cfg, sel):
    if sel == "__ALL__":
        dfs = []
        for loc in cfg.get("locations", []):
            d = load_location_df(cfg, loc["name"])
            if not d.empty:
                dfs.append(d)
        return aggregate_locations(dfs)
    else:
        return load_location_df(cfg, sel)

def latest_kpis(series, capacity):
    if series.empty:
        return dict(current_required=0, capacity=capacity, utilization=0, dropped_now=0, last_update="N/A")
    current = float(series["resource_demand"].iloc[-1])
    allocated = min(current, capacity)
    dropped = max(current - capacity, 0.0)
    util = 100.0 * (allocated / capacity) if capacity > 0 else 0.0
    last_update = str(series["time"].iloc[-1])
    return dict(current_required=round(current,2), capacity=capacity, utilization=round(util,1), dropped_now=round(dropped,2), last_update=last_update)

def backtest_metrics(series, model_name_list):
    """
    Rolling 1-step forecast backtest on last 6h (kept short for responsiveness).
    """
    if series.empty or len(series) < 30:
        return None
    df = series.copy()
    horizon = min(len(df), 6*60)  # last 6 hours
    tail = df.tail(horizon)
    y = tail["resource_demand"].values
    results = []
    model_factories = available_models()
    for mn in model_name_list:
        if mn == "Ensemble":
            ms = []
            for key in ["EWMA","ARIMA","RF","XGB"]:
                if key in model_factories:
                    ms.append(model_factories[key]({}))
            model = EnsembleModel(ms)
        else:
            if mn not in model_factories:
                continue
            model = model_factories[mn]({})
        preds = []
        for i in range(len(y)-1):
            hist = y[:i+1]
            try:
                model.fit(hist)
                p, _ = model.predict(1)
                preds.append(float(p[0]))
            except Exception:
                preds.append(0.0)
        y_true = y[1:]
        R = rmse(y_true, preds)
        M = mae(y_true, preds)
        P = mape(y_true, preds)
        B = bias(y_true, preds)
        results.append(dict(model=mn, rmse=R, mae=M, mape=P, bias=B))
    return results

def forecast_series(cfg, series, model_name="EWMA", horizon=30):
    if series.empty:
        return np.zeros(horizon), None
    y = series["resource_demand"].values
    factories = available_models(arima_ok=True, xgb_ok=True)
    if model_name == "Ensemble":
        models = []
        for key in ["EWMA","ARIMA","RF","XGB"]:
            if key in factories:
                models.append(factories[key](cfg))
        model = EnsembleModel(models).fit(y)
        pred, band = model.predict(horizon)
    else:
        if model_name not in factories:
            model = factories["EWMA"](cfg).fit(y)
        else:
            model = factories[model_name](cfg).fit(y)
        pred, band = model.predict(horizon)
    lower, upper = (None, None)
    if band is not None and isinstance(band, tuple):
        lower, upper = band
    else:
        if len(y) > 30:
            resid = y[-60:] - pd.Series(y[-60:]).ewm(span=int(cfg.get("ewma_span",5))).mean().values
            s = np.nanstd(resid)
            lower = pred - 1.0*s
            upper = pred + 1.0*s
    return np.asarray(pred, dtype=float), (lower, upper)

def _series_sig(series: pd.DataFrame):
    if series.empty: return ("empty", 0, 0.0)
    return (str(series["time"].iloc[-1]), len(series), float(series["resource_demand"].iloc[-1]))

@ttl_cache(
    seconds=30,
    key_fn=lambda cfg, series, model_name, horizon: (
        _series_sig(series),
        model_name,
        int(horizon),
        cfg.get("ewma_span",5),
        cfg.get("arima_max_p",2), cfg.get("arima_max_q",2), cfg.get("arima_max_d",1)
    )
)
def forecast_series_cached(cfg, series, model_name="EWMA", horizon=30):
    return forecast_series(cfg, series, model_name, horizon)

def apply_policy(policy, pred, capacity, buffer_units):
    if policy == "Proportional":
        return allocate_proportional(pred, capacity)
    elif policy == "Priority":
        return allocate_priority(pred, capacity, buffer_units=buffer_units)
    else:
        return allocate_min_drop(pred, capacity, buffer_units=buffer_units)

# --------------------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------------------
@app.route("/", methods=["GET", "HEAD"])
def index():
    if request.method == "HEAD":
        return "", 200

    cfg = load_config()
    capacity_default = float(cfg.get("total_resources", 100))
    buffer_units = float(cfg.get("buffer_units", 50))
    refresh_seconds = int(cfg.get("refresh_seconds", 60))

    # UI selections with light defaults for first paint
    locs = ["__ALL__"] + [l["name"] for l in cfg.get("locations",[])]
    selected_loc = request.args.get("location", locs[1] if len(locs)>1 else "__ALL__")
    tab = request.args.get("tab", "Overview")
    model_choice = request.args.get("model", "EWMA")
    horizon = int(request.args.get("horizon", 15))  # shorter default
    capacity = float(request.args.get("capacity", capacity_default))
    policy = request.args.get("policy", "Priority")  # Priority, Proportional, Min-drop

    series = load_series_for_selection(cfg, selected_loc)
    kpis = latest_kpis(series, capacity)

    # Pre-init placeholders; compute only what's needed for the current tab
    overview_plot = forecast_plot = comparison_plot = residuals_plot = risk_plot = feat_plot = None
    metrics_table = None

    # Settings tab (lightweight)
    if tab == "Settings" or series.empty:
        return render_template("index.html",
            locations=["__ALL__"] + [l["name"] for l in cfg.get("locations",[])],
            selected_loc=selected_loc,
            model_choice=model_choice,
            horizon=horizon,
            capacity=capacity,
            policy=policy,
            refresh_seconds=refresh_seconds,
            kpis=kpis,
            overview_plot=None,
            forecast_plot=None,
            comparison_plot=None,
            metrics_table=None,
            residuals_plot=None,
            risk_plot=None,
            feat_plot=None
        )

    # Overview (last 3h, cheap)
    if tab == "Overview":
        last3 = series.tail(180)
        past_req = last3["resource_demand"].values
        alloc, drop, _ = apply_policy("Priority", past_req, capacity, buffer_units)
        t = last3["time"].values
        plt.figure(figsize=(10,3.4))
        plt.fill_between(t, np.zeros_like(past_req), past_req, alpha=0.3, label="Actual Required")
        plt.fill_between(t, np.zeros_like(alloc), alloc, alpha=0.6, label="Allocated")
        plt.plot(t, drop, label="Dropped")
        plt.title("Last 3 hours — Required vs Allocated vs Dropped")
        plt.xlabel("Time"); plt.ylabel("Edge Compute Units")
        plt.legend(); plt.tight_layout()
        overview_plot = fig_to_b64()

    # Forecast & Allocation (fast if EWMA + short horizon)
    elif tab == "Forecast & Allocation":
        pred, band = forecast_series_cached(cfg, series, model_choice, horizon)
        lower, upper = band if band is not None else (None, None)
        alloc, drop, _ = apply_policy(policy, pred, capacity, buffer_units)
        t = pd.date_range(series["time"].iloc[-1] + pd.Timedelta(minutes=1), periods=horizon, freq="1min")

        plt.figure(figsize=(10,3.4))
        if lower is not None and upper is not None:
            plt.fill_between(t, lower, upper, alpha=0.2, label="Uncertainty band")
        plt.plot(t, pred, label="Predicted Required")
        plt.plot(t, alloc, label="Allocated")
        plt.plot(t, drop, label="Dropped")
        plt.title(f"Forecast & Allocation — {model_choice}, {horizon} min, Policy={policy}")
        plt.xlabel("Time"); plt.ylabel("Edge Compute Units")
        plt.legend(); plt.tight_layout()
        forecast_plot = fig_to_b64()

        # Optional feature importances only when ML model is chosen
        if model_choice in ("RF","XGB"):
            tail = series.tail(200).copy()
            if len(tail) > 20:
                y = tail["resource_demand"].values
                if model_choice == "RF":
                    from models import RFModel
                    m = RFModel(lags=6).fit(y)
                    if getattr(m.reg, "feature_importances_", None) is not None:
                        fi = m.reg.feature_importances_
                        x = np.arange(len(m.features_))
                        plt.figure(figsize=(7,3))
                        plt.bar(x, fi)
                        plt.xticks(x, m.features_)
                        plt.title("Feature Importance (RF)")
                        plt.tight_layout()
                        feat_plot = fig_to_b64()
                elif model_choice == "XGB":
                    try:
                        from models import XGBModel, HAS_XGB
                        if HAS_XGB:
                            m = XGBModel(lags=6).fit(y)
                            fi_dict = m.model.get_booster().get_score(importance_type="weight")
                            labels = [f"lag{i}" for i in range(1,7)]
                            values = [fi_dict.get(f"f{i-1}", 0) for i in range(1,7)]
                            x = np.arange(len(labels))
                            plt.figure(figsize=(7,3))
                            plt.bar(x, values)
                            plt.xticks(x, labels)
                            plt.title("Feature Importance (XGB)")
                            plt.tight_layout()
                            feat_plot = fig_to_b64()
                    except Exception:
                        pass

    # Model Comparison (heaviest; only on demand)
    elif tab == "Model Comparison":
        models_list = [m for m in ["EWMA","ARIMA","RF","XGB","Ensemble"] if m in list(available_models().keys()) + ["Ensemble"]]
        horizon_mc = 60
        tmc = pd.date_range(series["time"].iloc[-1] + pd.Timedelta(minutes=1), periods=horizon_mc, freq="1min")
        plt.figure(figsize=(10,3.4))
        for m in models_list:
            p, _ = forecast_series_cached(cfg, series, m, horizon_mc)
            plt.plot(tmc, p, label=m)
        plt.title("Model Comparison — 60-min Forecasts")
        plt.xlabel("Time"); plt.ylabel("Edge Compute Units")
        plt.legend(); plt.tight_layout()
        comparison_plot = fig_to_b64()

        metrics_table = backtest_metrics(series, models_list)

    # Uncertainty & Risk (moderate)
    elif tab == "Uncertainty & Risk":
        y = series["resource_demand"].values
        if len(y) > 50:
            sm = pd.Series(y).ewm(span=int(cfg.get("ewma_span",5))).mean().values
            resid = y - sm
            plt.figure(figsize=(7,3))
            plt.hist(resid, bins=30)
            plt.title("Residuals Histogram (EWMA baseline)")
            plt.xlabel("Residual"); plt.ylabel("Frequency")
            plt.tight_layout()
            residuals_plot = fig_to_b64()

            pred, _ = forecast_series_cached(cfg, series, model_choice, horizon)
            caps = np.linspace(max(1.0, pred.min()), max(pred.max(), capacity), num=6)
            drops = []
            for c in caps:
                _, d, _ = apply_policy(policy, pred, c, buffer_units)
                drops.append(float(np.sum(d)))
            plt.figure(figsize=(7,3))
            plt.plot(caps, drops)
            plt.title("Capacity Frontier — Expected Drops vs Capacity")
            plt.xlabel("Capacity (Edge Compute Units)"); plt.ylabel("Total Drops over Horizon")
            plt.tight_layout()
            risk_plot = fig_to_b64()

    # Render
    return render_template("index.html",
        locations=["__ALL__"] + [l["name"] for l in cfg.get("locations",[])],
        selected_loc=selected_loc,
        model_choice=model_choice,
        horizon=horizon,
        capacity=capacity,
        policy=policy,
        refresh_seconds=refresh_seconds,
        kpis=kpis,
        overview_plot=overview_plot,
        forecast_plot=forecast_plot,
        comparison_plot=comparison_plot,
        metrics_table=metrics_table,
        residuals_plot=residuals_plot,
        risk_plot=risk_plot,
        feat_plot=feat_plot
    )

@app.route("/api/forecast")
def api_forecast():
    cfg = load_config()
    sel = request.args.get("location", "__ALL__")
    model_name = request.args.get("model","EWMA")
    horizon = int(request.args.get("horizon", 30))
    capacity = float(request.args.get("capacity", cfg.get("total_resources",100)))
    policy = request.args.get("policy", "Priority")

    series = load_series_for_selection(cfg, sel)
    pred, _ = forecast_series_cached(cfg, series, model_name, horizon)
    alloc, drop, util = apply_policy(policy, pred, capacity, cfg.get("buffer_units",50))
    t = pd.date_range(series["time"].iloc[-1] + pd.Timedelta(minutes=1), periods=horizon, freq="1min") if not series.empty else []
    return jsonify(dict(
        timestamps=[str(x) for x in t],
        predicted=[float(x) for x in pred],
        allocated=[float(x) for x in alloc],
        dropped=[float(x) for x in drop],
        model=model_name, horizon=horizon, capacity=capacity, policy=policy
    ))

@app.route("/add_location", methods=["POST"])
def add_location():
    cfg = load_config()
    name = request.form.get("name","").strip()
    lat = request.form.get("lat","").strip()
    lon = request.form.get("lon","").strip()
    if not name or not lat or not lon:
        return redirect(url_for("index", tab="Settings"))
    try:
        lat = float(lat); lon = float(lon)
    except Exception:
        return redirect(url_for("index", tab="Settings"))
    locs = cfg.get("locations",[])
    for L in locs:
        if L["name"] == name:
            L["lat"] = lat; L["lon"] = lon
            break
    else:
        locs.append({"name": name, "lat": lat, "lon": lon})
    cfg["locations"] = locs
    save_config(cfg)
    return redirect(url_for("index", tab="Settings"))

@app.route("/remove_location", methods=["POST"])
def remove_location():
    cfg = load_config()
    name = request.form.get("name","").strip()
    if name:
        cfg["locations"] = [L for L in cfg.get("locations",[]) if L["name"] != name]
        save_config(cfg)
    return redirect(url_for("index", tab="Settings"))

@app.route("/update_settings", methods=["POST"])
def update_settings():
    cfg = load_config()
    for key in ["alpha","beta","ewma_span","arima_max_p","arima_max_q","arima_max_d","refresh_seconds","total_resources","buffer_units"]:
        val = request.form.get(key, None)
        if val is None:
            continue
        try:
            if "." in val:
                cfg[key] = float(val)
            else:
                cfg[key] = int(val)
        except Exception:
            pass
    save_config(cfg)
    return redirect(url_for("index", tab="Settings"))

# --------------------------------------------------------------------------------------
# Entrypoint
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Edge Resource Predictor server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=4000, help="Port to bind (default: 4000)")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug")
    args = parser.parse_args()

    print_launch_links(args.port)
    app.run(host=args.host, port=args.port, debug=args.debug)
