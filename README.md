# Edge Resource Predictor (Raspberry Pi)

Predict **edge compute resources** required at a location using live external signals (e.g., traffic), then **simulate allocation** under capacity & policy constraints. All computation happens **on the Raspberry Pi**. The PC only renders the Flask UI.

---

## Features
- Multi-location data collection (default TomTom provider).
- Demand mapping: `demand = α·(freeFlow − currentSpeed).clip(0) + β·(travelTime/freeFlowTravelTime)`, normalized.
- Models: EWMA, ARIMA, Random Forest, optional XGBoost, and an Ensemble.
- Allocation policies: **Priority**, **Proportional**, **Min-drop** with optional burst buffer.
- Tabs:
  - **Overview**: KPIs + stacked area (Required vs Allocated vs Dropped)
  - **Forecast & Allocation**: model & policy controls, band, stacked view
  - **Model Comparison**: 60-min forecasts + metrics table (last 24h)
  - **Uncertainty & Risk**: residuals histogram + capacity frontier
  - **Feature Effects**: importance for RF/XGB
  - **Settings**: add/remove locations; update α, β, EWMA span, ARIMA bounds, refresh, capacity, buffer

---

## Quick Start (on Raspberry Pi)

```bash
sudo apt update
sudo apt install -y python3-pip
python3 -m pip install --upgrade pip
pip3 install -r requirements.txt
```

1. **Edit `config.json`**  
   - Put your provider API key (`api_key`).  
   - Check `refresh_seconds`, `total_resources`, `alpha`, `beta`, `buffer_units` and `locations`.

2. **Start the fetcher** (Terminal A)  
   ```bash
   python3 fetcher.py
   ```

3. **Start the Flask server** (Terminal B)  
   ```bash
   python3 server.py
   ```

4. **Open UI from your PC** (same LAN/Wi‑Fi)  
   ```
   http://<PI_IP>:5000
   ```

---

## Notes
- All charts are rendered server-side (Matplotlib Agg).  
- If ARIMA or XGBoost are not installed, they’re hidden automatically.  
- If you add a location in Settings, the fetcher will include it on the **next cycle** and create a `traffic_<NAME>.csv`.  
- For demos without internet, run `scripts/seed_dummy_data.py` to generate synthetic CSVs.

---

## License
MIT



# Edge Resource Predictor (Raspberry Pi)

Predict **edge compute resources** required at a location using live external signals (e.g., traffic), then **simulate allocation** under capacity & policy constraints. All computation happens **on the Raspberry Pi**. The PC only renders the Flask UI.

---

## Features
- Multi-location data collection (default TomTom provider).
- Demand mapping: `demand = α·(freeFlow − currentSpeed).clip(0) + β·(travelTime/freeFlowTravelTime)`, normalized.
- Models: EWMA, ARIMA, Random Forest, optional XGBoost, and an Ensemble.
- Allocation policies: **Priority**, **Proportional**, **Min-drop** with optional burst buffer.
- Tabs:
  - **Overview**: KPIs + stacked area (Required vs Allocated vs Dropped)
  - **Forecast & Allocation**: model & policy controls, band, stacked view
  - **Model Comparison**: 60-min forecasts + metrics table (last 24h)
  - **Uncertainty & Risk**: residuals histogram + capacity frontier
  - **Feature Effects**: importance for RF/XGB
  - **Settings**: add/remove locations; update α, β, EWMA span, ARIMA bounds, refresh, capacity, buffer

---

## Quick Start (on Raspberry Pi)

```bash
sudo apt update
sudo apt install -y python3-pip
python3 -m pip install --upgrade pip
pip3 install -r requirements.txt
```

1. **Edit `config.json`**  
   - Put your provider API key (`api_key`).  
   - Check `refresh_seconds`, `total_resources`, `alpha`, `beta`, `buffer_units` and `locations`.

2. **Start the fetcher** (Terminal A)  
   ```bash
   python3 fetcher.py
   ```

3. **Start the Flask server** (Terminal B)  
   ```bash
   python3 server.py
   ```

4. **Open UI from your PC** (same LAN/Wi‑Fi)  
   ```
   http://<PI_IP>:5000
   ```

---

## Notes
- All charts are rendered server-side (Matplotlib Agg).  
- If ARIMA or XGBoost are not installed, they’re hidden automatically.  
- If you add a location in Settings, the fetcher will include it on the **next cycle** and create a `traffic_<NAME>.csv`.  
- For demos without internet, run `scripts/seed_dummy_data.py` to generate synthetic CSVs.

---

## License
MIT
