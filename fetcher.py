#!/usr/bin/env python3
import time, requests, json, os, sys
import pandas as pd
from datetime import datetime
from utils import load_config, csv_path_for_location

def fetch_tomtom(api_key, lat, lon):
    url = f"https://api.tomtom.com/traffic/services/4/flowSegmentData/relative0/10/json?point={lat},{lon}&key={api_key}"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    js = r.json().get("flowSegmentData", None)
    if not js:
        raise RuntimeError(f"Missing flowSegmentData in response: {r.text[:200]}")
    return {
        "currentSpeed": js.get("currentSpeed"),
        "freeFlowSpeed": js.get("freeFlowSpeed"),
        "currentTravelTime": js.get("currentTravelTime"),
        "freeFlowTravelTime": js.get("freeFlowTravelTime"),
        "confidence": js.get("confidence")
    }

def fetch_provider(provider, api_key, lat, lon):
    if provider == "tomtom":
        return fetch_tomtom(api_key, lat, lon)
    # Future: HERE/Mappls providers
    raise NotImplementedError(f"Provider not supported: {provider}")

def main():
    cfg = load_config()
    api_key = cfg.get("api_key","").strip()
    provider = cfg.get("provider","tomtom")
    if not api_key or api_key.startswith("REPLACE"):
        print("ERROR: Set a valid API key in config.json")
        sys.exit(1)

    refresh = int(cfg.get("refresh_seconds",60))
    locations = cfg.get("locations",[])
    if not locations:
        print("ERROR: No locations configured.")
        sys.exit(1)

    print(f"Starting fetcher (provider={provider}) refresh={refresh}s ... Ctrl+C to stop.")
    while True:
        cycle_start = time.time()
        for loc in locations:
            try:
                name = loc["name"]; lat = loc["lat"]; lon = loc["lon"]
                data = fetch_provider(provider, api_key, lat, lon)
                entry = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                entry.update(data)
                df = pd.DataFrame([entry])
                path = csv_path_for_location(name)
                df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
                print(f"[{entry['time']}] {name}: logged")
            except Exception as e:
                print(f"[WARN] {loc.get('name','?')}: {e}")
        elapsed = time.time() - cycle_start
        sleep_for = max(1, refresh - int(elapsed))
        time.sleep(sleep_for)

if __name__ == "__main__":
    main()
