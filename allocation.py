#!/usr/bin/env python3
import numpy as np
import pandas as pd

def allocate_proportional(pred, capacity):
    """
    Proportional allocation across the forecast horizon to respect total capacity.
    If total predicted > total capacity*horizon, scale all predictions down.
    Then cap per-step at capacity.
    """
    pred = np.asarray(pred, dtype=float)
    H = len(pred)
    total_cap = capacity * H
    s = 1.0
    total_pred = pred.sum()
    if total_pred > total_cap and total_pred > 0:
        s = total_cap / total_pred
    alloc = np.minimum(pred * s, capacity)
    drop = np.maximum(pred - alloc, 0.0)
    util = np.clip(alloc / capacity, 0, 1) if capacity > 0 else np.zeros_like(alloc)
    return alloc, drop, util

def allocate_priority(pred, capacity, buffer_units=0):
    """
    Priority to near-term steps: per-step cap at capacity, but we also allow a limited 
    horizon-wide 'burst buffer' that can temporarily boost effective capacity.
    We greedily spend buffer from earliest step to reduce drops.
    """
    pred = np.asarray(pred, dtype=float)
    H = len(pred)
    alloc = np.minimum(pred, capacity)
    drop = pred - alloc
    buf = float(buffer_units)
    if buf > 0:
        for t in range(H):
            need = drop[t]
            if need <= 0: 
                continue
            take = min(need, buf)
            alloc[t] += take
            drop[t] -= take
            buf -= take
            if buf <= 0:
                break
    util = np.clip(alloc / capacity, 0, 1) if capacity > 0 else np.zeros_like(alloc)
    return alloc, drop, util

def allocate_min_drop(pred, capacity, buffer_units=0):
    """
    Min-drop: like priority, but we distribute the limited buffer to the largest shortfalls first
    (irrespective of time), minimizing total dropped units over the horizon.
    """
    pred = np.asarray(pred, dtype=float)
    H = len(pred)
    alloc = np.minimum(pred, capacity)
    drop = pred - alloc
    buf = float(buffer_units)
    if buf > 0:
        order = np.argsort(-drop)  # descending by drop
        for t in order:
            if buf <= 0: break
            need = drop[t]
            if need <= 0: continue
            take = min(need, buf)
            alloc[t] += take
            drop[t] -= take
            buf -= take
    util = np.clip(alloc / capacity, 0, 1) if capacity > 0 else np.zeros_like(alloc)
    return alloc, drop, util
