"""Derived features describe observed events, never advance risk."""
import numpy as np
import pandas as pd
from .preprocessing import MEASUREMENTS

def add_features(df):
    result = df.copy()
    for col in MEASUREMENTS:
        if col in result:
            result[col + "_missing"] = result[col].isna().astype("int8")
    for col in ["LS_AREA", "LS_VOLUME"]:
        if col in result:
            result["log1p_" + col.lower()] = np.log1p(result[col])
    if "TRIGGERING" in result:
        result["trigger_group"] = result["TRIGGERING"].map({"Rainfall": "Rainfall", "Heavy rainfall": "Heavy rainfall", "Anthropogenic": "Anthropogenic", "Road cutting": "Road cutting"}).astype("string")
    return result
