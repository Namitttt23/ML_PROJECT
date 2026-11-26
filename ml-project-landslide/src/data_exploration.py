"""Dataset profiling, coordinate duplicates and exploratory IQR flags."""
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from .preprocessing import MEASUREMENTS, PLACEHOLDERS

def profile(df):
    missing = {}
    categories = {}
    for c in df:
        s = df[c]
        mask = s.isna()
        if pd.api.types.is_string_dtype(s) or s.dtype == object:
            mask = mask | s.astype("string").str.strip().str.casefold().isin(PLACEHOLDERS).fillna(False)
            values = s.astype("string").str.strip().value_counts(dropna=False)
            categories[c] = {str(k): int(v) for k, v in values.items()}
        missing[c] = {"count": int(mask.sum()), "percent": float(mask.mean()*100)}
    num = df.select_dtypes(include="number")
    stats = num.describe(percentiles=[.01,.25,.5,.75,.99]).replace({np.nan: None}).to_dict()
    suspicious = {}
    for c in num:
        suspicious[c] = {"zeros": int((num[c] == 0).sum()), "negatives": int((num[c] < 0).sum())}
    pairs = df[["LATITUDE", "LONGITUDE"]].apply(pd.to_numeric, errors="coerce").dropna()
    valid = pairs[pairs.LATITUDE.between(-90,90) & pairs.LONGITUDE.between(-180,180)]
    unique = valid.drop_duplicates()
    near_pairs = 0
    near_points = 0
    if len(unique) > 1:
        tree = BallTree(np.radians(unique.to_numpy()), metric="haversine")
        counts = tree.query_radius(np.radians(unique.to_numpy()), r=0.1/6371.0088, count_only=True)-1
        near_pairs = int(counts.sum()//2)
        near_points = int((counts>0).sum())
    return {"rows":len(df), "columns":len(df.columns), "column_types":{c:str(t) for c,t in df.dtypes.items()}, "missing_values":missing, "exact_duplicate_rows":int(df.duplicated().sum()), "repeated_coordinate_rows_beyond_first":int(valid.duplicated().sum()), "unique_coordinate_locations_with_neighbor_within_100m":near_points, "unique_coordinate_pairs_within_100m":near_pairs, "near_coordinate_note":"Distinct valid coordinate pairs only; spherical distance <= 100 m. Not proof of duplicate events.", "categorical_values":categories, "numeric_statistics":stats, "numeric_zeros_negatives":suspicious, "invalid_coordinates":int((~(pairs.LATITUDE.between(-90,90)&pairs.LONGITUDE.between(-180,180))).sum()), "label_assessment":"Inventory consists of recorded landslide events; no verified non-landslide label identified."}

def iqr_summary(df):
    out={}
    for c in MEASUREMENTS:
        if c not in df: continue
        s=df[c].dropna(); q1=s.quantile(.25); q3=s.quantile(.75); iqr=q3-q1
        low=q1-1.5*iqr; high=q3+1.5*iqr
        out[c]={"n":int(len(s)),"lower_fence":float(low),"upper_fence":float(high),"flagged":int(((s<low)|(s>high)).sum())}
    return out
