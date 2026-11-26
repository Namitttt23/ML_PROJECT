"""Conservative cleaning: retain event records and unknown measurements."""
import numpy as np
import pandas as pd

MEASUREMENTS = ["LENGTH", "WIDTH", "DEPTH", "HEIGHT", "LS_AREA", "LS_VOLUME"]
PLACEHOLDERS = {"", "n/a", "na", "null", "none", "nan", "not available", "not applicable", "unknown", "-", "--"}
# Explicit, narrow spelling corrections only; other descriptions remain distinct.
STATE_MAP = {"jammu & kashmir": "Jammu and Kashmir", "jammu and kashmir": "Jammu and Kashmir", "orissa": "Odisha", "odisha": "Odisha", "uttaranchal": "Uttarakhand"}
MOVEMENT_MAP = {"slide": "Slide", "fall": "Fall", "flow": "Flow", "topple": "Topple", "slump": "Slump", "creep": "Creep", "subsidence": "Subsidence", "composite": "Composite", "avalanche": "Avalanche", "spread": "Spread"}
TRIGGER_MAP = {"rainfall": "Rainfall", "heavy rainfall": "Heavy rainfall", "anthropogenic": "Anthropogenic", "road cutting": "Road cutting"}

def clean_inventory(raw):
    df = raw.copy()
    exact = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    for c in df.select_dtypes(include=["object", "string"]).columns:
        s = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        df[c] = s.mask(s.str.casefold().isin(PLACEHOLDERS))
    for c in MEASUREMENTS + ["LATITUDE", "LONGITUDE"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    invalid = {}
    for c in MEASUREMENTS:
        if c in df:
            mask = df[c].notna() & (df[c] <= 0)
            invalid[c] = {"zero": int((df[c] == 0).sum()), "negative": int((df[c] < 0).sum())}
            df.loc[mask, c] = np.nan
    # Latitude and longitude are judged against global validity, not an assumed India bounding box.
    for c, lo, hi in [("LATITUDE", -90, 90), ("LONGITUDE", -180, 180)]:
        if c in df:
            bad = df[c].notna() & ~df[c].between(lo, hi)
            invalid[c] = int(bad.sum())
            df.loc[bad, c] = np.nan
    for c, mapping in [("STATE", STATE_MAP), ("MOVEMENT_TYPE", MOVEMENT_MAP), ("TRIGGERING", TRIGGER_MAP)]:
        if c in df:
            key = df[c].str.casefold()
            df[c] = key.map(mapping).fillna(df[c])
    # INITIATION is not assumed to be an event year; only explicit year fields qualify.
    for c in ["EVENT_YEAR", "YEAR"]:
        if c in df:
            y = pd.to_numeric(df[c], errors="coerce")
            df[c] = y.where(y.between(1800, 2100) & (y % 1 == 0)).astype("Int64")
    return df, {"exact_duplicate_rows_removed": exact, "invalid_measurements_and_coordinates": invalid}
