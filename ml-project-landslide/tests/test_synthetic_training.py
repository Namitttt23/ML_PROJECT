import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit,train_test_split
from src.training import FEATURES,SEED

ROOT=Path(__file__).resolve().parents[1]

def test_full_data_and_separate_stratified_export():
    original=pd.read_csv(ROOT/"data/raw/landslideguard_synthetic_india.csv")
    export=pd.read_csv(ROOT/"data/processed/synthetic_sample_30842.csv")
    expected,_=train_test_split(original,train_size=30842,stratify=original.landslide,random_state=SEED)
    pd.testing.assert_frame_equal(export,expected.sort_index().reset_index(drop=True))
    assert len(original)==40000 and len(export)==30842
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(original,original.landslide,original.spatial_block_id))
    assert not set(original.iloc[train].spatial_block_id)&set(original.iloc[test].spatial_block_id)
    summary=json.loads((ROOT/"reports/synthetic_training_summary.json").read_text())
    assert len(train)==summary["training_rows"] and len(test)==summary["test_rows"]

def test_saved_model_matches_report():
    original=pd.read_csv(ROOT/"data/raw/landslideguard_synthetic_india.csv")
    train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(original,original.landslide,original.spatial_block_id))
    model=joblib.load(ROOT/"models/best_synthetic_model.joblib")
    probabilities=model.predict_proba(original.iloc[test][FEATURES])[:,1]
    assert np.isfinite(probabilities).all() and np.all((probabilities>=0)&(probabilities<=1))
    from sklearn.metrics import f1_score
    summary=json.loads((ROOT/"reports/synthetic_training_summary.json").read_text())
    assert np.isclose(f1_score(original.iloc[test].landslide,probabilities>=.5),summary["metrics"][summary["winner"]]["f1"])
