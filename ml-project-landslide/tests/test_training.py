from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.train_models import FEATURES, load_data, make_split
from sklearn.model_selection import StratifiedGroupKFold
from src.train_models import SEED

ROOT=Path(__file__).resolve().parents[1]

def test_provenance_and_separate_holdout_groups():
    df=load_data(ROOT/"data/processed/coolr_comparison_training.csv")
    a,b=make_split(df)
    assert not set(df.iloc[a].event_group_id) & set(df.iloc[b].event_group_id)
    assert not set(df.iloc[a].spatial_block_id) & set(df.iloc[b].spatial_block_id)
    assert set(df.iloc[b].landslide)=={0,1}
    assert not ({"landslide","sample_type","landslide_trigger","latitude","longitude","event_group_id"} & set(FEATURES))
    x=df.iloc[a]; folds=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(x,x.landslide,x.spatial_block_id)
    for train,val in folds:
        assert not set(x.iloc[train].spatial_block_id) & set(x.iloc[val].spatial_block_id)
        assert set(x.iloc[val].landslide)=={0,1}

def test_reject_wrong_sample_provenance(tmp_path):
    df=pd.read_csv(ROOT/"data/processed/coolr_comparison_training.csv")
    df.loc[0,"sample_type"]="fake"; path=tmp_path/"bad.csv";df.to_csv(path,index=False)
    with pytest.raises(ValueError,match="provenance"):load_data(path)
