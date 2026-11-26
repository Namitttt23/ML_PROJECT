import numpy as np
import pandas as pd
from src.preprocessing import clean_inventory, MEASUREMENTS
from src.feature_engineering import add_features
from src.pca_analysis import run_pca

def test_cleaning_preserves_distinct_events_and_unknowns():
    raw=pd.DataFrame({"LATITUDE":[10,10,10],"LONGITUDE":[75,75,75],"LENGTH":[0,5,5],"STATE":[" Orissa ","Orissa","Orissa"],"MOVEMENT_TYPE":["slide","Slide","Slide"],"OBJECTID":[1,2,2]})
    clean,summary=clean_inventory(raw)
    assert len(clean)==2 and summary["exact_duplicate_rows_removed"]==1
    assert pd.isna(clean.iloc[0].LENGTH) and clean.iloc[1].LENGTH==5
    assert set(clean.STATE)=={"Odisha"} and set(clean.MOVEMENT_TYPE)=={"Slide"}
    assert len(clean.drop_duplicates(["LATITUDE","LONGITUDE"]))==1

def test_features_keep_unknowns():
    df=add_features(pd.DataFrame({"LS_AREA":[np.nan,9.0],"TRIGGERING":["Rainfall","unknown mixed"]}))
    assert df.LS_AREA_missing.tolist()==[1,0]
    assert pd.isna(df.log1p_ls_area.iloc[0]) and np.isclose(df.log1p_ls_area.iloc[1],np.log(10))
    assert pd.isna(df.trigger_group.iloc[1])

def test_pca_complete_cases_and_variance(tmp_path):
    rng=np.random.default_rng(1);df=pd.DataFrame(rng.uniform(1,10,(30,6)),columns=MEASUREMENTS);df.loc[0,"LENGTH"]=np.nan
    result,scores=run_pca(df,tmp_path,tmp_path,tmp_path)
    assert result["eligible_complete_cases"]==29 and len(scores)==29
    assert np.isclose(sum(result["explained_variance_ratio"]),1)
    assert result["variance_at_90_percent_components"]>=.9
