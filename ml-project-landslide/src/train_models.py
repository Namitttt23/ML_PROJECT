"""Spatially grouped comparison of models on COOLR case-control data."""
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import loguniform, randint, uniform
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from .evaluate_models import evaluate, write_outputs

FEATURES = ["elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "clay_pct_0_30cm", "sand_pct_0_30cm", "silt_pct_0_30cm", "bulk_density_g_cm3_0_30cm", "coarse_fragments_pct_0_30cm", "rain_3h_mm", "rain_6h_mm", "rain_12h_mm", "rain_24h_mm", "rain_48h_mm", "rain_72h_mm", "rain_7d_mm", "sm_surface_latest", "sm_rootzone_latest", "sm_surface_24h_mean", "sm_surface_72h_mean", "sm_rootzone_72h_mean"]
SEED = 20261102

def load_data(path):
    df = pd.read_csv(path)
    required = set(FEATURES + ["landslide", "sample_type", "event_group_id", "spatial_block_id", "latitude", "longitude"])
    if not required.issubset(df): raise ValueError(f"Missing columns: {sorted(required-set(df))}")
    if not df.landslide.isin([0, 1]).all(): raise ValueError("Expected binary labels")
    if not ((df.landslide == 1) == (df.sample_type == "positive")).all() or not ((df.landslide == 0) == (df.sample_type == "pseudo_absence")).all(): raise ValueError("Unexpected sample provenance")
    if df.groupby("event_group_id").spatial_block_id.nunique().max() != 1: raise ValueError("Event groups cross blocks")
    return df

def make_split(df):
    # Parent event and its matched locations share the same anchor block.
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    train, test = next(splitter.split(df, df.landslide, groups=df.spatial_block_id))
    if set(df.iloc[train].event_group_id) & set(df.iloc[test].event_group_id): raise ValueError("Event group leakage")
    if min(df.iloc[test].landslide.value_counts()) < 10: raise ValueError("Insufficient test labels")
    return train, test

def candidates():
    # Each CV fit learns missing-value handling and scaling from that fold only.
    def pipe(model):
        return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)), ("scale", StandardScaler()), ("model", model)])
    return {
      "Logistic Regression": (pipe(LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEED)), {"model__C":loguniform(.001, 100)}),
      "Random Forest": (pipe(RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=1)), {"model__n_estimators":randint(100,301),"model__max_depth":[3,5,8,12,None],"model__min_samples_split":randint(2,16),"model__min_samples_leaf":randint(1,9),"model__max_features":["sqrt",.7,1.0]}),
      "XGBoost": (pipe(XGBClassifier(objective="binary:logistic", eval_metric="logloss", tree_method="hist", device="cpu", n_jobs=1, random_state=SEED)), {"model__n_estimators":randint(100,301),"model__max_depth":randint(2,6),"model__learning_rate":loguniform(.01,.15),"model__subsample":uniform(.7,.3),"model__colsample_bytree":uniform(.7,.3),"model__reg_lambda":loguniform(.5,20),"model__min_child_weight":randint(2,10)})}

def train(root):
    path = root / "data/processed/coolr_comparison_training.csv"
    df=load_data(path); train_idx,test_idx=make_split(df)
    train_df,test_df=df.iloc[train_idx],df.iloc[test_idx]
    X=train_df[FEATURES]; y=train_df.landslide; groups=train_df.spatial_block_id
    cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds=list(cv.split(X,y,groups))
    for a,b in folds:
        if set(groups.iloc[a]) & set(groups.iloc[b]) or y.iloc[a].nunique()!=2 or y.iloc[b].nunique()!=2: raise ValueError("Invalid grouped CV fold")
    searches={}; metrics={}; predictions={}
    for name,(pipeline,params) in candidates().items():
        print(f"Training {name}: 10 configurations, 5 grouped folds",flush=True)
        search=RandomizedSearchCV(pipeline,params,n_iter=10,scoring="f1_macro",n_jobs=1,cv=folds,random_state=SEED,refit=True,error_score="raise",return_train_score=True)
        search.fit(X,y); searches[name]=search
    # Choose the winner before evaluating any model on the held-out test set.
    winner=max(searches,key=lambda name: searches[name].best_score_)
    for name,search in searches.items():
        metrics[name],predictions[name]=evaluate(search,test_df[FEATURES],test_df.landslide)
    result={"task":"Retrospective COOLR event vs terrain-matched pseudo-absence discrimination", "seed":SEED,"dataset":"data/processed/coolr_comparison_training.csv","sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"dataset_rows":len(df),"dataset_class_counts":{str(k):int(v) for k,v in df.landslide.value_counts().items()},"features":FEATURES,"target":"landslide: 1 recorded positive, 0 unverified pseudo-absence", "train_rows":len(train_df),"test_rows":len(test_df),"train_class_counts":{str(k):int(v) for k,v in train_df.landslide.value_counts().items()},"test_class_counts":{str(k):int(v) for k,v in test_df.landslide.value_counts().items()},"train_blocks":int(groups.nunique()),"test_blocks":int(test_df.spatial_block_id.nunique()),"cv_folds":5,"split_note":"1-degree parent-event anchor groups, no distance buffer; matched event group held together. Prior experiments used this dataset, so this test is not an independent external validation.","winner":winner,"selection_metric":"5-fold grouped cross-validation macro F1","metrics":metrics,"versions":{"python":platform.python_version(),"scikit_learn":sklearn.__version__,"xgboost":xgboost.__version__,"pandas":pd.__version__,"numpy":np.__version__},"limitations":["Pseudo-absences are unverified, not confirmed non-events.","Rain-trigger selection and spatially biased reporting affect results.","The case-control ratio is artificial; scores are not real-world probabilities.","Features and labels are from COOLR, not the GSI inventory.","Anchor blocks have no explicit distance buffer; nearby points can cross splits.","The source dataset was previously investigated; this is not a fresh external test."]}
    write_outputs(root, result, searches, predictions, test_df)
    print(f"Winner: {winner}; CV macro F1 {searches[winner].best_score_:.4f}",flush=True)
    return result
