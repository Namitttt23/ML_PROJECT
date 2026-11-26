"""Reproducible grouped comparison on the complete synthetic inventory."""
from pathlib import Path
import hashlib,json,platform
import joblib,numpy as np,pandas as pd
import sklearn,xgboost
from scipy.stats import loguniform,randint,uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix
from sklearn.model_selection import GroupShuffleSplit,StratifiedGroupKFold,RandomizedSearchCV,train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from xgboost import XGBClassifier

NUMERIC=["elevation_m","slope_deg","aspect_sin","aspect_cos","curvature","tpi","twi","ndvi","ndwi","rainfall_24h_mm","rainfall_72h_mm","rainfall_7d_mm","annual_rainfall_mm","soil_moisture","clay_pct","sand_pct","silt_pct","distance_to_road_m","distance_to_river_m","distance_to_fault_m"]
CATEGORICAL=["lulc","lithology"]
FEATURES=NUMERIC+CATEGORICAL
SEED=42

def preprocessor():
    return ColumnTransformer([("numeric",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUMERIC),("categorical",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),CATEGORICAL)])

def candidates():
    def pipe(model):return Pipeline([("preprocess",preprocessor()),("model",model)])
    return {
      "Logistic Regression":(pipe(LogisticRegression(max_iter=1200,random_state=SEED)),{"model__C":loguniform(.03,10)}),
      "Random Forest":(pipe(RandomForestClassifier(n_jobs=1,random_state=SEED)),{"model__n_estimators":randint(50,101),"model__max_depth":[8,14,None],"model__min_samples_leaf":randint(2,9),"model__max_features":["sqrt",.7]}),
      "XGBoost":(pipe(XGBClassifier(objective="binary:logistic",eval_metric="logloss",tree_method="hist",device="cpu",n_jobs=1,random_state=SEED)),{"model__n_estimators":randint(80,181),"model__max_depth":randint(3,7),"model__learning_rate":loguniform(.03,.2),"model__subsample":uniform(.75,.25),"model__colsample_bytree":uniform(.75,.25)})}

def run(root):
    path=root/"data/raw/landslideguard_synthetic_india.csv";df=pd.read_csv(path)
    if len(df)!=40000 or set(df.landslide.unique())!={0,1}:raise ValueError("Expected complete 40,000-row synthetic dataset with both labels")
    X=df[FEATURES];y=df.landslide;groups=df.spatial_block_id
    train_idx,test_idx=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(X,y,groups))
    tr=df.iloc[train_idx];te=df.iloc[test_idx]
    assert not set(tr.spatial_block_id)&set(te.spatial_block_id)
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    folds=list(cv.split(tr[FEATURES],tr.landslide,tr.spatial_block_id))
    for a,b in folds:
        assert not set(tr.iloc[a].spatial_block_id)&set(tr.iloc[b].spatial_block_id)
        assert tr.iloc[a].landslide.nunique()==tr.iloc[b].landslide.nunique()==2
    searches={}
    for name,(pipeline,params) in candidates().items():
        print(f"Training {name}: 3 randomized configurations x 5 grouped folds",flush=True)
        search=RandomizedSearchCV(pipeline,params,n_iter=3,scoring="f1",cv=folds,random_state=SEED,n_jobs=1,return_train_score=True,error_score="raise")
        search.fit(tr[FEATURES],tr.landslide);searches[name]=search
    winner=max(searches,key=lambda n:searches[n].best_score_)
    metrics={}
    for name,s in searches.items():
        pred=s.predict(te[FEATURES]);prob=s.predict_proba(te[FEATURES])[:,1];i=s.best_index_
        metrics[name]={"accuracy":float(accuracy_score(te.landslide,pred)),"precision":float(precision_score(te.landslide,pred,zero_division=0)),"recall":float(recall_score(te.landslide,pred,zero_division=0)),"f1":float(f1_score(te.landslide,pred,zero_division=0)),"roc_auc":float(roc_auc_score(te.landslide,prob)),"pr_auc":float(average_precision_score(te.landslide,prob)),"confusion_matrix":confusion_matrix(te.landslide,pred,labels=[0,1]).tolist(),"cv_f1_mean":float(s.best_score_),"cv_f1_std":float(s.cv_results_["std_test_score"][i]),"cv_train_f1_mean":float(s.cv_results_["mean_train_score"][i]),"best_parameters":{k:(v.item() if isinstance(v,np.generic) else v) for k,v in s.best_params_.items()}}
    result={"dataset":"data/raw/landslideguard_synthetic_india.csv","source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"dataset_rows":len(df),"dataset_label_counts":{str(k):int(v) for k,v in y.value_counts().items()},"features":FEATURES,"training_rows":len(tr),"test_rows":len(te),"training_label_counts":{str(k):int(v) for k,v in tr.landslide.value_counts().items()},"test_label_counts":{str(k):int(v) for k,v in te.landslide.value_counts().items()},"train_blocks":int(tr.spatial_block_id.nunique()),"test_blocks":int(te.spatial_block_id.nunique()),"seed":SEED,"cv_folds":5,"search_iterations":3,"selection":"five-fold grouped positive-class F1","winner":winner,"metrics":metrics,"versions":{"python":platform.python_version(),"sklearn":sklearn.__version__,"xgboost":xgboost.__version__,"pandas":pd.__version__},"provenance":"All labels and environmental values are synthetic; this is not field validation or operational risk."}
    for folder in [root/"models",root/"reports/figures",root/"data/processed"]:folder.mkdir(parents=True,exist_ok=True)
    joblib.dump(searches[winner].best_estimator_,root/"models/best_synthetic_model.joblib")
    # The export is generated only after all models are fitted and the holdout evaluated.
    sample,_=train_test_split(df,train_size=30842,stratify=y,random_state=SEED)
    sample.sort_index().to_csv(root/"data/processed/synthetic_sample_30842.csv",index=False)
    result["post_training_export"]={"rows":len(sample),"label_counts":{str(k):int(v) for k,v in sample.landslide.value_counts().items()},"purpose":"Stratified export after training; not the model training dataset."}
    (root/"reports/synthetic_training_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    from .outputs import write_outputs
    write_outputs(root,result,df,te,searches)
    print(f"Winner: {winner}; CV F1 {metrics[winner]['cv_f1_mean']:.4f}",flush=True)
    return result
