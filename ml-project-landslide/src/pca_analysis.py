"""PCA of complete, positive historical dimensions only."""
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from .preprocessing import MEASUREMENTS

def run_pca(df, processed, models, reports):
    cols=[c for c in MEASUREMENTS if c in df]
    if len(cols)<2: raise ValueError("At least two historical measurements are required for PCA")
    # Complete cases avoid fabricating measurements. This is a selected sample.
    complete=df[cols].dropna()
    if len(complete)<3: raise ValueError("Too few complete observations for PCA")
    if (complete.std() == 0).any(): raise ValueError("PCA inputs must vary")
    pipe=Pipeline([("scale", StandardScaler()), ("pca", PCA(svd_solver="full"))])
    scores=pipe.fit_transform(complete)
    pca=pipe.named_steps["pca"]
    ratios=pca.explained_variance_ratio_; cumulative=np.cumsum(ratios)
    k90=int(np.searchsorted(cumulative,.90)+1); k95=int(np.searchsorted(cumulative,.95)+1)
    names=[f"PC{i+1}" for i in range(len(cols))]
    selected=df[cols].copy(); selected.insert(0,"cleaned_row",np.arange(len(df)))
    selected.to_csv(processed / "selected_features.csv",index=False)
    result=pd.DataFrame(scores,columns=names);result.insert(0,"cleaned_row",complete.index.to_numpy())
    result.to_csv(processed / "pca_components.csv",index=False)
    pd.DataFrame(pca.components_.T,index=cols,columns=names).to_csv(reports / "pca_loadings.csv",index_label="feature")
    pd.DataFrame({"component":names,"explained_variance_ratio":ratios,"cumulative_variance_ratio":cumulative}).to_csv(reports / "pca_variance.csv",index=False)
    joblib.dump(pipe, models / "pca_pipeline.joblib")
    return {"features":cols,"input_dimensions":len(cols),"eligible_complete_cases":len(complete),"excluded_incomplete_cases":len(df)-len(complete),"selection":"All six measurements present and strictly positive after cleaning; no imputation; complete-case descriptive sample.","explained_variance_ratio":ratios.tolist(),"cumulative_variance_ratio":cumulative.tolist(),"components_for_90_percent":k90,"variance_at_90_percent_components":float(cumulative[k90-1]),"components_for_95_percent":k95,"variance_at_95_percent_components":float(cumulative[k95-1]),"interpretation":"Describes historical event dimensions, not advance prediction or model accuracy."},result
