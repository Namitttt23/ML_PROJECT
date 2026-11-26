"""Correlations of observed event dimensions; not causal evidence."""
import pandas as pd
from .preprocessing import MEASUREMENTS

def correlations(df, output):
    cols=[c for c in MEASUREMENTS if c in df]
    x=df[cols]
    pearson=x.corr(method="pearson", min_periods=30)
    spearman=x.corr(method="spearman", min_periods=30)
    pearson.to_csv(output / "pearson_correlation.csv")
    spearman.to_csv(output / "spearman_correlation.csv")
    counts=x.notna().astype(int).T.dot(x.notna().astype(int))
    counts.to_csv(output / "correlation_pair_counts.csv")
    pairs=[]
    for i,c in enumerate(cols):
        for d in cols[i+1:]:
            v=pearson.loc[c,d]
            if pd.notna(v) and abs(v)>=0.8:
                pairs.append({"features":[c,d],"pearson":float(v),"pair_count":int(counts.loc[c,d])})
    return pearson, pairs
