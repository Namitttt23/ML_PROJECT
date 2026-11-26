"""Presentation-ready charts; visualizations never remove unusual records."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .preprocessing import MEASUREMENTS

plt.rcParams.update({"figure.figsize": (10,6), "figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold"})
BLUE="#26738b"
def save(path):
    plt.tight_layout(); plt.savefig(path, dpi=160, bbox_inches="tight"); plt.close()
def bar(series,title,xlabel,path,n=12):
    s=series.value_counts().head(n).sort_values()
    if s.empty: return
    plt.figure(figsize=(10, max(4, len(s)*.4)));plt.barh(s.index.astype(str),s.values,color=BLUE);plt.title(title);plt.xlabel(xlabel);save(path)
def generate(raw,clean,pearson,pca,scores,quality,fig):
    missing={c:v["percent"] for c,v in quality["missing_values"].items() if v["count"]}
    missing=dict(sorted(missing.items(),key=lambda x:x[1],reverse=True)[:20]);plt.figure(figsize=(11,8));plt.barh(list(missing)[::-1],list(missing.values())[::-1],color=BLUE);plt.xlabel("Missing or placeholder values (%)");plt.title("Top 20 columns with missing values, original inventory");save(fig/"missing_values.png")
    for c,title,name in [("MOVEMENT_TYPE","Recorded movement types","movement_types.png"),("TRIGGERING","Recorded triggering descriptions","triggering_factors.png"),("STATE","Inventory records by state","top_states.png")]:
        if c in clean:bar(clean[c],title,"Number of records",fig/name)
    year=next((c for c in ["EVENT_YEAR","YEAR"] if c in clean),None)
    if year and clean[year].notna().any():
        s=clean[year].dropna().value_counts().sort_index();plt.figure();plt.plot(s.index,s.values);plt.title("Recorded events by year");plt.xlabel("Event year");plt.ylabel("Number of records");save(fig/"event_year.png")
    cols=[c for c in MEASUREMENTS if c in clean]; fig1,axes=plt.subplots(2,3,figsize=(13,8));
    for ax,c in zip(axes.flat,cols):
        s=clean[c].dropna();ax.hist(np.log1p(s),bins=40,color=BLUE);ax.set_title(f"{c} (n={len(s):,})");ax.set_xlabel("log(1 + recorded value)");ax.set_ylabel("Records")
    fig1.suptitle("Historical dimension distributions (log scale)",fontweight="bold");save(fig/"measurement_distributions.png")
    plt.figure(figsize=(9,7)); im=plt.imshow(pearson,vmin=-1,vmax=1,cmap="coolwarm");plt.colorbar(im,label="Pearson correlation");plt.xticks(range(len(cols)),cols,rotation=45,ha="right");plt.yticks(range(len(cols)),cols);plt.title("Pairwise correlation of recorded dimensions")
    for i in range(len(cols)):
        for j in range(len(cols)):
            v=pearson.iloc[i,j];plt.text(j,i,f"{v:.2f}" if np.isfinite(v) else "NA",ha="center",va="center",fontsize=8)
    save(fig/"correlation_heatmap.png")
    fig1,axes=plt.subplots(2,3,figsize=(13,8));
    for ax,c in zip(axes.flat,cols):
        s=clean[c].dropna();ax.boxplot(np.log1p(s),vert=False,showfliers=True,flierprops={"markersize":1});ax.set_title(f"{c} (n={len(s):,})");ax.set_xlabel("log(1 + recorded value)")
    fig1.suptitle("Historical measurements: box plots, no exclusions",fontweight="bold");save(fig/"outlier_boxplots.png")
    ratios=np.array(pca["explained_variance_ratio"]);cum=np.cumsum(ratios);x=np.arange(1,len(ratios)+1);plt.figure();plt.bar(x,ratios*100,color=BLUE,label="Individual");plt.plot(x,cum*100,"o-",color="#b64d36",label="Cumulative");plt.axhline(90,color="gray",ls="--",lw=1);plt.axhline(95,color="gray",ls=":",lw=1);plt.xticks(x);plt.xlabel("Principal component");plt.ylabel("Explained variance (%)");plt.title(f"PCA explained variance (n={len(scores):,} complete events)");plt.legend();save(fig/"pca_variance.png")
    plt.figure();plt.scatter(scores.PC1,scores.PC2,s=4,alpha=.22,color=BLUE,rasterized=True);plt.xlabel(f"PC1 ({ratios[0]*100:.1f}% variance)");plt.ylabel(f"PC2 ({ratios[1]*100:.1f}% variance)");plt.title(f"Historical dimensions in PCA space (n={len(scores):,})");save(fig/"pca_scatter.png")
