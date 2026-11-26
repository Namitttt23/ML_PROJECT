"""Run the complete historical-inventory preprocessing and PCA workflow."""
from pathlib import Path
import json
import hashlib
import pandas as pd
from src.preprocessing import clean_inventory
from src.feature_engineering import add_features
from src.data_exploration import profile, iqr_summary
from src.correlation_analysis import correlations
from src.pca_analysis import run_pca
from src.figures import generate
from src.documentation import write_docs

ROOT=Path(__file__).resolve().parent

def main():
    data=ROOT/"data"; processed=data/"processed"; reports=ROOT/"reports"; figures=reports/"figures";models=ROOT/"models"
    for folder in (processed,reports,figures,models):folder.mkdir(parents=True,exist_ok=True)
    inputs=sorted([p for p in data.iterdir() if p.is_file() and p.suffix.lower() in (".csv",".xlsx",".xls") and not p.name.startswith("~$")])
    if len(inputs)!=1: raise ValueError(f"Expected exactly one original dataset in data/; found: {[p.name for p in inputs]}")
    path=inputs[0]
    raw=pd.read_csv(path,low_memory=False) if path.suffix.lower()==".csv" else pd.read_excel(path)
    quality=profile(raw);quality["source_file"]=path.name;quality["source_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    (reports/"data_quality_report.json").write_text(json.dumps(quality,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    clean,decisions=clean_inventory(raw);clean=clean.reset_index(drop=True);clean=add_features(clean)
    clean.to_csv(processed/"cleaned_inventory.csv",index=False)
    iqr=iqr_summary(clean)
    flags=pd.DataFrame({"cleaned_row": range(len(clean))})
    for col, rule in iqr.items():
        flags[col + "_iqr_outlier"] = (clean[col].notna() & ((clean[col] < rule["lower_fence"]) | (clean[col] > rule["upper_fence"])))
    flags.to_csv(processed/"outlier_flags.csv",index=False)
    pearson,pairs=correlations(clean,reports)
    pca,scores=run_pca(clean,processed,models,reports)
    # Missing comparisons use the same original columns and retained records.
    # Profile defines placeholders as missing; cleaning may identify additional invalid zeros.
    summary={"source_file":path.name,"original_rows":len(raw),"original_columns":len(raw.columns),"cleaned_rows":len(clean),"cleaned_columns":len(clean.columns),"original_missing_original_columns":sum(v["count"] for v in quality["missing_values"].values()),"cleaned_missing_original_columns":int(clean[raw.columns].isna().sum().sum()),"remaining_missing_all_columns":int(clean.isna().sum().sum()),"decisions":decisions,"iqr_outliers":iqr,"strong_pearson_pairs":pairs,"added_columns":[c for c in clean if c not in raw],"exact_duplicates_after":int(clean[raw.columns].duplicated().sum())}
    (reports/"preprocessing_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding="utf-8")
    (reports/"pca_summary.json").write_text(json.dumps(pca,indent=2),encoding="utf-8")
    generate(raw,clean,pearson,pca,scores,quality,figures)
    write_docs(ROOT,quality,summary,pca)
    print(f"Input: {path.name}: {len(raw):,} rows x {len(raw.columns)} columns")
    print(f"Cleaned: {len(clean):,} rows x {len(clean.columns)} columns")
    print(f"PCA: {pca['input_dimensions']} features, {pca['eligible_complete_cases']:,} complete events; {pca['components_for_90_percent']} PCs retain {pca['variance_at_90_percent_components']*100:.2f}%")
if __name__=="__main__":main()
