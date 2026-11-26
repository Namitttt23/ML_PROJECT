# LandslideGuard

This project combines the original LandslideGuard interface with a locally served model trained on the original **synthetic** dataset. It is an academic demonstration, not a real-world warning system. The separate GSI inventory preprocessing and PCA remain available.

## Setup (Windows PowerShell)

```powershell
cd C:\Users\aniru\ml\WHOLE-NEW-PROJECT
py -m pip install -r requirements.txt
cd web
npm ci
cd ..
```

## Rebuild synthetic model and outputs

```powershell
py run_synthetic_training.py
```

This reads the entire 40,000-row `data/raw/landslideguard_synthetic_india.csv`, holds out spatial groups, tunes three models using five grouped folds, saves the winner and produces the 30,842-row stratified export **after training**. The fitted model uses only its training partition. The command also regenerates the website's location scores and metrics using the winner. Source data is never overwritten.

## Start the website

In one PowerShell window, from the project directory:

```powershell
py -m uvicorn web.api.index:app --host 127.0.0.1 --port 8027
```

In another:

```powershell
cd C:\Users\aniru\ml\WHOLE-NEW-PROJECT\web
npm run dev
```

Open http://localhost:3000. Next.js forwards `/predict` to the local API. This configuration is for local use; deployment to Vercel needs separate packaging and testing.

## GSI preprocessing

`py run_preprocessing.py` independently rebuilds the GSI cleaning and descriptive PCA. It does not train the synthetic classifier. See `docs/PREPROCESSING.md`. Model results and viva notes are in `docs/SYNTHETIC_MODEL_TRAINING.md` and `reports/synthetic_training_summary.json`.

Run checks with `py -m pytest tests -q` and `cd web; npm run build`.
