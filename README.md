# Fake News Detection System (TruthLens AI)

Python + NLP (Sublinear TF-IDF + Logistic Regression) + Flask

## Run Locally
    pip install -r requirements.txt
    python app.py        # open http://127.0.0.1:5000

## Retrain the Model (optional)
Download the ISOT "Fake and Real News Dataset" (`Fake.csv` and `True.csv`) into `data/`, or add the supplied `news.csv.xlsx` Excel export, then:
    pip install -r requirements-train.txt
    python train.py      # trains and saves models/model.pkl

## Deploy on Vercel
- `vercel.json` routes traffic to `app.py` (`app` WSGI object).
- When `VERCEL` is set, SQLite writes to `/tmp/history.db` (ephemeral across cold starts).
- `requirements.txt` contains runtime-only packages (`flask`, `scikit-learn`, `joblib`).

## Pages
`/` Analyze | `/dashboard` Charts + metrics | `/history` Search & filter | `/export` CSV | `POST /api/predict` JSON API
