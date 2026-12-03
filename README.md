# Fake News Detection System (TruthLens AI)

Python + NLP (Sublinear TF-IDF + Logistic Regression) + Streamlit

## Run the Streamlit App
```powershell
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Train / Retrain the Model
Place the ISOT dataset (`Fake.csv` and `True.csv`) inside `data/`, then run:
```powershell
python train.py
```
This trains the classifier and saves `models/model.pkl`.

## Project Structure
- `streamlit_app.py` — Streamlit multipage entrypoint
- `app_pages/` — `analyze.py`, `dashboard.py`, `history.py`
- `core.py` & `st_helpers.py` — Inference, word attribution, and SQLite history helpers
- `train.py` & `utils.py` — Model training and text preprocessing
- `models/model.pkl` — Trained TF-IDF + Logistic Regression bundle
