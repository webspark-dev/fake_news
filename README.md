# Fake News Detection System (TruthLens AI)
Python + NLP (TF-IDF) + Scikit-learn + Flask

## Run
    pip install -r requirements.txt
    python train.py      # trains and saves models/model.pkl
    python app.py        # open http://127.0.0.1:5000

## Use the real dataset (recommended)
Download "Fake and Real News Dataset" (ISOT) from Kaggle, put Fake.csv and True.csv inside data/, then run train.py again.
Without them, train.py uses a tiny demo set so the app still runs (results will not be accurate).

## Pages
/ Analyze | /dashboard Charts + metrics | /history Past results | /export CSV
