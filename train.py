"""Train the model from the bundled ISOT CSV files or an Excel export in data/."""
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from utils import clean

FAKE = [
    "Shocking secret cure doctors don't want you to know exposed",
    "You won't believe what this celebrity did, viral hoax revealed",
    "Government secretly plans to ban all phones, insiders reveal",
    "Miracle pill melts fat overnight, banned by big pharma",
    "BREAKING: aliens confirmed living among us, leaked memo shows",
    "Unbelievable! Scientists hide the truth about the moon landing",
    "Secret society controls world weather, shocking proof exposed",
    "This one weird trick makes millions, bankers hate it",
    "Celebrity death hoax spreads, shocking video goes viral",
    "Conspiracy exposed: vaccines contain mind control chips",
]
REAL = [
    "Central bank holds interest rates steady amid slowing inflation",
    "Parliament passes new education funding bill after lengthy debate",
    "Researchers publish study on climate trends in peer reviewed journal",
    "City council approves budget for road repairs and public transport",
    "Unemployment rate falls slightly in the latest quarterly report",
    "Health ministry announces vaccination schedule for the winter season",
    "Company reports quarterly earnings above analyst expectations",
    "Election commission releases official voter turnout figures",
    "University opens new engineering research laboratory this year",
    "Court upholds ruling in long running land dispute case",
]


def load():
    if os.path.exists("data/Fake.csv") and os.path.exists("data/True.csv"):
        f = pd.read_csv("data/Fake.csv")
        f["label"] = 0
        r = pd.read_csv("data/True.csv")
        r["label"] = 1
        df = pd.concat([f, r]).sample(frac=1, random_state=42)
        df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
        return df[["content", "label"]], "ISOT Fake & Real News"

    excel_path = "data/news.csv.xlsx"
    if os.path.exists(excel_path):
        # The supplied workbook combines the ISOT datasets.  Its explicit
        # true/false column is partially blank for fake-news rows, so use the
        # original ISOT subject groups as a safe fallback for those rows.
        df = pd.read_excel(excel_path, usecols=lambda c: c in {"title", "text", "subject", "ture/false"})
        required = {"title", "text", "subject"}
        if not required.issubset(df.columns):
            raise ValueError(f"{excel_path} must contain title, text, and subject columns.")

        explicit = df.get("ture/false", pd.Series(index=df.index, dtype="object"))
        label = explicit.map({True: 1, False: 0})
        label = label.fillna(df["subject"].isin({"politicsNews", "worldnews"}).astype(int))
        df["label"] = label.astype(int)
        df["content"] = df["title"].fillna("").astype(str) + " " + df["text"].fillna("").astype(str)
        df = df[df["content"].str.strip().ne("")]
        return df[["content", "label"]].sample(frac=1, random_state=42), "ISOT Fake & Real News (Excel)"

    print("!! data/Fake.csv + data/True.csv not found -> using tiny DEMO data (not accurate)")
    return pd.DataFrame({"content": FAKE + REAL, "label": [0] * len(FAKE) + [1] * len(REAL)}), "Demo"


def main():
    df, dataset_name = load()
    df["clean"] = df["content"].apply(clean)
    Xtr, Xte, ytr, yte = train_test_split(
        df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=42
    )
    vec = TfidfVectorizer(max_features=12000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    A = vec.fit_transform(Xtr)
    model = LogisticRegression(max_iter=1000, C=1.5).fit(A, ytr)
    pred = model.predict(vec.transform(Xte))
    acc = accuracy_score(yte, pred)
    report = classification_report(yte, pred, target_names=["FAKE", "REAL"], output_dict=True)
    print(f"Accuracy: {acc:.4f}\n", classification_report(yte, pred, target_names=["FAKE", "REAL"]))
    cm = confusion_matrix(yte, pred).tolist()
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "vec": vec,
            "acc": round(acc * 100, 1),
            "cm": cm,
            "dataset": dataset_name,
            "test_total": int(len(yte)),
            "f1_fake": round(report["FAKE"]["f1-score"] * 100, 1),
            "f1_real": round(report["REAL"]["f1-score"] * 100, 1),
        },
        "models/model.pkl",
    )
    print("Saved models/model.pkl")


if __name__ == "__main__":
    main()
