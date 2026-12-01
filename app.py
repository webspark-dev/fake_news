import csv
import io
import os
import re
import sqlite3
import tempfile
from contextlib import closing

import joblib
import numpy as np
from flask import Flask, Response, jsonify, redirect, render_template, request, url_for

from utils import clean, text_stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))

MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Trained model not found at '{MODEL_PATH}'. Run 'python train.py' first."
    )

M = joblib.load(MODEL_PATH)
model, vec = M["model"], M["vec"]
DB = (
    os.path.join(tempfile.gettempdir(), "history.db")
    if os.environ.get("VERCEL")
    else os.path.join(BASE_DIR, "history.db")
)


def db():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS h("
        "id INTEGER PRIMARY KEY, text TEXT, label TEXT, conf REAL, "
        "ts TEXT DEFAULT CURRENT_TIMESTAMP)"
    )
    return conn


def build_highlights(text, word_classes):
    """Split text into (segment, css_class) tuples for XSS-safe inline highlighting."""
    parts = []
    for seg in re.split(r"([A-Za-z]+)", text):
        if not seg:
            continue
        cls = word_classes.get(seg.lower(), "") if seg.isalpha() else ""
        parts.append((seg, cls))
    return parts


def build_reason(label, stats, nnz, fake_words, real_words):
    if nnz < 3:
        return (
            "Too few recognizable vocabulary terms matched the training data. "
            "Verify this text manually from trusted sources."
        )
    signals = []
    if stats["clickbait"] > 0:
        signals.append(f"{stats['clickbait']} sensational/hedge term(s)")
    if stats["exclaims"] > 0:
        signals.append(f"{stats['exclaims']} exclamation mark(s)")
    if stats["caps"] > 0:
        signals.append(f"{stats['caps']} ALL-CAPS word(s)")
    signal_txt = ", ".join(signals) if signals else "no explicit clickbait punctuation or caps"

    if label == "UNCERTAIN":
        return (
            f"Mixed linguistic signals ({len(fake_words)} fake-leaning vs {len(real_words)} real-leaning terms; "
            f"{signal_txt}). Confidence is below 60%."
        )
    if label == "FAKE":
        top_w = ", ".join(w for w, _ in fake_words[:3]) or "overall phrasing"
        return (
            f"Phrasing patterns ({top_w}) aligned more with the fake-news corpus ({signal_txt}). "
            "Note: detects writing style learned from news articles, not factual truth."
        )
    top_w = ", ".join(w for w, _ in real_words[:3]) or "overall phrasing"
    return (
        f"Reporting style and terms ({top_w}) aligned with credible news articles ({signal_txt}). "
        "Note: detects writing style, not live fact-checking."
    )


def predict(text):
    cleaned = clean(text)
    X = vec.transform([cleaned])
    stats = text_stats(text)
    nnz = int(X.nnz)

    if nnz < 3:
        return {
            "label": "UNCERTAIN",
            "conf": 50.0,
            "pf": 50.0,
            "pr": 50.0,
            "fake_words": [],
            "real_words": [],
            "highlights": [(text, "")],
            "stats": stats,
            "reason": build_reason("UNCERTAIN", stats, nnz, [], []),
            "nnz": nnz,
        }

    p = model.predict_proba(X)[0]  # [fake, real]
    conf = float(max(p)) * 100
    label = "UNCERTAIN" if conf < 60 else ("REAL" if p[1] >= 0.5 else "FAKE")

    contrib = X.toarray()[0] * model.coef_[0]
    names = vec.get_feature_names_out()
    nz_idx = X.nonzero()[1]

    fake_raw = sorted(
        [(names[i], abs(float(contrib[i]))) for i in nz_idx if contrib[i] < 0],
        key=lambda x: x[1],
        reverse=True,
    )[:5]
    real_raw = sorted(
        [(names[i], float(contrib[i])) for i in nz_idx if contrib[i] > 0],
        key=lambda x: x[1],
        reverse=True,
    )[:5]

    global_max = max(
        [v for _, v in fake_raw] + [v for _, v in real_raw],
        default=1.0,
    )
    fake_words = [(w, max(4, round(v / global_max * 100))) for w, v in fake_raw]
    real_words = [(w, max(4, round(v / global_max * 100))) for w, v in real_raw]

    word_classes = {}
    for i in nz_idx:
        term = names[i]
        if " " not in term and abs(float(contrib[i])) >= 0.08:
            word_classes[term] = "hl-real" if contrib[i] > 0 else "hl-fake"

    return {
        "label": label,
        "conf": round(conf, 1),
        "pf": round(float(p[0]) * 100, 1),
        "pr": round(float(p[1]) * 100, 1),
        "fake_words": fake_words,
        "real_words": real_words,
        "highlights": build_highlights(text, word_classes),
        "stats": stats,
        "reason": build_reason(label, stats, nnz, fake_words, real_words),
        "nnz": nnz,
    }


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def do_predict():
    text = request.form.get("news_text", "").strip()
    if len(text) < 10:
        return render_template(
            "index.html", error="Please enter at least 10 characters.", news_text=text
        )
    res = predict(text)
    with closing(db()) as c:
        with c:
            c.execute(
                "INSERT INTO h(text,label,conf) VALUES(?,?,?)",
                (text, res["label"], res["conf"]),
            )
    return render_template("result.html", text=text, res=res)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    if len(text) < 10:
        return jsonify({"error": "Please provide at least 10 characters in 'text'."}), 400
    res = predict(text)
    with closing(db()) as c:
        with c:
            c.execute(
                "INSERT INTO h(text,label,conf) VALUES(?,?,?)",
                (text, res["label"], res["conf"]),
            )
    return jsonify(
        {
            "label": res["label"],
            "confidence": res["conf"],
            "fake_prob": res["pf"],
            "real_prob": res["pr"],
            "fake_words": [{"word": w, "weight": v} for w, v in res["fake_words"]],
            "real_words": [{"word": w, "weight": v} for w, v in res["real_words"]],
            "stats": res["stats"],
            "reason": res["reason"],
        }
    )


@app.route("/dashboard")
def dashboard():
    with closing(db()) as c:
        total = c.execute("SELECT COUNT(*) FROM h").fetchone()[0]
        avg_conf_row = c.execute("SELECT ROUND(AVG(conf), 1) FROM h").fetchone()[0]
        counts = {
            r["label"]: r["n"]
            for r in c.execute("SELECT label, COUNT(*) n FROM h GROUP BY label")
        }
        days = c.execute(
            "SELECT date(ts) d, label, COUNT(*) n FROM h "
            "GROUP BY d, label ORDER BY d DESC LIMIT 21"
        ).fetchall()
    return render_template(
        "dashboard.html",
        total=total,
        avg_conf=avg_conf_row or 0.0,
        counts=counts,
        acc=M["acc"],
        cm=M["cm"],
        f1_fake=M.get("f1_fake", M["acc"]),
        f1_real=M.get("f1_real", M["acc"]),
        dataset=M.get("dataset", "ISOT"),
        test_total=M.get("test_total", sum(sum(r) for r in M["cm"])),
        days=[dict(r) for r in days],
    )


@app.route("/history")
def history():
    f = request.args.get("f", "").upper()
    if f not in {"REAL", "FAKE", "UNCERTAIN"}:
        f = ""
    q_text = request.args.get("q", "").strip()

    clauses, params = [], []
    if f:
        clauses.append("label = ?")
        params.append(f)
    if q_text:
        clauses.append("text LIKE ?")
        params.append(f"%{q_text}%")

    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT * FROM h{where} ORDER BY id DESC LIMIT 200"
    with closing(db()) as c:
        rows = c.execute(sql, params).fetchall()
    return render_template("history.html", rows=rows, f=f, q=q_text)


@app.route("/history/<int:row_id>")
def history_detail(row_id):
    with closing(db()) as c:
        row = c.execute("SELECT * FROM h WHERE id = ?", (row_id,)).fetchone()
    if not row:
        return redirect(url_for("history"))
    res = predict(row["text"])
    return render_template("result.html", text=row["text"], res=res, from_history=True)


@app.route("/history/<int:row_id>/delete", methods=["POST"])
def history_delete(row_id):
    with closing(db()) as c:
        with c:
            c.execute("DELETE FROM h WHERE id = ?", (row_id,))
    return redirect(url_for("history"))


@app.route("/history/clear", methods=["POST"])
def history_clear():
    with closing(db()) as c:
        with c:
            c.execute("DELETE FROM h")
    return redirect(url_for("history"))


@app.route("/export")
def export():
    with closing(db()) as c:
        rows = c.execute("SELECT id,label,conf,ts,text FROM h ORDER BY id DESC").fetchall()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "label", "confidence", "date", "text"])
    for r in rows:
        snippet = r["text"][:200].replace("\r", " ").replace("\n", " ")
        writer.writerow([r["id"], r["label"], r["conf"], r["ts"], snippet])
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=history.csv"},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=os.environ.get("FLASK_DEBUG") == "1")
