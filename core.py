"""Pure Python model loading, inference, explainability, and SQLite history helpers."""
from __future__ import annotations

import os
import re
import sqlite3
from contextlib import closing
from typing import Any

import joblib

from utils import clean, text_stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")


def get_db_path() -> str:
    return os.path.join(BASE_DIR, "history.db")


def load_bundle() -> dict[str, Any]:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_PATH}'. Run 'python train.py' first."
        )
    return joblib.load(MODEL_PATH)


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(get_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE IF NOT EXISTS h("
        "id INTEGER PRIMARY KEY, text TEXT, label TEXT, conf REAL, "
        "ts TEXT DEFAULT CURRENT_TIMESTAMP)"
    )
    return conn


def build_highlights(text: str, word_classes: dict[str, str]) -> list[tuple[str, str]]:
    """Split text into (segment, class) tuples for safe highlighting."""
    parts: list[tuple[str, str]] = []
    for seg in re.split(r"([A-Za-z]+)", text):
        if not seg:
            continue
        cls = word_classes.get(seg.lower(), "") if seg.isalpha() else ""
        parts.append((seg, cls))
    return parts


def build_reason(
    label: str,
    stats: dict[str, int],
    nnz: int,
    fake_words: list[tuple[str, int]],
    real_words: list[tuple[str, int]],
) -> str:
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
            f"Mixed linguistic signals ({len(fake_words)} fake-leaning vs "
            f"{len(real_words)} real-leaning terms; {signal_txt}). Confidence is below 60%."
        )
    if label == "FAKE":
        top_w = ", ".join(w for w, _ in fake_words[:3]) or "overall phrasing"
        return (
            f"Phrasing patterns ({top_w}) aligned more with the fake-news corpus ({signal_txt}). "
            "Detects writing style learned from news articles, not factual truth."
        )
    top_w = ", ".join(w for w, _ in real_words[:3]) or "overall phrasing"
    return (
        f"Reporting style and terms ({top_w}) aligned with credible news articles ({signal_txt}). "
        "Detects writing style, not live fact-checking."
    )


def predict_text(bundle: dict[str, Any], text: str) -> dict[str, Any]:
    model = bundle["model"]
    vec = bundle["vec"]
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
        [(str(names[i]), abs(float(contrib[i]))) for i in nz_idx if contrib[i] < 0],
        key=lambda x: x[1],
        reverse=True,
    )[:6]
    real_raw = sorted(
        [(str(names[i]), float(contrib[i])) for i in nz_idx if contrib[i] > 0],
        key=lambda x: x[1],
        reverse=True,
    )[:6]

    global_max = max(
        [v for _, v in fake_raw] + [v for _, v in real_raw],
        default=1.0,
    )
    fake_words = [(w, max(4, round(v / global_max * 100))) for w, v in fake_raw]
    real_words = [(w, max(4, round(v / global_max * 100))) for w, v in real_raw]

    word_classes: dict[str, str] = {}
    for i in nz_idx:
        term = str(names[i])
        if " " not in term and abs(float(contrib[i])) >= 0.08:
            word_classes[term] = "real" if contrib[i] > 0 else "fake"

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


def save_prediction(text: str, label: str, conf: float) -> int:
    with closing(_db()) as c:
        with c:
            cur = c.execute(
                "INSERT INTO h(text,label,conf) VALUES(?,?,?)",
                (text, label, conf),
            )
            return int(cur.lastrowid or 0)


def fetch_history(verdict_filter: str = "", query: str = "") -> list[dict[str, Any]]:
    clauses, params = [], []
    if verdict_filter in {"REAL", "FAKE", "UNCERTAIN"}:
        clauses.append("label = ?")
        params.append(verdict_filter)
    if query.strip():
        clauses.append("text LIKE ?")
        params.append(f"%{query.strip()}%")
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = f"SELECT id, text, label, conf, ts FROM h{where} ORDER BY id DESC LIMIT 200"
    with closing(_db()) as c:
        rows = c.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def delete_history_item(row_id: int) -> None:
    with closing(_db()) as c:
        with c:
            c.execute("DELETE FROM h WHERE id = ?", (row_id,))


def clear_history() -> None:
    with closing(_db()) as c:
        with c:
            c.execute("DELETE FROM h")


def get_top_model_terms(bundle: dict[str, Any], n: int = 8) -> list[dict[str, Any]]:
    """Return top global fake-leaning and real-leaning terms from LogisticRegression."""
    coefs = bundle["model"].coef_[0]
    names = bundle["vec"].get_feature_names_out()
    ranked = sorted(((str(names[i]), float(coefs[i])) for i in range(len(coefs))), key=lambda x: x[1])
    fake_top = [{"term": t, "weight": round(w, 3), "class": "FAKE"} for t, w in ranked[:n]]
    real_top = [{"term": t, "weight": round(w, 3), "class": "REAL"} for t, w in ranked[-n:]]
    return fake_top + real_top


def compute_confusion_metrics(cm: list[list[int]]) -> list[dict[str, Any]]:
    """Compute Precision, Recall, and F1 (%) for FAKE and REAL from a 2x2 confusion matrix."""
    tn, fp = cm[0]
    fn, tp = cm[1]
    rows = []
    for label, tp_c, fp_c, fn_c in (("FAKE", tn, fn, fp), ("REAL", tp, fp, fn)):
        prec = tp_c / max(tp_c + fp_c, 1) * 100
        rec = tp_c / max(tp_c + fn_c, 1) * 100
        f1 = (2 * prec * rec / max(prec + rec, 1e-9)) if (prec + rec) > 0 else 0.0
        rows.append(
            {
                "class": label,
                "precision": round(prec, 1),
                "recall": round(rec, 1),
                "f1": round(f1, 1),
            }
        )
    return rows


def fetch_dashboard_stats() -> dict[str, Any]:
    with closing(_db()) as c:
        total = int(c.execute("SELECT COUNT(*) FROM h").fetchone()[0])
        avg_conf_row = c.execute("SELECT ROUND(AVG(conf), 1) FROM h").fetchone()[0]
        counts = {
            r["label"]: int(r["n"])
            for r in c.execute("SELECT label, COUNT(*) n FROM h GROUP BY label")
        }
        days = [
            dict(r)
            for r in c.execute(
                "SELECT date(ts) d, label, COUNT(*) n FROM h "
                "GROUP BY d, label ORDER BY d DESC LIMIT 21"
            ).fetchall()
        ]
        all_confs = [
            float(r["conf"])
            for r in c.execute("SELECT conf FROM h").fetchall()
        ]
        recent_rows = [
            dict(r)
            for r in c.execute(
                "SELECT id, label, conf FROM h ORDER BY id DESC LIMIT 30"
            ).fetchall()
        ]
    bins = {"<60%": 0, "60–69%": 0, "70–79%": 0, "80–89%": 0, "90–100%": 0}
    for v in all_confs:
        if v < 60:
            bins["<60%"] += 1
        elif v < 70:
            bins["60–69%"] += 1
        elif v < 80:
            bins["70–79%"] += 1
        elif v < 90:
            bins["80–89%"] += 1
        else:
            bins["90–100%"] += 1
    recent_rows.reverse()
    return {
        "total": total,
        "avg_conf": float(avg_conf_row or 0.0),
        "counts": counts,
        "days": days,
        "conf_bins": [{"bucket": k, "count": v} for k, v in bins.items()],
        "recent_trend": [
            {"check": f"#{r['id']}", "conf": float(r["conf"]), "label": r["label"]}
            for r in recent_rows
        ],
    }
