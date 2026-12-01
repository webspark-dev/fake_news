import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Sensational, clickbait, and unverified-hedge terms for surface style signals
CLICKBAIT = {
    "shocking",
    "secret",
    "unbelievable",
    "miracle",
    "exposed",
    "hoax",
    "breaking",
    "viral",
    "conspiracy",
    "banned",
    "leaked",
    "bombshell",
    "scandal",
    "stunning",
    "outrage",
    "rumor",
    "allegedly",
    "reportedly",
    "insiders",
    "truth",
}


def clean(text):
    t = str(text).lower()
    t = re.sub(r"http\S+|<.*?>", " ", t)
    # Strip common Reuters wire datelines/mentions to reduce dataset shortcuts
    t = re.sub(r"\b[a-z\s,]{2,30}\(reuters\)\s*[-–—]*", " ", t)
    t = re.sub(r"\breuters\b", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(w for w in t.split() if w not in ENGLISH_STOP_WORDS and len(w) > 2)


def text_stats(text):
    words = re.findall(r"[A-Za-z']+", text)
    return {
        "words": len(words),
        "clickbait": sum(w.lower() in CLICKBAIT for w in words),
        "exclaims": text.count("!"),
        "questions": text.count("?"),
        "caps": sum(w.isupper() and len(w) > 2 for w in words),
        "quotes": len(re.findall(r'["“”][^"“”]{2,}["“”]', text)),
    }
