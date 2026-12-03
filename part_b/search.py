"""Rank the 100 frozen papers for a question with TF-IDF and with the shared embedding encoder.

Running this file writes part_b/retrieved.csv: the top five papers per question per method,
with columns q_id, method, rank, paper_id, score. Paper IDs stay strings throughout.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from shared.encoder import SHARED, load_cache, read_papers  # noqa: E402

TOP_K = 5
METHODS = ("tfidf", "embedding")
QUESTIONS = SHARED / "questions.csv"
VECTOR_CACHE = HERE / "question_vectors.npy"
VECTOR_INDEX = HERE / "question_vectors.json"
TFIDF_SETTINGS = dict(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)


def read_questions():
    with QUESTIONS.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def normalize(question):
    """Collapse whitespace so cache lookups ignore spacing differences."""
    return " ".join(question.split())


class TfidfSearch:
    """Cosine similarity between a question and each title + abstract under TF-IDF."""

    def __init__(self, papers):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.ids = [p["paper_id"] for p in papers]
        self.vectorizer = TfidfVectorizer(**TFIDF_SETTINGS)
        self.matrix = self.vectorizer.fit_transform([p["title"] + " " + p["abstract"] for p in papers])

    def scores(self, questions):
        query = self.vectorizer.transform([normalize(q) for q in questions])
        return (query @ self.matrix.T).toarray()  # rows are L2-normalized, so this is cosine


def encode_questions(questions, device="cpu"):
    """Return one centered unit vector per question, encoding only questions missing from the cache."""
    cached_texts, cached = [], np.zeros((0, 768), dtype=np.float32)
    if VECTOR_CACHE.is_file() and VECTOR_INDEX.is_file():
        cached_texts = json.loads(VECTOR_INDEX.read_text(encoding="utf-8"))
        cached = np.load(VECTOR_CACHE, allow_pickle=False)
    wanted = [normalize(q) for q in questions]
    missing = [q for q in dict.fromkeys(wanted) if q not in cached_texts]
    if missing:
        from shared.encoder import Encoder
        centroid = np.load(SHARED / "centroid.npy", allow_pickle=False)
        fresh = Encoder(device).questions(missing, centroid)
        cached_texts = cached_texts + missing
        cached = np.concatenate([cached, fresh.astype(np.float32)])
        np.save(VECTOR_CACHE, cached)
        VECTOR_INDEX.write_text(json.dumps(cached_texts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    index = {text: i for i, text in enumerate(cached_texts)}
    return cached[[index[q] for q in wanted]]


def embedding_scores(questions, device="cpu"):
    ids, vectors = load_cache()
    return encode_questions(questions, device) @ vectors.T


def top_k(scores, ids, k=TOP_K):
    order = np.argsort(-scores, kind="stable")[:k]
    return [{"paper_id": ids[i], "score": float(scores[i])} for i in order]


def retrieve(question, method="embedding", k=TOP_K, device="cpu"):
    """Top-k papers for one question as a list of {paper_id, score} in rank order."""
    papers = read_papers()
    ids = [p["paper_id"] for p in papers]
    if method == "tfidf":
        scores = TfidfSearch(papers).scores([question])[0]
    elif method == "embedding":
        scores = embedding_scores([question], device)[0]
    else:
        raise ValueError(f"Unknown method {method!r}; choose one of {METHODS}.")
    return top_k(scores, ids, k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    papers = read_papers()
    ids = [p["paper_id"] for p in papers]
    questions = read_questions()
    texts = [q["question"] for q in questions]
    all_scores = {"tfidf": TfidfSearch(papers).scores(texts),
                  "embedding": embedding_scores(texts, args.device)}
    rows = []
    for method in METHODS:
        for q, scores in zip(questions, all_scores[method]):
            for rank, hit in enumerate(top_k(scores, ids), start=1):
                rows.append(dict(q_id=q["q_id"], method=method, rank=rank,
                                 paper_id=hit["paper_id"], score=f"{hit['score']:.6f}"))
    with (HERE / "retrieved.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ["q_id", "method", "rank", "paper_id", "score"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # The five development questions are Yanglin's practice probes: the cached top fives must agree.
    practice = {p["question"]: p["paper_ids"] for p in
                json.loads((ROOT / "part_a" / "practice_retrieval.json").read_text(encoding="utf-8"))}
    agree = 0
    for q, scores in zip(questions, all_scores["embedding"]):
        if q["question"] in practice:
            agree += [h["paper_id"] for h in top_k(scores, ids)] == practice[q["question"]]
    print(f"Wrote {len(rows)} rows for {len(questions)} questions. "
          f"Development top fives matching part_a/practice_retrieval.json: {agree}/{len(practice)}.")


if __name__ == "__main__":
    main()
