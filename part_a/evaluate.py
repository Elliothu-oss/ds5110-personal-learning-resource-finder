"""Compare maps of the frozen paper embeddings. All querying here uses practice questions."""
import csv
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
import sklearn
import umap
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.manifold import TSNE, trustworthiness
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from shared.encoder import CONFIG, load_cache, read_papers

SEED = CONFIG["random_seed"]
METHODS = ("PCA", "t-SNE", "UMAP")

def project(vectors, method, seed, scale=10):
    if method == "PCA":
        model = PCA(n_components=2, svd_solver="full")
    elif method == "t-SNE":
        model = TSNE(n_components=2, perplexity=scale, init="random", metric="cosine",
                     random_state=seed, max_iter=1000, learning_rate="auto")
    else:
        model = umap.UMAP(n_components=2, n_neighbors=scale, min_dist=0.1,
                          metric="cosine", random_state=seed, n_jobs=1)
    return model.fit_transform(vectors)

def neighbors(dist, k):
    dist = dist.copy()
    np.fill_diagonal(dist, np.inf)
    return np.argsort(dist, axis=1, kind="stable")[:, :k]

def overlap(first, second):
    return float(np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(first, second)]))

def name_clusters(papers, vectors):
    labels = KMeans(n_clusters=5, n_init=30, random_state=SEED).fit_predict(vectors)
    stop = ENGLISH_STOP_WORDS.union({"language","languages","models","model","llms","llm","large",
                                     "paper","using","based","approach","results","tasks","task",
                                     "performance","learning","new","propose","method","methods"})
    tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words=sorted(stop), min_df=2,
                            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]+\b")
    matrix = tfidf.fit_transform([p["title"] + " " + p["abstract"] for p in papers])
    terms = tfidf.get_feature_names_out()
    names = {}
    for label in sorted(set(labels)):
        within = np.asarray(matrix[labels == label].mean(axis=0)).ravel()
        outside = np.asarray(matrix[labels != label].mean(axis=0)).ravel()
        words = []
        for idx in np.argsort(-(within - outside)):
            word = terms[idx]
            if all(not (set(word.split()) & set(other.split())) for other in words):
                words.append(word)
            if len(words) == 3:
                break
        names[int(label)] = " / ".join(words)
    return labels, names

def topic_accuracy(labels, nearby):
    hits = []
    for i, group in enumerate(nearby[:, :5]):
        votes = [labels[j] for j in group]
        counts = Counter(votes)
        winner = max(votes, key=counts.get)  # Nearest voter breaks a tie.
        hits.append(winner == labels[i])
    return float(np.mean(hits))

def five_spreads(dist, groups):
    a, b = np.triu_indices(5, 1)
    return dist[groups[:, a], groups[:, b]].mean(axis=1)

def measure(vectors, positions, original, topics, top_fives, random_sets):
    d = squareform(pdist(positions))
    nearby = neighbors(d, 10)
    random_mean = float(five_spreads(d, random_sets).mean())
    ratios = five_spreads(d, top_fives) / random_mean
    return nearby, {
        "neighbor_recall_at_10": overlap(original, nearby),
        "trustworthiness_at_10": float(trustworthiness(vectors, positions, n_neighbors=10, metric="cosine")),
        "topic_accuracy_at_5": topic_accuracy(topics, nearby),
        "practice_spread_ratio": float(ratios.mean()),
        "practice_groups_below_random_mean": int((ratios < 1).sum()),
        "practice_spread_ratios": ratios.tolist()}

def main():
    ids, vectors = load_cache()
    papers = read_papers()
    topics = [p["topic"] for p in papers]
    groups, names = name_clusters(papers, vectors)
    full_nn = neighbors(squareform(pdist(vectors, metric="cosine")), 10)
    query_vectors = np.load(HERE / "practice_vectors.npy")
    scores = query_vectors @ vectors.T
    top5 = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    rng = np.random.default_rng(SEED)
    random_sets = np.array([rng.choice(len(ids), 5, replace=False) for _ in range(1000)])
    questions = json.loads((HERE / "practice_questions.json").read_text())
    retrieval = [{"question": q, "paper_ids": [ids[i] for i in ix], "scores": [float(s[i]) for i in ix]}
                 for q, ix, s in zip(questions, top5, scores)]
    (HERE / "practice_retrieval.json").write_text(json.dumps(retrieval, indent=2))
    results = {"display_method":"UMAP", "display_seed":SEED, "seeds":list(range(SEED, SEED + 10)),
               "settings":{"perplexity":10,"umap_n_neighbors":10,"umap_min_dist":0.1,
               "tsne_init":"random","umap_init":"spectral","sensitivity":[5,10,15],"random_sets":1000,
               "neighbor_k":10,"topic_k":5,"cluster_k":5},
               "versions":{"sklearn":sklearn.__version__,"numpy":np.__version__,
                           "scipy":scipy.__version__,"umap":umap.__version__},
               "majority_topic_accuracy": max(Counter(topics).values()) / len(topics),
               "cluster_terms": names, "methods":{}}
    rows = []
    for method in METHODS:
        runs, neighborhoods, sensitivity = [], [], {}
        for seed in results["seeds"]:
            positions = project(vectors, method, seed)
            nearby, values = measure(vectors, positions, full_nn, topics, top5, random_sets)
            runs.append(dict(seed=seed, **values))
            neighborhoods.append(nearby)
            if seed == SEED:
                for i, (x, y) in enumerate(positions):
                    rows.append(dict(method=method, paper_id=ids[i], x=float(x), y=float(y),
                                     cluster_id=int(groups[i]), cluster_name=names[int(groups[i])]))
        stability = [overlap(a, b) for a, b in itertools.combinations(neighborhoods, 2)]
        if method != "PCA":
            for scale in (5, 10, 15):
                if scale == 10:
                    sensitivity[scale] = runs[0]["neighbor_recall_at_10"]
                else:
                    coords = project(vectors, method, SEED, scale)
                    sensitivity[scale] = overlap(full_nn, neighbors(squareform(pdist(coords)), 10))
        summary = {key: float(np.mean([r[key] for r in runs])) for key in (
            "neighbor_recall_at_10","trustworthiness_at_10","topic_accuracy_at_5","practice_spread_ratio")}
        summary["stability_at_10"] = float(np.mean(stability))
        results["methods"][method] = dict(mean=summary, runs=runs, sensitivity_recall=sensitivity,
                                          stability_pairwise=stability)
    for filename, dataset, fields in [
        ("all_maps.csv", rows, list(rows[0])),
        ("map.csv", [r for r in rows if r["method"] == "UMAP"], list(rows[0])[1:])]:
        with (HERE / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(dataset)
    (HERE / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({m:r["mean"] for m,r in results["methods"].items()}, indent=2))

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
