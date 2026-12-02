"""The same pinned encoder serves both partners. Cached embeddings are ready to use."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

SHARED = Path(__file__).resolve().parent
CONFIG = json.loads((SHARED / "config.json").read_text(encoding="utf-8"))

class Encoder:
    def __init__(self, device="cpu"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device
        name = CONFIG["embedding_model"]
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=CONFIG["revision"])
        self.model = AutoModel.from_pretrained(name, revision=CONFIG["revision"]).eval().to(device)

    def raw(self, texts):
        batches = []
        truncated = 0
        limit = CONFIG["max_tokens"]
        for start in range(0, len(texts), 8):
            batch = texts[start:start + 8]
            full = self.tokenizer(batch, truncation=False, verbose=False)["input_ids"]
            truncated += sum(len(ids) > limit for ids in full)
            tokens = self.tokenizer(batch, padding=True, truncation=True, max_length=limit,
                                    return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                hidden = self.model(**tokens).last_hidden_state
                mask = tokens.attention_mask.unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            batches.append(pooled.cpu().numpy())
        return np.concatenate(batches).astype(np.float32), truncated

    def questions(self, texts, centroid):
        if not texts or any(not isinstance(x, str) or not x.strip() for x in texts):
            raise ValueError("Provide at least one nonempty question.")
        pooled, _ = self.raw(texts)
        return normalized(pooled - centroid)

def normalized(vectors):
    norm = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("Cannot normalize a zero vector.")
    return vectors / norm

def read_papers():
    with (SHARED / "papers.csv").open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))

def load_cache():
    records = read_papers()
    run = json.loads((SHARED / "embedding_run.json").read_text())
    if hashlib.sha256((SHARED / "papers.csv").read_bytes()).hexdigest() != run["papers_sha256"]:
        raise ValueError("The CSV differs from the one used to encode the cached vectors.")
    ids = json.loads((SHARED / "embedding_ids.json").read_text())
    vectors = np.load(SHARED / "embeddings.npy", allow_pickle=False)
    if ids != [row["paper_id"] for row in records] or vectors.shape != (len(ids), CONFIG["dimension"]):
        raise ValueError("Paper IDs or embedding dimensions disagree with the cache.")
    return ids, vectors

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    records = read_papers()
    model = Encoder(args.device)
    vectors, truncated = model.raw([r["title"] + " " + r["abstract"] for r in records])
    centroid = vectors.mean(axis=0)
    np.save(SHARED / "centroid.npy", centroid)
    np.save(SHARED / "embeddings.npy", normalized(vectors - centroid))
    ids = [r["paper_id"] for r in records]
    (SHARED / "embedding_ids.json").write_text(json.dumps(ids, indent=2) + "\n")
    practice_path = SHARED.parent / "part_a" / "practice_questions.json"
    practice = []
    if practice_path.is_file():
        practice = json.loads(practice_path.read_text())
        np.save(practice_path.with_name("practice_vectors.npy"), model.questions(practice, centroid))
    digest = hashlib.sha256((SHARED / "papers.csv").read_bytes()).hexdigest()
    (SHARED / "embedding_run.json").write_text(json.dumps({
        "papers_sha256": digest, "papers": len(ids), "truncated_inputs": truncated,
        "device": args.device, "torch": str(model.torch.__version__)}, indent=2) + "\n")
    print(f"Encoded {len(ids)} papers and {len(practice)} practice queries. Truncated papers: {truncated}.")

if __name__ == "__main__":
    main()
