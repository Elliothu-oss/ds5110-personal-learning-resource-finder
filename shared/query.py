"""Example for Thilo: rank a new question with the same model as the frozen paper vectors."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from encoder import Encoder, SHARED, load_cache

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    ids, vectors = load_cache()
    centroid = np.load(SHARED / "centroid.npy", allow_pickle=False)
    query = Encoder(args.device).questions([args.question], centroid)[0]
    scores = vectors @ query
    rank = np.argsort(-scores, kind="stable")[:5]
    print(json.dumps({"question": args.question, "paper_ids": [ids[i] for i in rank],
                      "scores":[float(scores[i]) for i in rank]}, indent=2))

if __name__ == "__main__":
    main()
