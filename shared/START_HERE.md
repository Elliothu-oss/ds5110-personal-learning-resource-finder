# Thilo’s starting files

Start with `papers.csv`. It contains 100 arXiv titles and abstracts with 20 papers in each of the five agreed-in-plan topics. The CSV and embedding cache in this packet are a proposed shared freeze. Once both partners use this version, preserve the file and its paper IDs for the final merge.

## Start today

1. Run `python shared/verify.py` from the folder containing `shared`. It uses only the Python standard library. If you are inside `shared`, run `python verify.py`.
2. Use `papers.csv` for TF-IDF and for the LLM’s source text. Read `paper_id` **as a string**. For pandas use `pd.read_csv("shared/papers.csv", dtype={"paper_id": str})`. Numeric conversion can silently remove trailing zeros. Quote checks should use the exact text in `abstract`.
3. Use `embeddings.npy` for semantic retrieval. Row *i* belongs to `embedding_ids.json[i]`. These are 768-dimensional, centered, unit-length vectors. The model, revision, input format and pooling are recorded in `config.json`.
4. Use `example_return.json` immediately as a working five-ID example for Yanglin’s map. Search ranking and reading order can differ. For Sunday, send five step objects in reading order and include `step`, `paper_id`, `role`, `reason`, and `quote`. A file containing multiple plans can map each question ID to its five steps.

## Encode a new question

Use Python 3.11 or newer. In a fresh virtual environment, run the following from the folder containing `shared`. New questions need the pinned pretrained weights on first use. The example JSON and paper cache are ready offline.

```text
python -m pip install -r shared/requirements.txt
python shared/query.py "I want to learn how to build an AI agent"
```

The encoder mean-pools all non-padding tokens, subtracts the saved paper centroid from the new query and normalizes it. Rank the cached paper vectors by their dot product with the resulting query. No re-embedding of documents is necessary. Keep your 20 held-out questions in your own file. Yanglin’s five map probes are development examples.

## Division of work

Your deliverables in the plan are `shared/questions.csv`, `part_b/retrieved.csv`, and `part_b/plans.json`, plus your evaluation, report text and slides. You can build and test all of these using this packet. On merge day the Python figure accepts `plot_map(paper_ids, order)`. The offline HTML also accepts your JSON directly.

The chosen model for this packet is the base pretrained DistilBERT encoder with mean pooling and centering. It differs from the suggested MiniLM sentence encoder. Using the same encoder and centroid on both sides is essential. A model change requires rebuilding the cache and the maps together.
