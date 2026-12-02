# Data and landscape results

## Data collection

We examined arXiv metadata for a deliberately balanced collection on AI agents and tool use, retrieval-augmented generation, efficient fine-tuning, reasoning and prompting, and evaluation and safety. The candidate lists had 120 entries covering 119 unique identifiers. We retrieved metadata for 118 distinct candidates and selected 100 papers for relevance, coverage and a quota of 20 per topic. Each topic includes three or four surveys or guides. First submission dates range from February 2019 through May 2025. The collection serves the course demo and makes cross-topic comparisons possible. Its topic proportions reflect a design choice and do not estimate the makeup of arXiv.

The frozen release uses versioned arXiv abstract-page metadata. We retained the displayed title and abstract, collapsed repeated whitespace, and checked for duplicate paper IDs and normalized titles. All 100 selected rows survived that final check. Links embedded in some abstracts appear as arXiv’s displayed link text. The standalone paper URL is in its own column. A versioned source manifest and an optional Atom API collection script accompany the exact frozen snapshot. Human review assigned one topic per paper even where topics overlap.

## Embedding and projection

We encoded each title followed by its abstract with pretrained DistilBERT. We mean-pooled the last hidden state over non-padding tokens, subtracted the mean document vector and normalized to unit length. All 100 inputs fit the 512-token limit. The resulting matrix has 100 rows and 768 columns. Query encoding uses the same tokenizer, model, paper centroid and normalization. This base encoder has no sentence-similarity fine-tuning. The observed results depend on this encoder and the corpus. [Model card](https://huggingface.co/distilbert/distilbert-base-uncased)

We ran PCA, t-SNE and UMAP. The comparison fixed t-SNE perplexity and UMAP neighborhood size at 10. We also saved single-seed sensitivity checks at 5 and 15. Five k-means clusters were fitted to the full embedding vectors. We named each cluster with the three nonoverlapping terms with the largest difference between mean within-cluster and outside-cluster TF-IDF. The terms identify groups related to bias and evaluation, retrieval, agents, reasoning, and fine-tuning. The same cluster colors appear in every map. The topic accuracy below uses the independently assigned collection labels, while the colors come from k-means.

![PCA, t-SNE and UMAP on the same corpus, colored by embedding cluster](figures/three_maps.png)

## Results

| Projection | Ten nearest neighbors retained | Trustworthiness at 10 | Topic agreement at 5 | Neighbor stability | Practice spread / random spread |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA | 39.1% | 0.810 | 58.0% | 100.0% | 0.687 |
| t-SNE | 61.0% | 0.921 | 79.7% | 76.1% | 0.666 |
| UMAP | 62.9% | 0.934 | 78.3% | 84.3% | 0.600 |

The table averages seeds 42 through 51. Neighbor retention compares each paper’s top ten by cosine distance in the embeddings with its top ten by Euclidean distance in the map. Trustworthiness penalizes points that look close on the map but rank far away in the embeddings. Topic agreement uses a leave-one-paper-out vote of its five nearest map neighbors. The tied majority-class baseline is 20%. Tied neighbor votes use the nearest tied label. Stability compares ten-neighbor sets across all 45 pairs of runs. Full-solver PCA is deterministic, so its 100% stability is expected.

UMAP retained about six of a paper’s ten embedding neighbors and had the highest retention of the three methods on this collection. t-SNE gave the highest topic agreement. A map can communicate topic structure even when individual nearest-neighbor positions move. Paper selection for search therefore uses the full embeddings. The interface uses the map to locate the retrieved papers.

For five development questions, we took the top five papers by cosine similarity. We averaged the ten pairwise map distances within each group and divided by the average distance from 1,000 random five-paper groups drawn without replacement within each group. On UMAP, the mean ratio was 0.600 over ten seeds. At display seed 42, all five practice groups were closer than the random mean. This measures visual concentration. Human relevance and reading-order quality require the separate Direction evaluation. We did not use the held-out questions for these tests.

![Neighbor retention, topic agreement and stability](figures/map_measures.png)

## Suggested AI-use disclosure for Yanglin to review

An OpenAI assistant helped select public arXiv records, implement and run the Landscape pipeline, check the five-ID integration, and draft the methods, results and slide text. The reported metrics come from the saved program outputs. Add the team’s own review, edits and independent evaluation before submission, following the course disclosure instructions.
