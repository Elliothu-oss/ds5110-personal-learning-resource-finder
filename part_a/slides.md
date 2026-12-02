# Where does a learning question sit?

A student asks, “I want to learn how to build an AI agent.” The search returns five papers. Can a map show which papers belong together and how much to trust their position?

**Speaker note.** The two outputs answer different questions. Yanglin maps the papers. Thilo determines the reading sequence.

---

# A library of 100 papers

- Twenty arXiv abstracts in each of five topics, including three or four surveys or guides per topic.
- The five topics cover agents and tools, retrieval, fine-tuning, reasoning, and evaluation and safety.
- We froze each title, abstract and paper ID before mapping. All 100 title–abstract inputs fit the encoder’s 512-token window.

**Speaker note.** The candidate lists contained 119 distinct IDs. Metadata was retrieved for 118. We chose 100 for topic fit and balance. The curated mix represents this library.

---

# Three views of the same embeddings

![PCA, t-SNE and UMAP](figures/three_maps.png)

Five clusters come from the full 768-dimensional embeddings. The same paper keeps its color across projections.

**Speaker note.** Open the live map and hover over a paper to see its title and year. The professor’s example has five numbered search hits. Thilo’s plan can supply a different order.

---

# UMAP keeps about six of ten neighbors

![Comparison of map quality measures](figures/map_measures.png)

UMAP retains 62.9% of the ten nearest neighbors. t-SNE gives the highest topic agreement at 79.7%. On UMAP, five-paper practice results average 60.0% of the spread of random groups.

**Speaker note.** These are ten-run averages on our collection. Across runs, UMAP retains 84.3% of map neighbors. Topic agreement has a 20% majority baseline. The full embeddings decide retrieval. The map helps explain where results sit.
