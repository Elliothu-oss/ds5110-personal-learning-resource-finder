# DS5110 · Personal Learning Resource Finder

Yanglin’s Landscape shows where papers sit in a collection of 100 arXiv abstracts. Thilo’s Direction uses the same library to build a reading plan for a student’s question.

**Thilo, start with [your setup and task list](part_b/README.md).** It includes the first command to run after cloning, the expected outputs, the evaluation criteria, and how to test your reading order against the map. The [frozen paper collection](shared/papers.csv) includes every abstract and its arXiv link. See the [project brief](DS5110_Final_Project_Brief.pdf) for the joint deliverables.

**Open `Landscape.html` in a browser.** It contains all 100 papers, three maps and five real practice retrievals. It works offline. Choose a projection or a practice question. Hover over a point to see its title and year. Click a point to open its arXiv page when online.

**Give Thilo the shared packet.** `shared/START_HERE.md` explains the paper IDs, encoder, cache and return format. The two partners should confirm this paper list and model before Thilo locks his test set. His part can run independently afterward. For a first check, open **Highlight a partner result** and load `shared/example_return.json`. The map should number Toolformer, GAIA, AutoGen, the reasoning survey, and WebArena in that order. These are retrieval ranks for the demo question. A final reading plan supplies its own sequence and exact quotes.

## Project files

| File | Purpose |
| --- | --- |
| `shared/papers.csv` | Frozen title, abstract, date, topic, link and string ID for each paper |
| `shared/embeddings.npy`, `shared/embedding_ids.json`, `shared/centroid.npy` | Cached vectors, row IDs and query transformation |
| `shared/config.json`, `shared/encoder.py`, `shared/query.py` | Exact pretrained model, settings and query example |
| `sources/selection.json`, `sources/records.jsonl`, `collect.py` | Selection, versioned source records and collection code |
| `part_a/map.csv`, `part_a/all_maps.csv`, `part_a/plot_map.py` | Default map, all projections and Python integration |
| `part_a/metrics.json`, `part_a/evaluate.py` | Ten-seed measurements and calculation code |
| `part_a/report.md`, `part_a/slides.md`, `part_a/figures/` | Draft report section, four slide drafts with speaker notes, and exportable figures |

## Rebuild or verify

The delivered map, measurements and cached vectors run as a demo immediately. For an independent checksum check run `python shared/verify.py`. From the project directory, the following commands rebuild the results. Python 3.11–3.13 is recommended. The first model download needs internet. Use `--device cuda` if PyTorch has a working CUDA device.

```text
python -m pip install -r requirements.txt
python collect.py
python shared/encoder.py
python part_a/evaluate.py
python part_a/figures.py
python part_a/plot_map.py
```

The packaged measurements used the saved float32 vectors. Re-encoding on a different device or with different numerical libraries can change low-order digits. `shared/checksums.json` fingerprints the distributed freeze. To independently retrieve the exact arXiv versions from the Atom API, run `python collect.py --api-output api_comparison.csv`. The immutable released CSV uses arXiv’s displayed abstract text, so Atom link formatting may differ. The five map practice queries are separate from Thilo’s held-out evaluation.

## Sunday integration

```python
from part_a.plot_map import plot_map

steps = sorted(returned_plan, key=lambda s: s["step"])
ids = [s["paper_id"] for s in steps]
figure = plot_map(ids, order=ids)
```

The function returns a Plotly figure for embedding in the joint app. The standalone viewer accepts the same steps directly, verifies each supplied quote against the frozen abstract and shows the reasons beside the numbered points. For a multi-question JSON file, map each question ID to its list of five steps and use the selector in the viewer. For a new question, Thilo’s search and reading-plan code supplies the result. The browser’s five built-in questions work offline from saved output.

**Remaining team work.** Review the selected corpus and model, reconcile the course’s AI disclosure rules, add Thilo’s actual plan, then rehearse the joined demo. The optional blinded human reading orders must come from the two reviewers.
