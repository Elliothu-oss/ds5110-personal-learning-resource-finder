# Finding the papers

- Two searches over the same 100 abstracts: TF-IDF with cosine similarity, and the shared DistilBERT embedding behind the map.
- Twenty test questions, four per topic, locked before any output was inspected; five development questions reuse the map’s practice probes.
- Relevance judged two ways: a topic proxy on every question, and blinded human judgments on the mixed top threes.

<!-- table:search -->
| Method | Topic precision at 3 | Topic precision at 5 | Human precision at 3 |
| --- | ---: | ---: | ---: |
| TF-IDF | 83.3% | 81.0% | pending |
| Embedding (shared DistilBERT) | 61.7% | 54.0% | pending |

Topic precision uses the 20 test questions and the frozen topic label of each paper. The two methods share 1.1 of five papers on average and return the same first paper for 15% of the questions.
<!-- /table:search -->

**Speaker note.** TF-IDF wins on topic match because the base encoder has no sentence-similarity training. The map and the plan use the embedding search anyway, so both parts run on one shared model. The two methods share about one paper in five, which is why we judge the union of both top threes.

---

# What to read first

- The five retrieved abstracts go to Claude Opus 5.5 in a shuffled order, with a frozen prompt and a fixed JSON schema.
- Each step names the paper, a role (theory, method, application), one sentence on why it sits there, and a verbatim quote from the abstract.
- Every answer is checked against the frozen corpus: five steps, each ID once, quote found character for character. One retry, then an explicitly labeled oldest-first fallback.

<!-- table:demo_plan -->
Pending: the demo question has not been run yet.
<!-- /table:demo_plan -->

**Speaker note.** Read the demo plan aloud: the order and the quotes come from the saved run, not from a live call. The prompt was tuned on the five development questions only and frozen before the twenty test questions ran. Every call, including failed attempts, is saved with the model, prompt hash and date.

---

# Can we trust the plan?

- Faithfulness: did the model use real IDs and real quotes at the first attempt?
- Repeatability: three runs per test question with the frozen prompt.
- Order quality: pairwise agreement with the authors’ own reading orders on ten held-out questions, against oldest-first, similarity-first and random.

<!-- table:repeatability -->
Pending: no test runs yet.
<!-- /table:repeatability -->

<!-- table:human_order -->
Pending: no human reading orders yet. Fill `part_b/human/rankings_<name>.csv` from `part_b/human/ranking_sheet.md`, then rerun `python part_b/evaluate.py`. Human-rated questions so far: 0.
<!-- /table:human_order -->

![Pairwise order agreement](figures/order_agreement.png)

**Speaker note.** Pairwise agreement is the share of the ten paper pairs that two orders place the same way; an unrelated order scores 50%. State the number of human-rated questions and raters next to every human number. If the human sheets are incomplete, say so and show the repeatability and baseline rows only.

---

# Live demo backup

![Reading plan on the UMAP map](figures/demo_plan_map.png)

Open `Landscape.html`, expand **Highlight a partner result**, load `part_b/plans.json` and pick `q01`. The map numbers the five steps in reading order and shows each reason and quote beside the point.

**Speaker note.** If the browser fails, this figure is the saved output of the same plan. The viewer verifies every quote against the frozen abstract before it displays it.
