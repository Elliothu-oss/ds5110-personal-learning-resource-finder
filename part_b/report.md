# Direction: search and reading plans

## Questions

We wrote 25 learning questions, five per topic, in `shared/questions.csv`. The five development questions are Yanglin’s practice probes, one per topic, and include the demo question “I want to learn how to build an AI agent”. The 20 test questions were written and committed before any test output was inspected (commit `2a651c8`) and were not used to tune anything. `part_b/question_topics.csv` records the topic each question was written for.

## Search

Both search methods rank the same 100 title-and-abstract texts and return the top five. TF-IDF uses scikit-learn with English stop words, unigrams and bigrams, sublinear term frequency and cosine similarity. Embedding search uses the shared encoder from `shared/encoder.py`: the question is encoded with the same pinned DistilBERT model, mean pooling, paper centroid and normalization as the papers, and ranked by dot product with the cached vectors. For the five development questions the embedding top fives are identical to Yanglin’s `part_a/practice_retrieval.json`, which confirms that both parts run the same encoder. `part_b/retrieved.csv` holds all 250 rows. Question vectors are cached in `part_b/question_vectors.npy`, so the saved questions and the demo need no model download.

We judge relevance in two ways. The topic proxy counts a retrieved paper as relevant when its frozen topic label matches the topic the question was written for; it needs no rater and covers every question. Blinded human judgments use `part_b/human/relevance_sheet.md`: for each test question the union of the two top threes is shuffled and labeled, without the method or score, and a rater marks each paper 1 or 0. `part_b/evaluate.py` maps the labels back and reports precision at three per method with the number of judged questions.

<!-- table:search -->
| Method | Topic precision at 3 | Topic precision at 5 | Human precision at 3 |
| --- | ---: | ---: | ---: |
| TF-IDF | 83.3% | 81.0% | pending |
| Embedding (shared DistilBERT) | 61.7% | 54.0% | pending |

Topic precision uses the 20 test questions and the frozen topic label of each paper. The two methods share 1.1 of five papers on average and return the same first paper for 15% of the questions.
<!-- /table:search -->

TF-IDF is the better retriever on this collection by the topic proxy: 83.3% of its top three share the question’s topic against 61.7% for the embedding search, and the gap is similar at five. The base DistilBERT encoder has no sentence-similarity training, as the Landscape section notes, and its centered mean-pooled vectors favor general phrasing over the specific terms a question names. The two methods are largely different: they share 1.15 of five papers on average and return the same first paper for 15% of the test questions. The reading plans below order the embedding top five, because that is the shared search behind the map; the TF-IDF comparison stays as the small table the project promised.

## Reading plan

`part_b/plan.py` implements `get_plan(question)`. It retrieves five papers, shows them to the model in a shuffled order whose seed comes from the question text, so the model sees neither the search ranking nor the chronology, and asks for five steps. Each step has `step`, `paper_id`, `role` (theory, method or application), a one-sentence `reason` and a `quote` of about 8 to 25 words copied verbatim from the abstract. The frozen prompt, model, effort setting and output schema are in `part_b/prompt.json`; the model is Claude Opus 5.5 (`claude-opus-5-5`) through the Anthropic API with effort set to high, the model’s default adaptive thinking, no sampling parameters and a JSON schema that fixes the output shape. Credentials stay in the local environment.

Validation checks every answer against the frozen corpus: steps numbered 1 to 5, each of the five retrieved IDs used exactly once, a permitted role, a nonempty reason, and a quote that is an exact substring of that paper’s `abstract`. An invalid answer is sent back once with the list of violations. If the second answer still fails, the plan becomes an explicitly labeled oldest-first fallback: publication order, role `fallback`, a reason that says so, and the first sentence of each abstract as the quote, so it still loads in the viewer. Every live call is saved under `part_b/runs/` with the model, prompt hash, date, full request and raw response, including failed attempts. `part_b/plans.json` maps each question ID to its five steps for the map viewer, and `part_b/cache.json` serves saved questions offline, including the demo. The prompt was developed on the five development questions only and frozen before the test questions ran (`frozen_on` in `prompt.json`).

## Evaluation design

- **Faithfulness.** Over all recorded runs: the share of first answers that pass validation, the share of paper-ID sets that are exactly the retrieved five, the share of quotes found verbatim in the right abstract, retries, fallbacks, quote length and whether the reason is one sentence.
- **Repeatability.** Each test question ran three times with the frozen prompt. We report the mean pairwise order agreement between runs, the share of questions with three identical orders, and whether the first paper and the roles stay the same.
- **Order quality.** Pairwise order agreement is the share of the ten paper pairs that two orders place the same way (0.5 for an unrelated order). For the human comparison, two raters independently order the same ten held-out test sets from `part_b/human/ranking_sheet.md` before seeing any model order. We compare the LLM plan, oldest-first, similarity-first and 1,000 random orders against each human order and report the number of human-rated questions and the agreement between the two raters.
- **Baseline coincidence.** Without human data, agreement between the LLM order and the two rule-based orders shows whether the model merely reproduces chronology or search rank.

## Results

<!-- table:faithfulness -->
Pending: no model runs yet. Run `python part_b/run_all.py`.
<!-- /table:faithfulness -->

<!-- table:repeatability -->
Pending: no test runs yet.
<!-- /table:repeatability -->

<!-- table:human_order -->
Pending: no human reading orders yet. Fill `part_b/human/rankings_<name>.csv` from `part_b/human/ranking_sheet.md`, then rerun `python part_b/evaluate.py`. Human-rated questions so far: 0.
<!-- /table:human_order -->

<!-- After python part_b/run_all.py and the human sheets: add two or three sentences here that read the tables, for example whether the plan beats oldest-first against the human orders and how often the model kept the same order across runs. -->

![Search precision for the two methods](figures/search_precision.png)

## Limitations

The embedding search behind the plan is the weakest link: with the base encoder, one or two of the five papers are often off topic, and the plan can only order what it is given. The topic proxy measures topic match, not usefulness for the question, so the blinded human precision is the number to trust. Reading order has no ground truth; agreement with the authors’ own orders on ten questions is a small, noisy reference, and the two raters are also the people who built the system. The quote check proves that a quote exists verbatim, not that it represents the paper fairly. The model has no sampling controls, so repeatability reflects its own variation. All plans come from one model and one frozen prompt; another model or prompt could order differently. Finally, every number here comes from 25 questions on a 100-paper library built for this course.

## Suggested AI-use disclosure for Thilo to review

Claude Code (Claude Fable 5.1) wrote the Direction code, the blinded rating sheets, the evaluation and figure scripts, and drafted this section and the slides under Thilo’s direction. The reading plans themselves are generated by Claude Opus 5.5 through the Anthropic API with the frozen prompt in `part_b/prompt.json`, and every call is saved under `part_b/runs/`. The reported numbers come from the saved program outputs. The human reading orders and relevance judgments are Thilo’s and Yanglin’s own. Add the team’s review and edits before submission, following the course disclosure instructions.
