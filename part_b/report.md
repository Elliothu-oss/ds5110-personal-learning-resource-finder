# Direction: search and reading plans

## Questions

We wrote 25 learning questions, five per topic, in `shared/questions.csv`. The five development questions are Yanglin’s practice probes, one per topic, and include the demo question “I want to learn how to build an AI agent”. The 20 test questions were written and committed before any test output was inspected (commit `2a651c8`) and were not used to tune anything. `part_b/question_topics.csv` records the topic each question was written for.

## Search

Both search methods rank the same 100 title-and-abstract texts and return the top five. TF-IDF uses scikit-learn with English stop words, unigrams and bigrams, sublinear term frequency and cosine similarity. Embedding search uses the shared encoder from `shared/encoder.py`: the question is encoded with the same pinned DistilBERT model, mean pooling, paper centroid and normalization as the papers, and ranked by dot product with the cached vectors. For the five development questions the embedding top fives are identical to Yanglin’s `part_a/practice_retrieval.json`, which confirms that both parts run the same encoder. `part_b/retrieved.csv` holds all 250 rows. Question vectors are cached in `part_b/question_vectors.npy`, so the saved questions and the demo need no model download.

We judge relevance in two ways. The topic proxy counts a retrieved paper as relevant when its frozen topic label matches the topic the question was written for; it needs no rater and covers every question. Blinded human judgments use `part_b/human/relevance_sheet.md`: for each test question the union of the two top threes is shuffled and labeled, without the method or score, and a rater marks each paper 1 or 0. `part_b/evaluate.py` maps the labels back and reports precision at three per method with the number of judged questions. A rater name that starts with `ai-` marks an AI reference rater, reported apart from the human measure.

<!-- table:search -->
| Method | Topic precision at 3 | Topic precision at 5 | Human precision at 3 | AI-rater precision at 3 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 83.3% | 81.0% | pending | 70.0% (20 questions, 2 raters) |
| Embedding (shared DistilBERT) | 61.7% | 54.0% | pending | 35.8% (20 questions, 2 raters) |

Topic precision uses the 20 test questions and the frozen topic label of each paper. The two methods share 1.15 of five papers on average and return the same first paper for 15% of the questions. Human precision uses people’s blinded judgments (human-rated questions: 0). AI-rater precision uses the blinded judgments of AI reference raters and is not a human measure. The AI raters give the same label to 93% of the 107 papers they both judged.
<!-- /table:search -->

TF-IDF is the better retriever on this collection by the topic proxy: 83.3% of its top three share the question’s topic against 61.7% for the embedding search, and the gap is similar at five. The base DistilBERT encoder has no sentence-similarity training, as the Landscape section notes, and its centered mean-pooled vectors favor general phrasing over the specific terms a question names. The two methods are largely different: they share 1.15 of five papers on average and return the same first paper for 15% of the test questions. The reading plans below order the embedding top five, because that is the shared search behind the map; the TF-IDF comparison stays as the small table the project promised. The blinded AI-rater labels make the gap wider still: 70.0% against 35.8% precision at three over the 20 test questions, with the two raters giving the same label to 93% of the 107 papers.

## Reading plan

`part_b/plan.py` implements `get_plan(question)`. It retrieves five papers, shows them to the model in a shuffled order whose seed comes from the question text, so the model sees neither the search ranking nor the chronology, and asks for five steps. Each step has `step`, `paper_id`, `role` (theory, method or application), a one-sentence `reason` and a `quote` of about 8 to 25 words copied verbatim from the abstract. The frozen prompt, model, effort setting and output schema are in `part_b/prompt.json`; the model is Claude Opus 5.5 (`claude-opus-5-5`) through the Anthropic API with effort set to high, the model’s default adaptive thinking, no sampling parameters and a JSON schema that fixes the output shape. Credentials stay in the local environment.

Validation checks every answer against the frozen corpus: steps numbered 1 to 5, each of the five retrieved IDs used exactly once, a permitted role, a nonempty reason, and a quote that is an exact substring of that paper’s `abstract`. An invalid answer is sent back once with the list of violations. If the second answer still fails, the plan becomes an explicitly labeled oldest-first fallback: publication order, role `fallback`, a reason that says so, and the first sentence of each abstract as the quote, so it still loads in the viewer. Every live call is saved under `part_b/runs/` with the model, prompt hash, date, full request and raw response, including failed attempts. `part_b/plans.json` maps each question ID to its five steps for the map viewer, and `part_b/cache.json` serves saved questions offline, including the demo. The prompt was developed on the five development questions only and frozen before the test questions ran (`frozen_on` in `prompt.json`).

## Evaluation design

- **Faithfulness.** Over all recorded runs: the share of first answers that pass validation, the share of paper-ID sets that are exactly the retrieved five, the share of quotes found verbatim in the right abstract, retries, fallbacks, quote length and whether the reason is one sentence.
- **Repeatability.** Each test question ran three times with the frozen prompt. We report the mean pairwise order agreement between runs, the share of questions with three identical orders, and whether the first paper and the roles stay the same.
- **Order quality.** Pairwise order agreement is the share of the ten paper pairs that two orders place the same way (0.5 for an unrelated order). For the human comparison, two raters independently order the same ten held-out test sets from `part_b/human/ranking_sheet.md` before seeing any model order. We compare the LLM plan, oldest-first, similarity-first and 1,000 random orders against each human order and report the number of human-rated questions and the agreement between the two raters.
- **AI reference raters.** No human sheet was filled by the freeze, so the same blinded sheets went to two fresh Claude sessions (requested as Claude Sonnet 5.5 and Claude Fable 5.1 through Claude Code’s agent tool on 2 December 2026). Each saw only `ranking_sheet.md` and `relevance_sheet.md`, not the plans, the search scores or the paper topics, and wrote `rankings_ai-<model>.csv` and `relevance_ai-<model>.csv`. `evaluate.py` reports them under `ai_raters`, apart from the human measure, which stays at zero rated questions until a person fills a sheet. They are a substitute reference, not human judgment.
- **Baseline coincidence.** Without human data, agreement between the LLM order and the two rule-based orders shows whether the model merely reproduces chronology or search rank.

## Results

<!-- table:faithfulness -->
| Check | All runs | Test runs |
| --- | ---: | ---: |
| Runs recorded | 65 | 60 |
| Valid at the first attempt | 100.0% | 100.0% |
| Valid after one retry | 100.0% | 100.0% |
| Oldest-first fallbacks | 0 | 0 |
| Paper ID sets correct at the first attempt | 100.0% | 100.0% |
| Quotes found verbatim at the first attempt | 100.0% (325 quotes) | 100.0% (300 quotes) |
| Quote length within 8 to 25 words | 92.3% | 91.7% |
| Reason is one sentence | 99.7% | 99.7% |

Roles over all steps: application 57, method 198, theory 70. Role of the first step: application 1, method 5, theory 59.
<!-- /table:faithfulness -->

<!-- table:repeatability -->
| Comparison | Pairwise order agreement | Identical orders |
| --- | ---: | ---: |
| LLM run vs LLM run (20 questions, 3 runs each) | 96.3% | 75.0% |
| LLM plan vs oldest-first | 61.5% | 5.0% |
| LLM plan vs similarity-first | 62.7% | 0.0% |
| Oldest-first vs similarity-first | 51.5% | |

Across the three runs the first paper stays the same for 90% of the questions and a paper keeps its role for 82% of the paper-question pairs.
<!-- /table:repeatability -->

<!-- table:human_order -->
Human-rated questions so far: 0. Fill `part_b/human/rankings_<name>.csv` from `part_b/human/ranking_sheet.md`, then rerun `python part_b/evaluate.py`.

| Order | Agreement with the AI reference order |
| --- | ---: |
| LLM plan (first run) | 85.0% |
| LLM plan (mean of three runs) | 84.7% |
| Oldest-first | 63.0% |
| Similarity-first | 63.0% |
| Random order (1,000 draws) | 49.8% |

AI reference raters, not humans: 2 fresh Claude sessions that saw only the blinded sheet (20 rankings over 10 questions; ai-fable-5-1: 10 questions; ai-sonnet-5-5: 10 questions). They agree with each other on 86.0% of the pairs.
<!-- /table:human_order -->

Faithfulness is not the weak point. All 65 recorded answers passed validation at the first attempt, so the retry and the fallback were never used, and all 325 quotes were found verbatim in the right abstract. The soft misses are small: 8% of the quotes run past 25 words (the longest is 29) and one reason has two sentences. The frozen prompt is also stable. Three runs of the same test question agree on 96% of the paper pairs, 15 of the 20 questions received the identical order three times, and the first paper changed for only two questions. The order is not a copy of either rule: the plan agrees with oldest-first on 62% of pairs and with similarity-first on 63%, only 3 of the 60 test runs reproduce the oldest-first order exactly, and none reproduces the search ranking. The model usually opens with a theory paper (59 of 65 runs), which is what the prompt asks for and also explains the moderate overlap with chronology, since surveys and foundational papers tend to be older. Against the two AI reference orders the plan does better than either rule: it agrees with them on 85.0% of pairs (84.7% averaged over the three runs), against 63.0% for oldest-first, 63.0% for similarity-first and 49.8% for a random order, while the two raters agree with each other on 86.0%, so the plan is about as close to each reference as the references are to each other. Whether a human reader would judge the same way is the question the human comparison answers once a person fills the sheet.

<!-- After the human sheets: add one sentence on whether the plan beats oldest-first and similarity-first against the human orders, with the number of rated questions and raters. -->

![Search precision for the two methods](figures/search_precision.png)

![Pairwise order agreement](figures/order_agreement.png)

## Limitations

The embedding search behind the plan is the weakest link: with the base encoder, one or two of the five papers are often off topic, and the plan can only order what it is given. The topic proxy measures topic match, not usefulness for the question, so blinded relevance judgments are the better measure, and in this version those come from AI raters rather than from people. Reading order has no ground truth, and in this version the reference orders and relevance labels come from two AI raters rather than from people: they share training with the model that wrote the plans, so their agreement with it may overstate agreement with a human reader, and the human-rated count is zero. Ten questions is a small, noisy reference even with human raters, and the people who could fill the sheets also built the system. The quote check proves that a quote exists verbatim, not that it represents the paper fairly. The model has no sampling controls, so repeatability reflects its own variation. All plans come from one model and one frozen prompt; another model or prompt could order differently. Finally, every number here comes from 25 questions on a 100-paper library built for this course.

## Suggested AI-use disclosure for Thilo to review

Claude Code (Claude Fable 5.1) wrote the Direction code, the blinded rating sheets, the evaluation and figure scripts, and drafted this section and the slides under Thilo’s direction. The reading plans themselves are generated by Claude Opus 5.5 through the Anthropic API with the frozen prompt in `part_b/prompt.json`, and every call is saved under `part_b/runs/`. The reported numbers come from the saved program outputs. No human reading orders or relevance judgments were recorded for this version: the reference files `part_b/human/rankings_ai-*.csv` and `relevance_ai-*.csv` were produced by two Claude sessions from the blinded sheets, as described under Evaluation design, and are labeled as AI raters wherever they appear. Add the team’s review and edits before submission, following the course disclosure instructions.
