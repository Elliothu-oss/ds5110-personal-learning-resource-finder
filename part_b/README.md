# Thilo’s part · Search and reading plans

Your part answers the student’s second question: *In what order should I read these papers, and why?* Everything you need from Yanglin is already in [the shared folder](../shared/START_HERE.md). The data and the encoder are ready. You can develop on your own machine.

## Start with one working example

1. Clone this repository and open a terminal in its root. Create your branch with `git switch -c thilo/direction`.
2. Run `python shared/verify.py`. It should report 100 unique papers, five balanced topics and five valid demo IDs. This step needs only Python.
3. Open `Landscape.html` locally, expand **Highlight a partner result**, and load `shared/example_return.json`. It shows the five search hits for “I want to learn how to build an AI agent.”
4. To search a new question, use a fresh Python environment. Run `python -m pip install -r shared/requirements.txt`, then `python shared/query.py "I want to learn how to build an AI agent"`. The first run downloads the pinned pretrained model. The saved paper vectors are ready to use.

## Build and evaluate

| Deliverable | What to do |
| --- | --- |
| `shared/questions.csv` | Write 25 questions across the five topics. Include the demo question. Use columns `q_id,question,split`. Mark five `dev` and lock 20 as `test` before tuning the prompt or inspecting test outputs. |
| `part_b/retrieved.csv` | Rank the same papers with TF-IDF and cosine embedding search. Save the top five per question per method, with columns `q_id,method,rank,paper_id,score`. Preserve paper IDs as strings. |
| `part_b/plan.py` and `part_b/plans.json` | Implement `get_plan(question)`. Give the LLM the question and the five retrieved abstracts. For each paper request its ID, role (theory, method or application), one sentence explaining its place and a short verbatim abstract quote. Save each plan by question ID. |
| Saved prompt and runs | Freeze the prompt after the five development questions. Record the model, prompt, date, inputs and raw responses. Keep credentials in your local environment. Cache the demo so it works offline. |
| `part_b/metrics.json` | Measure pairwise order agreement against human rankings and compare with oldest-first, similarity-first and random. Check paper IDs and quotes for faithfulness. Run each test question three times for repeatability. Compare precision at three for both search methods using blinded relevance judgments. Report the number of human-rated questions for each measure. |
| Report and slides | Write the Direction methods, results and limitations, and draft three or four slides. Record the AI assistance you used according to course instructions. |

**Plan validation.** Number steps 1–5, use each of the five retrieved IDs exactly once, and check every quote as an exact substring of that paper’s `abstract`. Retry an invalid response once. If validation still fails, return an explicitly labeled oldest-first fallback. Keep the raw failed run for the evaluation.

**Optional human comparison.** Before viewing model orders, you and Yanglin can independently rank the same ten held-out sets from shuffled abstracts. Record how many judgments you actually obtain. Use the five development questions for early integration.

## Merge check

Use the [example search result](../shared/example_return.json) to confirm the basic handoff today. For the final demo, save `plans.json` as an object mapping each `q_id` to five step objects. Each object has `step` (integer), `paper_id` (string), `role`, `reason` and `quote`. Load that file in the same map panel and confirm that the five numbers and quotes agree with your reading order. The shared encoder expects the model and centroid documented in [the config](../shared/config.json).

When the demo question works, push your branch with `git push -u origin thilo/direction` and open a pull request. The [project brief](../DS5110_Final_Project_Brief.pdf) has the presentation and report outline.

## Status on 2 December 2026 and how to run

The model runs are done: 65 recorded calls (5 development questions, then 20 test questions three times each) with Claude Opus 5.5 under prompt version 1, frozen on 2026-12-02. Every answer passed validation at the first attempt. `plans.json` (25 questions), `cache.json` (offline demo), `runs/` (full requests and raw responses, including the tuning run `runs/dev-v1`) and `metrics.json` are committed, and the merge check accepts all 25 plans in the viewer and in `plot_map`. What remains is human work.

| Done | Pending |
| --- | --- |
| `shared/questions.csv` (5 dev, 20 test, locked in commit `2a651c8`) and `question_topics.csv` | Human reading orders: fill `human/rankings_<name>.csv` from `human/ranking_sheet.md` (you and Yanglin, independently, before looking at any plan) |
| `search.py` → `retrieved.csv`, `question_vectors.npy` (dev results match Yanglin’s cache) | Human relevance judgments: fill `human/relevance_<name>.csv` from `human/relevance_sheet.md` |
| `plan.py` (`get_plan`), `prompt.json` (version 1, frozen 2026-12-02), `run_plans.py`, `freeze_prompt.py`, `runs/` | After the sheets: rerun `evaluate.py` and `render_results.py`, then add one sentence to `report.md` on the human comparison |
| `plans.json`, `cache.json`, `metrics.json`, `figures/` | Team review of `report.md`, `slides.md` and the AI-use disclosure |
| `human/rankings_ai-*.csv`, `human/relevance_ai-*.csv`: two blinded AI reference raters, reported apart from humans (human-rated questions: 0) | |
| `evaluate.py`, `figures.py`, `render_results.py`, `check_handoff.py`, `test_plan.py`, `test_pipeline.py` | Open the pull request for `thilo/direction` |

Set up once: `python -m venv .venv`, then `.venv\Scripts\python -m pip install -r part_b/requirements.txt` (already done on this machine). Then provide a credential in your own terminal: either `ant auth login` (Claude Console sign-in; `ant` is not installed on Windows by default, see the Anthropic CLI releases) or set `ANTHROPIC_API_KEY` for that terminal. Never paste a key into a file in this repository.

```text
.venv\Scripts\python part_b\plan.py "I want to learn how to build an AI agent"   # demo, served from cache.json, no credential needed
.venv\Scripts\python part_b\evaluate.py && .venv\Scripts\python part_b\render_results.py   # rerun after the human sheets
.venv\Scripts\python part_b\check_handoff.py  # viewer validation of plans.json plus plot_map
.venv\Scripts\python part_b\run_all.py        # whole pipeline; recorded runs are skipped, so this only repeats the checks
```

`run_all.py` first records a development run under `runs/dev-v1` for inspection, then freezes the prompt, reruns the development questions under `runs/dev`, and runs every test question three times under `runs/test`. To change the prompt after inspecting the development run, stop there, run `python part_b/freeze_prompt.py --unfreeze`, edit `prompt.json`, delete `runs/dev` and `runs/test`, and start again. Test outputs must not inform prompt changes.
