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
