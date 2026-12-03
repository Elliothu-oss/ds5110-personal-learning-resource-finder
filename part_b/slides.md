# Finding the papers

- Two searches over the same 100 abstracts: TF-IDF with cosine similarity, and the shared DistilBERT embedding behind the map.
- Twenty test questions, four per topic, locked before any output was inspected; five development questions reuse the map’s practice probes.
- Relevance judged two ways: a topic proxy on every question, and blinded judgments on the mixed top threes (two AI reference raters in this version; the sheets are ready for people).

<!-- table:search -->
| Method | Topic precision at 3 | Topic precision at 5 | Human precision at 3 | AI-rater precision at 3 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 83.3% | 81.0% | pending | 70.0% (20 questions, 2 raters) |
| Embedding (shared DistilBERT) | 61.7% | 54.0% | pending | 35.8% (20 questions, 2 raters) |

Topic precision uses the 20 test questions and the frozen topic label of each paper. The two methods share 1.15 of five papers on average and return the same first paper for 15% of the questions. Human precision uses people’s blinded judgments (human-rated questions: 0). AI-rater precision uses the blinded judgments of AI reference raters and is not a human measure. The AI raters give the same label to 93% of the 107 papers they both judged.
<!-- /table:search -->

**Speaker note.** TF-IDF wins on topic match, and by a wider margin under the blinded AI-rater labels (70% against 36% at three), because the base encoder has no sentence-similarity training. The map and the plan use the embedding search anyway, so both parts run on one shared model. The two methods share about one paper in five, which is why we judge the union of both top threes.

---

# What to read first

- The five retrieved abstracts go to Claude Opus 5.5 in a shuffled order, with a frozen prompt and a fixed JSON schema.
- Each step names the paper, a role (theory, method, application), one sentence on why it sits there, and a verbatim quote from the abstract.
- Every answer is checked against the frozen corpus: five steps, each ID once, quote found character for character. One retry, then an explicitly labeled oldest-first fallback.

<!-- table:demo_plan -->
Model claude-opus-5-5, prompt version 1, run 2026-12-03.

1. **Reasoning with Language Model Prompting: A Survey** (2022, theory). This survey on reasoning with language model prompting gives the foundational background on how LLMs reason, which is the core 'brain' of any AI agent.  
   “This paper provides a comprehensive survey of cutting-edge research on reasoning with language model prompting.”
2. **Toolformer: Language Models Can Teach Themselves to Use Tools** (2023, method). Once reasoning is understood, Toolformer shows how a language model learns to call external tools, a key capability that turns an LLM into an agent.  
   “We introduce Toolformer, a model trained to decide which APIs to call, when to call them, what arguments to pass”
3. **AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation** (2023, method). AutoGen directly answers the question by providing a practical framework for building agents that combine LLMs, tools and human input, building on the reasoning and tool-use ideas.  
   “AutoGen is an open-source framework that allows developers to build LLM applications via multiple agents that can converse with each other to accomplish tasks.”
4. **WebArena: A Realistic Web Environment for Building Autonomous Agents** (2023, application). WebArena provides a realistic environment to test agents you build on long-horizon web tasks, showing how far current agents fall short.  
   “We experiment with several baseline agents, integrating recent techniques such as reasoning before acting.”
5. **GAIA: a benchmark for General AI Assistants** (2023, application). GAIA closes the path with a general benchmark for evaluating assistant agents across reasoning, browsing and tool use, helping you measure your agent's robustness.  
   “GAIA proposes real-world questions that require a set of fundamental abilities such as reasoning, multi-modality handling, web browsing, and generally tool-use proficiency.”
<!-- /table:demo_plan -->

**Speaker note.** Read the demo plan aloud: the order and the quotes come from the saved run, not from a live call. The prompt was tuned on the five development questions only and frozen before the twenty test questions ran. Every call, including failed attempts, is saved with the model, prompt hash and date.

---

# Can we trust the plan?

- Faithfulness: did the model use real IDs and real quotes at the first attempt?
- Repeatability: three runs per test question with the frozen prompt.
- Order quality: pairwise agreement with reference reading orders on ten held-out questions, against oldest-first, similarity-first and random. The reference comes from two blinded AI raters; no human sheet was filled by the freeze.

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

![Pairwise order agreement](figures/order_agreement.png)

**Speaker note.** Pairwise agreement is the share of the ten paper pairs that two orders place the same way; an unrelated order scores 50%. Say plainly that the reference raters are two Claude sessions that saw only the blinded sheets, not the authors, and that the human-rated count is zero. If the human sheets are incomplete, say so and show the repeatability and baseline rows only. Numbers to say: 65 recorded calls, all valid at the first attempt, no retry or fallback; three runs agree on 96% of pairs and give the identical order for 15 of 20 questions; the plan agrees with oldest-first on 62% of pairs and with similarity-first on 63%, so it is not a copy of either rule. Against the two AI reference orders the plan scores 85%, both rules 63% and random 50%, and the two raters agree with each other on 86%.

---

# Live demo backup

![Reading plan on the UMAP map](figures/demo_plan_map.png)

Open `Landscape.html`, expand **Highlight a partner result**, load `part_b/plans.json` and pick `q01`. The map numbers the five steps in reading order and shows each reason and quote beside the point.

**Speaker note.** If the browser fails, this figure is the saved output of the same plan. The viewer verifies every quote against the frozen abstract before it displays it.
