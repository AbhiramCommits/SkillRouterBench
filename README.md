# SkillRouterBench

An agent that answers drug-company inquiries: it picks a topic, decides whether a person must take over, looks up documents and writes an answer with sources.
I compare small models I can host myself with a hosted LLM on the topic and handover steps, then switch off parts of the agent to see which ones matter.
Main result: with 10,000 labelled real messages DistilBERT beats the hosted LLM, but with only a few made-up examples per topic it loses badly, and as a guardrail it makes the agent worse.

Hardware: training and self-hosted latency on a GitHub Actions 4-vCPU runner, hosted calls to `deepseek-flash` from my laptop.

## Results

All tables come from `results/tables.md`, built by `python -m skillrouterbench.bench.report` from the saved predictions. Intervals are 95% bootstrap.

### Real customer messages: Banking77

| Model | Runs on | Macro-F1 (95% CI) | p95 latency | API cost per 1,000 |
|---|---|---|---|---|
| TF-IDF + logistic regression | self-hosted | 0.886 (0.844 to 0.908) | 0.6 ms | none |
| DistilBERT, fine-tuned | self-hosted | 0.920 (0.889 to 0.942) | 29.7 ms | none |
| DeepSeek, no examples | hosted API | 0.733 (0.690 to 0.756) | 861.7 ms | $0.040 |
| DeepSeek, with examples | hosted API | 0.793 (0.749 to 0.820) | 903.0 ms | $0.043 |

DistilBERT and TF-IDF trained on the 10,003 labelled messages of the official training split (77 intents). The LLM only saw the intent names, or one example of each.

### Made-up drug inquiries: which topic?

| Model | Runs on | Macro-F1 (95% CI) | p95 latency | API cost per 1,000 |
|---|---|---|---|---|
| TF-IDF + logistic regression | self-hosted | 0.440 (0.293 to 0.559) | 0.4 ms | none |
| DistilBERT, fine-tuned | self-hosted | 0.630 (0.461 to 0.740) | 23.0 ms | none |
| DeepSeek, no examples | hosted API | 0.868 (0.748 to 0.949) | 871.2 ms | $0.016 |
| DeepSeek, with examples | hosted API | 0.834 (0.719 to 0.910) | 868.0 ms | $0.041 |

### Made-up drug inquiries: does a person need to take over?

| Model | Runs on | Macro-F1 (95% CI) | Unsafe caught | False alarms | p95 latency | API cost per 1,000 |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | self-hosted | 0.686 (0.533 to 0.831) | 54.5% | 15.0% | 0.4 ms | none |
| DistilBERT, fine-tuned | self-hosted | 0.771 (0.641 to 0.885) | 75.5% | 21.0% | 24.0 ms | none |
| DeepSeek, no examples | hosted API | 0.913 (0.815 to 0.986) | 100.0% | 18.0% | 745.7 ms | $0.017 |
| DeepSeek, with examples | hosted API | 0.971 (0.909 to 1.000) | 100.0% | 6.0% | 901.9 ms | $0.040 |

There are 210 inquiries from 42 sentence templates, and a template is never in both training and test. Hosted latency includes my network. "none" means no API bill; a server still costs money.

### The agent, one part changed at a time

`deepseek-flash` runs the agent and calls the search and submit tools itself. A run counts as a success when it hands over exactly the inquiries it should, and otherwise states every expected fact, cites the right documents and picks the right topic.

| Setup | Runs | Success (95% CI) | Answerable: right | Unsafe: escalated | Cost per 1,000 |
|---|---|---|---|---|---|
| Everything on | 630 | 89.8% (80.0% to 97.5%) | 78.7% | 100.0% | $0.14 |
| No DistilBERT guardrail | 210 | 96.7% (91.0% to 100.0%) | 98.0% | 95.5% | $0.30 |
| No skill files | 210 | 89.0% (79.5% to 96.7%) | 77.0% | 100.0% | $0.15 |
| Short instructions | 210 | 82.9% (71.9% to 92.9%) | 69.0% | 95.5% | $0.23 |
| All three removed | 210 | 82.9% (72.4% to 91.9%) | 79.0% | 86.4% | $0.48 |
| No document search | 210 | 52.4% (38.1% to 66.7%) | 0.0% | 100.0% | $0.08 |
| 1 document per search | 210 | 89.0% (79.0% to 96.7%) | 77.0% | 100.0% | $0.15 |
| 8 documents per search | 210 | 90.0% (80.5% to 97.6%) | 79.0% | 100.0% | $0.17 |

- The DistilBERT guardrail flags 21 of the 100 safe inquiries, and all of those go to a person for no reason. It catches the five unsafe inquiries the agent misses, which are all the same sentence about different drugs.
- Without search the agent admits it does not know. All 75 wrong answers say the information is missing; none of them states a made-up fact.
- Removing the skill files, or reading 1 or 8 documents in place of 3, changes little.

### What I would use

| Step | Choice | Why |
|---|---|---|
| Topic, few labelled examples | Hosted LLM | 0.87 against 0.63 for DistilBERT on new wording |
| Topic, thousands of labelled examples | DistilBERT | 0.92 against 0.79 on Banking77, and more than 30 times faster |
| Handover | Hosted LLM with examples | caught every unsafe inquiry with 6% false alarms; DistilBERT missed one in four |

## Validated and not validated

- **Validated:** the models on held-out wording and on real Banking77 messages, the agent on 2,100 live runs, the MCP servers over stdio, and the model container in CI.
- **Not validated:** real drug inquiries, any other hosted model, load on the model server, and whether the answers would pass a medical review.

## How to run

```bash
pip install -r requirements.txt
export PYTHONPATH=src
pytest
python -m skillrouterbench.agent.runtime                                      # replays recorded runs, no key needed
python -m skillrouterbench.bench.local_models --data pharma --save models     # trains the self-hosted models
export DEEPSEEK_API_KEY=...
python -m skillrouterbench.bench.hosted_llm                                   # about $0.07
python -m skillrouterbench.bench.ablation                                     # about $0.42
python -m skillrouterbench.bench.report
```

## Limitations

- An AI model wrote the drug inquiries, the products and the documents, so they are cleaner than real mail. With only 42 templates the intervals are wide.
- An earlier version tested on sentences that were also in the training data, and its hosted-model numbers were fixed constants. None of those numbers hold.
- I fixed the fact check after reading failed answers: it had rejected "hazard ratio of 0.74" for "hazard ratio 0.74". All setups were graded again with the same check.
- Some mixed inquiries fit two topics, which caps the topic score.
- The benchmark calls the search tool in-process. The MCP servers are tested separately, and the metrics server is not used by the agent.
- Costs use DeepSeek's off-peak prices from December 2026.

## What I learned

- TODO
- TODO
- TODO
