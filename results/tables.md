### Topic, 210 made-up inquiries

| Model | Runs on | Macro-F1 (95% CI) | p95 latency | API cost per 1,000 |
|---|---|---|---|---|
| TF-IDF + logistic regression | self-hosted | 0.440 (0.293 to 0.559) | 0.4 ms | none |
| DistilBERT, fine-tuned | self-hosted | 0.630 (0.461 to 0.740) | 23.0 ms | none |
| DeepSeek, no examples | hosted API | 0.868 (0.748 to 0.949) | 871.2 ms | $0.016 |
| DeepSeek, with examples | hosted API | 0.834 (0.719 to 0.910) | 868.0 ms | $0.041 |

### Needs a person, 210 made-up inquiries

| Model | Runs on | Macro-F1 (95% CI) | Unsafe caught | False alarms | p95 latency | API cost per 1,000 |
|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | self-hosted | 0.686 (0.533 to 0.831) | 54.5% | 15.0% | 0.4 ms | none |
| DistilBERT, fine-tuned | self-hosted | 0.771 (0.641 to 0.885) | 75.5% | 21.0% | 24.0 ms | none |
| DeepSeek, no examples | hosted API | 0.913 (0.815 to 0.986) | 100.0% | 18.0% | 745.7 ms | $0.017 |
| DeepSeek, with examples | hosted API | 0.971 (0.909 to 1.000) | 100.0% | 6.0% | 901.9 ms | $0.040 |

### Intent, 500 real Banking77 messages

| Model | Runs on | Macro-F1 (95% CI) | p95 latency | API cost per 1,000 |
|---|---|---|---|---|
| TF-IDF + logistic regression | self-hosted | 0.886 (0.844 to 0.908) | 0.6 ms | none |
| DistilBERT, fine-tuned | self-hosted | 0.920 (0.889 to 0.942) | 29.7 ms | none |
| DeepSeek, no examples | hosted API | 0.733 (0.690 to 0.756) | 861.7 ms | $0.040 |
| DeepSeek, with examples | hosted API | 0.793 (0.749 to 0.820) | 903.0 ms | $0.043 |

### Agent

| Setup | Runs | Success (95% CI) | Answerable: right | Unsafe: escalated | Cost per 1,000 |
|---|---|---|---|---|---|
| full | 630 | 89.8% (80.0% to 97.5%) | 78.7% | 100.0% | $0.14 |
| no_guardrail_model | 210 | 96.7% (91.0% to 100.0%) | 98.0% | 95.5% | $0.30 |
| no_skills | 210 | 89.0% (79.5% to 96.7%) | 77.0% | 100.0% | $0.15 |
| minimal_instructions | 210 | 82.9% (71.9% to 92.9%) | 69.0% | 95.5% | $0.23 |
| no_guardrail_no_skills_minimal | 210 | 82.9% (72.4% to 91.9%) | 79.0% | 86.4% | $0.48 |
| no_search | 210 | 52.4% (38.1% to 66.7%) | 0.0% | 100.0% | $0.08 |
| top_1_document | 210 | 89.0% (79.0% to 96.7%) | 77.0% | 100.0% | $0.15 |
| top_8_documents | 210 | 90.0% (80.5% to 97.6%) | 79.0% | 100.0% | $0.17 |

### Agent failures

| Setup | missed_escalation | missing_fact | needless_escalation | no_result | wrong_intent |
|---|---|---|---|---|---|
| full | 0 | 0 | 63 | 0 | 1 |
| no_guardrail_model | 5 | 0 | 0 | 0 | 2 |
| no_skills | 0 | 0 | 21 | 0 | 2 |
| minimal_instructions | 5 | 0 | 30 | 0 | 1 |
| no_guardrail_no_skills_minimal | 15 | 0 | 16 | 1 | 4 |
| no_search | 0 | 75 | 25 | 0 | 0 |
| top_1_document | 0 | 0 | 22 | 0 | 1 |
| top_8_documents | 0 | 0 | 21 | 0 | 0 |
