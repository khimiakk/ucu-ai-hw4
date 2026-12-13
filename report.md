---
title: Homework 4 - Verified Reasoning for Ukrainian School Mathematics
author: Victoria Khimiak
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Introduction

I wanted to see how far I could improve a small language model on Ukrainian school mathematics without using a larger model at inference time. I started with Gemma-3-4B-it and MamayLM, its Ukrainian-adapted version. My final solution uses two fine-tuned Gemma adapters and reaches **302/306 (98.69%) on validation and 98.435% on the private leaderboard**.

## Method

Before testing any prompts, I split the 1,526 labeled problems into 1,220 training and 306 validation examples, stratified by skill (seed 42). This gave me the same 29 skills in both sets. I kept this split throughout the project. I evaluated exact -match accuracy because the competition treats a fraction and its equivalent decimal as different answers. I used only the training partition for retrieval examples and teacher supervision, and validation results to choose my methods.

I first tested zero-shot, concise chain-of-thought (CoT), and retrieval-based few-shot CoT on both models. For Gemma, I also tried a longer CoT prompt and Program-of-Thought. In the latter, the model writes a mathematical expression and specifies the answer format. My Python executor evaluates the expression with exact rational arithmetic; it does not solve the word problem itself.

For fine-tuning, I used Qwen3-4B as a teacher, never to answer test problems. I checked the generated reasoning traces against the training answers and accepted 1,173 of them. For the other 47 problems, I kept only the original answers as supervision. I trained Gemma on these 1,220 examples for three epochs using QLoRA (4-bit NF4, FP32 computation, rank 32). Later, I continued training this adapter for one epoch on 1,132 teacher-generated expressions that executed to the correct training answers. Both stages used a T4 GPU and an effective batch size of 16.

## Results

MamayLM performed slightly better in my zero-shot experiment (66.67% against 64.38%), but Gemma responded better to the prompts I tested. An early mistake was my answer parser: verbose CoT initially scored 39.54%, although many outputs contained the right answer. Fixing the parser raised the score to 85.95% without generating new responses. Shorter CoT was faster but less accurate. Retrieval helped Gemma, while MamayLM's score dropped to 52.29%. Both zero-shot models missed all 11 fraction-reduction problems, and Gemma missed all 12 order-of-operations problems.

Fine-tuning made a much larger difference than my earlier prompt changes. The reasoning adapter reached 92.81%, compared with 71.24% for the quantized base and 85.95% for my best original prompt. All validation answers were parsed, but 18 numerical and four formatting errors remained. Adding retrieved examples raised accuracy to 95.10%, and combining complementary predictions reached 96.73%. The separate verifier did not improve on majority voting. I also tried making the reasoning adapter generate executable expressions, but none of the 29 smoke-test outputs executed successfully. This motivated the second distillation stage. The resulting computational adapter scored 97.06% alone and 98.04% with the reasoning adapter as fallback.

### Final model and how to run it

I kept both Gemma adapters. When their original predictions agree, I accept the answer. Otherwise, I generate two additional computational views using retrieved worked examples. I prefer agreement between computational predictions, then a computational answer supported by the reasoning model, and finally use a fixed fallback order. On validation, the selective policy matched full consensus (302/306), with an estimated deployment cost of two extra views on only 22 problems. On test, I applied them to 270 of the 3,561 problems and changed seven answers compared with S05.

I published both the [reasoning adapter](https://huggingface.co/vikhimiak/gemma-3-4b-ukrainian-math-reasoning) and the [computational adapter](https://huggingface.co/vikhimiak/gemma-3-4b-ukrainian-math-tool) on Hugging Face. The final export is in Notebook 14. Appendix C gives the run order and setup. Notebook 14 reproduces the final selection stage using the original inference artifacts from Notebooks 10–13, packaged by the export script. I kept these artifacts privately and retained the published adapters and the code that produced them.

## Conclusion

The most useful change was teaching the model to produce verified expressions, then spending additional inference only on disagreements. Repeatedly selecting methods on the same validation split may make its score optimistic, so I also report the private leaderboard result. My two final submissions were `S05_direct_tool_be3b223ea6451781.csv` and `S06_E15_selective_consensus.csv`.

---

## Appendix A — Experimental results

I used the same 306 validation problems for all the comparisons below. A dash means I did not evaluate that strategy for that model.

| Prompting strategy | Gemma | MamayLM |
|---|---:|---:|
| Zero-shot (E01/E02) | 197/306 · 64.38% | 204/306 · 66.67% |
| Verbose CoT, original parser (E03) | 121/306 · 39.54% | — |
| Verbose CoT, revised parser (E03) | 263/306 · 85.95% | — |
| Concise CoT (E03B/E04) | 247/306 · 80.72% | 209/306 · 68.30% |
| Retrieval few-shot CoT (E05/E06) | 255/306 · 83.33% | 160/306 · 52.29% |
| Program-of-Thought (E07) | 259/306 · 84.64% | — |

![Validation accuracy across the principal Gemma experiments](images/hw4_validation_progress.png)

| Training and inference experiment | Correct / 306 | Accuracy |
|---|---:|---:|
| E09A — Quantized base | 218 | 71.24% |
| E09B — Reasoning QLoRA | 284 | 92.81% |
| E09C — Batched QLoRA | 284 | 92.81% |
| E10A — Reasoning adapter + retrieval | 291 | 95.10% |
| E11 — Complementary majority voting | 296 | 96.73% |
| E14 — Computational adapter alone | 297 | 97.06% |
| E14 — Computational + reasoning fallback (S05 policy) | 300 | 98.04% |
| E14 — Two-tool agreement | 301 | 98.37% |
| E15 — Worked-example priority | 301 | 98.37% |
| E15 — Full consensus | 302 | 98.69% |
| **E15 — Selective consensus (S06 policy)** | **302** | **98.69%** |

### Unsuccessful attempts

| Experiment | Outcome / reason not selected |
|---|---|
| E03 original parser | Formatting obscured valid answers; re-evaluated unchanged outputs with parser v2. |
| E06 MamayLM retrieval | 160/306, below its zero-shot baseline. |
| E10C reasoning adapter as a tool | 0/29 executable in smoke test; stopped before full inference. |
| E11 tool-first policy | 279/306; worse than majority voting (296/306). |
| E12 adaptive verification | Best new verifier policy 295/306; no improvement over 296/306. |

Detailed results for these experiments are in [`results/experiment_summary.csv`](results/experiment_summary.csv).

### Training setup

| Setting | E09 reasoning | E14 computation |
|---|---:|---:|
| Training examples | 1,220 | 1,132 |
| Accepted teacher traces | 1,173 (96.15%) | 1,132 (92.79%) |
| Skills covered by accepted traces | 29 | 28 |
| Initialization | Gemma-3-4B-it | E09 adapter |
| Quantization / compute | NF4 double / FP32 | NF4 double / FP32 |
| LoRA rank / alpha | 32 / 64 | 32 / 64 |
| Learning rate | 2e-4 | 1e-4 |
| Epochs / optimizer steps | 3 / 231 | 1 / 71 |
| Effective batch size | 16 | 16 |
| Max sequence length | 1,024 | 1,024 |

![Training loss by epoch for reasoning QLoRA](images/hw4_training_loss.png)

## Appendix B — Skill and leaderboard analysis

![Per-skill exact-match accuracy for the two zero-shot models, revised Gemma CoT and reasoning QLoRA](images/hw4_skill_accuracy.png)

There are only 3–12 validation problems per skill, so I would not draw strong conclusions from a single skill score. Even after E09, rounding and divisibility tests were still difficult (7/12 each), as was decimal scaling (8/12). The corresponding `results/` directories contain the full skill and error tables.

| Error type | Gemma zero-shot | MamayLM zero-shot | Gemma verbose CoT (v2) | Gemma QLoRA |
|---|---:|---:|---:|---:|
| Incorrect numerical answer | 103 | 93 | 16 | 18 |
| Format mismatch | 4 | 4 | 3 | 4 |
| Extraction / normalization failure | 2 | 5 | 24 | 0 |
| Total incorrect | 109 | 102 | 43 | 22 |

### Competition results

| Submission | Public | Private |
|---|---:|---:|
| S01 — MamayLM zero-shot | 69.662% | 67.990% |
| S02 — Gemma concise CoT | 84.269% | 84.917% |
| S03 — Reasoning retrieval | 94.756% | 95.026% |
| S05 — Computational fallback | 97.940% | 98.315% |
| **S06 — Selective consensus** | **98.127%** | **98.435%** |

![Private leaderboard scores for the five submitted files](images/hw4_leaderboard.png)

I saved each submission with exactly `id,answer` columns and all 3,561 unique IDs in sample-submission order. The final export checks canonical formatting and uses `0` if no answer is available. Public scores use 1,068 examples; private scores use 2,493. I do not directly compare my score with the competition’s Qwen3 reference because it was evaluated on a separate sample of 203 problems.

## Appendix C — Run instructions and artifacts

| Prerequisite | Instructions |
|---|---|
| Competition data | Obtain `train.csv`, `test.csv`, `sample_submission.csv` through Kaggle. |
| Local setup | Clone the repository; run `pip install -r requirements.txt` and `python -m unittest discover -s tests -v` from its root (47 local tests passed). |
| GPU setup | Select T4, enable Internet access, provide `HF_TOKEN` with access to Gemma. |
| GPU dependencies | Transformers 5.20.2, PEFT 0.21.2, Accelerate 1.15.0, Hugging Face Hub 1.33.0, bitsandbytes 0.50.2 for QLoRA. Use the notebook setup cells. |
| Original environments | Kaggle: PyTorch 2.11.0+cu130; later Colab: 2.14.1+cu130. T4 has no native BF16. |

| Notebook / script | Run order and required inputs |
|---|---|
| 00–01 | Verify environment and data; reconstruct the committed `configs/validation_split.json` split. |
| 02–07 | Reproduce baseline, prompting and tool experiments; Notebook 05 generates historical S02. |
| 08–09 | Generate train-only teacher traces and train/evaluate reasoning adapter; preserve private trace and adapter artifacts. |
| 10–11 | Run fine-tuned retrieval on validation and test; preserve E10A and S03 checkpoints. |
| 12–13 | Generate complementary validation candidates, train the computational adapter, then enable the test stage to generate S05 using the historical Drive layout. Preserve the E14 adapter, traces and generation shards. |
| `scripts/export_e15_inputs.py` | Run the command below on the completed historical artifact directory to package the E15 inputs. |
| 14 | Attach the original competition dataset and `E15_kaggle_inputs.zip` (or its extracted manifest directory) to Kaggle. Run validation first, then execute the test-enable cell (`RUN_TEST = True`) to export S06. The optional E15 resume archive restores previously generated views. |
| 15 | Historical publication evidence; not required for inference. Leave `PUBLISH = False`. |

```bash
python scripts/export_e15_inputs.py --root /path/to/UCU_AI_HW4
```

| Historical artifact / setting | Details |
|---|---|
| `E15_kaggle_inputs.zip` | Created by the exporter from the original E14 adapter, verified traces, validation/test generation shards, E10A and S03 checkpoints, E14 validation candidates and S05 CSV. The exporter checks historical hashes; Notebook 14 checks the archive manifest. |
| Runtime paths | Notebooks 10–13 use the Drive directory `UCU_AI_HW4`; earlier notebooks use Kaggle. Restore private backups into the paths expected by the notebooks when migrating. |
| Published adapters | Load with PEFT on Gemma base revision `093f9f388b31de276ce2de164bdc2081324b9767`. |
| E15 generation | Greedy, batch 4, maximum 192 new tokens per additional view. Output: `S06_E15_selective_consensus.csv`. |
| Training demonstrations | `gemma_sft_training.jsonl` from E08 is used upstream for reasoning fine-tuning/retrieval. The E14 trace file `training_traces_77b205ac16b7c502.json` is included in the verified E15 input archive. |
| Reproducing the historical run | Restore the original private E08–E14 artifacts where needed, and use the exporter to build the exact input archive. The original artifacts are retained for authorized reproduction during defense. |
| Fresh runs | The notebooks document training and inference from the competition data. Fresh teacher sampling or GPU runs can produce different outputs; the historical hash and result checks in the exporter and Notebook 14 are specific to my original run. A fresh public clone without the private inputs cannot execute Notebook 14 as-is, and I did not verify a clean end-to-end rerun. |

### Sources

- Data and task: UCU AI 2026 Homework 4 (Kmit Math 5, CC BY 4.0).
- Models: [Gemma-3-4B-it](https://huggingface.co/google/gemma-3-4b-it), [MamayLM](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0), [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B).
- Methods: [Chain-of-Thought (Wei et al.)](https://arxiv.org/abs/2201.11903), [Program of Thoughts (Chen et al.)](https://arxiv.org/abs/2211.12588), [LoRA (Hu et al.)](https://arxiv.org/abs/2106.09685), [QLoRA (Dettmers et al.)](https://arxiv.org/abs/2305.14314).
- Libraries: [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes), [rank-bm25](https://github.com/dorianbrown/rank_bm25).
