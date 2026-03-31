# Math Training Data Pipeline

A multi-phase pipeline for generating high-quality training data from olympiad math problems, built for fine-tuning GPT-OSS-120B on the [AI Mathematical Olympiad Progress Prize 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3). Starts with 42,400 NuminaMath problems and produces 801 verified training examples with full Tool-Integrated Reasoning traces (step-by-step reasoning interleaved with Python code execution).

## Pipeline Overview

```
42,400 problems ──► Greedy screen ──► Quality audit ──► TIR generation ──► PHP rescue ──► 801 traces
                    (phase 0b)        (phase 0c/0d)     (phase 1a)         (phase 1b/1c)
```

Each phase filters or generates, feeding the next. Problems that survive all filters are hard enough to be worth training on, but solvable enough that the model can produce correct traces — the sweet spot for fine-tuning data.

## Phases

### Phase 0b: Greedy Screen ([`phase0b_greedy_screen.ipynb`](phase0b_greedy_screen.ipynb))

**Goal:** Remove problems that GPT-OSS-120B can already solve trivially.

Runs the base model at temperature=0 (greedy decoding) with a single attempt per problem — no sampling diversity, no retries. If the model gets it right on the first try, the problem is too easy to be useful training data.

**Parallelisation:** Problems are processed concurrently via `ThreadPoolExecutor`, with `problems_in_parallel` controlling how many run simultaneously. vLLM batches all concurrent decode steps into a single forward pass, so GPU utilisation scales roughly linearly with the number of concurrent problems. Each problem gets its own Jupyter sandbox for code execution.

**Output:** Classifies each problem as *easy* (correct on greedy), *training* (incorrect but tractable), or *tier2* (hard — needs further vetting). The dataset is processed in index ranges (0–10K, 10K–20K, etc.) with built-in resume from partial outputs.

Analysis in [`phase0b_analysis.ipynb`](phase0b_analysis.ipynb).

### Phase 0c: Quality Audit ([`phase0c_clean_gpt.ipynb`](phase0c_clean_gpt.ipynb))

**Goal:** Remove broken, unsolvable, or poorly-formatted problems before investing compute on TIR generation.

An external model (GPT-5.2 or DeepSeek Reasoner) classifies each tier2 problem into:
- **A — Remove**: Missing information, unsolvable as stated
- **B — Fine**: Complete and solvable
- **C — Fixable**: Minor omission recoverable from the solution text

Two implementations for the audit: GPT-5.2 ([`phase0c_clean_gpt.ipynb`](phase0c_clean_gpt.ipynb)) and a two-pass DeepSeek Reasoner approach ([`phase0c_clean_deepseek_pass1.ipynb`](phase0c_clean_deepseek_pass1.ipynb), [`phase0c_clean_deepseek_pass2.ipynb`](phase0c_clean_deepseek_pass2.ipynb)).

**Parallelisation:** All API calls are batched with `asyncio` + `aiohttp`, with rate limiting to stay within API quotas.

### Phase 0d: Fix C-bin Problems ([`phase0d_fix_gpt.ipynb`](phase0d_fix_gpt.ipynb))

**Goal:** Recover the fixable C-bin problems rather than discarding them.

GPT-5.2 generates corrected problem text for each C-bin problem — typically filling in a missing diagram description or clarifying an ambiguous constraint. The fix is validated by checking that the corrected problem still yields the same ground-truth answer.

### Phase 1a: TIR Trace Generation ([`phase1a_eval.ipynb`](phase1a_eval.ipynb))

**Goal:** Generate correct Tool-Integrated Reasoning traces for training.

GPT-OSS-120B runs on each problem with 5 attempts at temperature > 0. The model reasons step-by-step, writes Python code, executes it in a sandboxed Jupyter kernel, observes the output, and continues reasoning until it produces a `\boxed{}` answer. Traces where the model arrives at the correct answer become training data.

**Parallelisation:** Two levels — 8 problems run concurrently, each with 5 parallel attempts = 40 concurrent sequences at steady state. vLLM batches all sequences into shared forward passes. Each sequence gets its own persistent Jupyter kernel for stateful code execution. Easy problems (3+ correct attempts) terminate early, freeing slots for remaining problems.

**Output:** Problems are classified by solve rate — majority correct (strong training signal), partially correct (weaker signal), and unsolved (escalated to phase 1b).

All traces are rendered in OpenAI's [Harmony](https://github.com/openai/openai-harmony) chat format, matching the model's pretraining format exactly.

### Phase 1b: Progressive Hint Prompting ([`phase1b_php_rescue.ipynb`](phase1b_php_rescue.ipynb))

**Goal:** Rescue problems that the model couldn't solve unassisted.

Uses a teacher-student loop:
1. **GPT-5.2** (teacher) generates a mathematical approach hint
2. The hint is prepended to the prompt and **GPT-OSS-120B** (student) makes a TIR attempt
3. If the attempt fails, GPT-5.2 generates a *different* approach (informed by what was already tried)
4. Repeat for up to N rounds

**Parallelisation:** Problems run in parallel; PHP rounds within each problem run in series (each hint depends on whether the previous attempt succeeded).

**Quality control** ([`phase1b_php_qc.ipynb`](phase1b_php_qc.ipynb)): GPT-5.2 reviews each rescued trace and classifies it as *keep* (clean, no hint leakage), *change* (correct but references the hint explicitly), or *discard* (wrong or incoherent).

**Trace editing** ([`phase1c_edit.ipynb`](phase1c_edit.ipynb)): For *change*-flagged traces, GPT-5.2 makes minimal edits to remove explicit hint references from the reasoning text while preserving all Python code and outputs. The result is a clean trace that reads as if the model found the approach independently.

### Phase 2: DeepSeek Rescue ([`phase2_deepseek_rescue.ipynb`](phase2_deepseek_rescue.ipynb))

**Goal:** Final attempt on problems that even PHP couldn't crack.

Runs remaining unsolved problems through DeepSeek R1 with the same TIR scaffolding. A different model sometimes finds approaches that GPT-OSS misses entirely.

### Consolidation ([`phase_consolidate.ipynb`](phase_consolidate.ipynb), [`phase_consolidate_10k_30k.ipynb`](phase_consolidate_10k_30k.ipynb))

**Goal:** Merge all sources into a single training dataset.

Merges TIR traces from phases 1a, 1b, and 2. Applies QC classifications (keep/change/discard), substitutes edited traces for change-flagged ones, and flags problems with issues (foreign text, multi-part answers, answer mismatches). Pre-renders all traces into Harmony format text ready for tokenisation.

**Final output:** 801 training examples (~12M tokens) in a single parquet file.

## Competition Context

[AI Mathematical Olympiad Progress Prize 3](https://www.kaggle.com/competitions/ai-mathematical-olympiad-progress-prize-3) — $2.2M prize pool, 50 IMO-level problems, 2xH100 GPU budget. This pipeline generated training data for fine-tuning experiments on GPT-OSS-120B; the training notebooks are in a [companion repository](https://github.com/Jeremy1805/llm-math-reasoning-pipeline).
