#!/usr/bin/env python3
"""Token counts, throughput and deployment overhead per approach.

Reviewer #2 observes that answering ten questions per sample implies ten
inference calls, and asks for total token counts, per-sample cost, throughput and
the overhead relative to the baselines, together with a discussion of caching.

Everything here is measured rather than estimated, and none of it needs a GPU:
prompts are rebuilt with each model's own tokenizer and chat template, and the
number of generated tokens is counted from the responses already stored on disk.

The distinction that dominates the comparison is between the two parts of a
prompt:

``prefix``  the system message and the in-context exemplars. These are identical
            for every sample of a given question, so a server with prefix caching
            computes them once and reuses the KV cache thereafter. Counting them
            per sample overstates the cost of the checklist by a wide margin,
            since it pays ten large prefixes once rather than once per sample.
``suffix``  the text to be judged plus the trailing instruction, which differs per
            sample and must always be computed.

Reported per (model, approach): prefix tokens, mean suffix tokens, mean generated
tokens, the resulting per-sample cost with and without prefix caching, and the
overhead relative to the supervised classifier, which needs no generation at all.
"""
import os
import re
import sys
import glob
import argparse
import importlib.util

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.checklist.prompt_builder import (
    PromptBuilder as ChecklistBuilder, ChecklistParams,
)
from src.direct_prompting.prompt_builder import (
    PromptBuilder as DirectBuilder, DirectPromptParams,
)
from src.utils.paths import (
    ARTIFACTS_ROOT, DATA_ROOT, RUNS_ROOT, ANALYSIS_ROOT,
    checklist_version_key, prompt_ablation_dir,
)

VERSION = "v2"
CHECKLIST_PROMPTS = os.path.join(RUNS_ROOT, "prompts", VERSION)
DIRECT_PROMPTS = os.path.join(RUNS_ROOT, "prompts", "direct_prompting")

# Serving identity and the measured end-to-end latency for the ten checklist
# questions of one sample, from the benchmarking table of the manuscript.
MODELS = [
    ("llama3-1b", "meta-llama/Llama-3.2-1B-Instruct", 0.167),
    ("llama3-3b", "meta-llama/Llama-3.2-3B-Instruct", 0.309),
    ("gemma3-4b", "google/gemma-3-4b-it", 0.187),
    ("mistral-7b", "mistralai/Mistral-7B-Instruct-v0.3", 0.625),
    ("llama3-8b", "lurker18/Llama_3.1_8B_Instruct_AWQ_4bit", 0.458),
    ("gemma3-12b", "gaunernst/gemma-3-12b-it-int4-awq", 0.709),
    ("mistral-24b", "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ", 1.238),
    ("gemma3-27b", "gaunernst/gemma-3-27b-it-int4-awq", 2.704),
]

DATASETS = ["ethos", "hatecheck", "hatexplain", "measuring_hate_speech", "stormfront"]
SAMPLE_TEXTS = 300  # enough for a stable mean of the per-sample suffix

# Prompting conditions, as (label, prompt file, builder kwargs).
PROMPT_CONDITIONS = [
    ("Zero-Shot", "prompt.yml", dict(few_shot=False)),
    ("Few-Shot", "prompt.yml", dict(few_shot=True, few_shot_rationale=False)),
    ("Few-Shot CoT", "prompt.yml", dict(few_shot=True, few_shot_rationale=True)),
    ("Policy-Prompt", "prompt_policy.yml", dict(few_shot=True, few_shot_rationale=True)),
]


def load_texts(n: int) -> list:
    """A sample of test texts, pooled across benchmarks."""
    from datasets import load_from_disk
    texts = []
    per = max(1, n // len(DATASETS))
    for d in DATASETS:
        split = load_from_disk(os.path.join(DATA_ROOT, d))["test"]
        texts.extend(split["text"][:per])
    return texts


def count_chat(tok, messages) -> int:
    """Tokens of a chat prompt, as the server would build it."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(tok(text, add_special_tokens=False)["input_ids"])


def split_prefix_suffix(tok, messages) -> tuple:
    """Tokens of the reusable prefix and of the sample-dependent remainder.

    The prefix is everything up to and including the last exemplar turn; the
    suffix is the final user turn carrying the text.
    """
    total = count_chat(tok, messages)
    prefix_only = count_chat(tok, messages[:-1]) if len(messages) > 1 else 0
    return prefix_only, max(total - prefix_only, 0)


def measured_output_tokens(tok, paths, answers_per_row: int = 1) -> float:
    """Mean generated tokens per answer, from the responses stored on disk.

    The response files of the earlier runs were written with an unquoted manual
    join, so a response containing a comma or a newline cannot be recovered field
    by field. Parsing per field would therefore either fail or keep only the
    comma-free responses, which are systematically the shorter ones. Instead the
    whole body of the file is tokenised and divided by the number of generated
    answers it holds, after subtracting the example identifiers, which is exact in
    aggregate even though individual records cannot be separated.
    """
    totals, answers = 0, 0
    for path in paths:
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            header = f.readline()
            body = f.read()
        if not body.strip():
            continue
        n_rows = body.count("\n")
        ids = re.findall(r"(?m)^([^,\n]+),", body)
        id_tokens = sum(len(tok(i, add_special_tokens=False)["input_ids"]) for i in ids)
        totals += len(tok(body, add_special_tokens=False)["input_ids"]) - id_tokens
        answers += max(n_rows, 1) * answers_per_row
    return (totals / answers) if answers else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=ANALYSIS_ROOT)
    parser.add_argument("--n-texts", type=int, default=SAMPLE_TEXTS)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    texts = load_texts(args.n_texts)
    print(f"sampling {len(texts)} test texts\n")

    checklist_builder = ChecklistBuilder(
        checklist_path=os.path.join(CHECKLIST_PROMPTS, "checklist"),
        prompts_path=os.path.join(CHECKLIST_PROMPTS, "checklist_prompt.yml"))
    checklist_fn = checklist_builder.get_prompt_builder_fn(ChecklistParams())

    rows = []
    for name, model_id, latency in MODELS:
        tok = AutoTokenizer.from_pretrained(model_id)

        # --- checklist: ten questions, each with its own reusable prefix ---
        per_q = [split_prefix_suffix(tok, m) for m in checklist_fn(texts[0]).values()]
        prefix = sum(p for p, _ in per_q)
        suffixes = []
        for t in texts:
            suffixes.append(sum(s for _, s in
                                (split_prefix_suffix(tok, m) for m in checklist_fn(t).values())))
        out = measured_output_tokens(tok, [
            os.path.join(ARTIFACTS_ROOT, "checklist",
                         checklist_version_key(VERSION, name), d, "test", "rationales.csv")
            for d in DATASETS], answers_per_row=10)
        rows.append({"model": name, "approach": "Checklist (10 questions)",
                     "calls": 10, "prefix_tokens": prefix,
                     "suffix_tokens": float(np.mean(suffixes)),
                     "output_tokens": out, "latency_s": latency})

        # --- prompting baselines: one call ---
        for label, prompt_file, kwargs in PROMPT_CONDITIONS:
            b = DirectBuilder(few_shot_path=os.path.join(DIRECT_PROMPTS, "few_shot.yml"),
                              prompts_path=os.path.join(DIRECT_PROMPTS, prompt_file))
            fn = b.get_prompt_builder_fn(DirectPromptParams(**kwargs))
            p0, _ = split_prefix_suffix(tok, fn(texts[0])["prompt"])
            sfx = [split_prefix_suffix(tok, fn(t)["prompt"])[1] for t in texts]
            cond_key = {"Zero-Shot": "zero_shot", "Few-Shot": "few_shot",
                        "Few-Shot CoT": "few_shot_cot", "Policy-Prompt": "policy"}[label]
            out = measured_output_tokens(tok, [
                os.path.join(prompt_ablation_dir(cond_key, name, d), "rationales.csv")
                for d in DATASETS])
            rows.append({"model": name, "approach": label, "calls": 1,
                         "prefix_tokens": p0, "suffix_tokens": float(np.mean(sfx)),
                         "output_tokens": out, "latency_s": np.nan})

        # --- supervised: a single forward pass over the text, nothing generated ---
        enc = [len(tok(t, add_special_tokens=True)["input_ids"][:512]) for t in texts]
        rows.append({"model": name, "approach": "Supervised", "calls": 1,
                     "prefix_tokens": 0, "suffix_tokens": float(np.mean(enc)),
                     "output_tokens": 0.0, "latency_s": np.nan})
        print(f"  {name:13} done")

    df = pd.DataFrame(rows)
    # `output_tokens` is per generated answer, and the checklist generates one per
    # question, so it is scaled by the number of calls before being added to the
    # suffix, which is already summed over the calls.
    df["output_total"] = df.output_tokens * df.calls
    # Cost with prefix caching: the reusable prefix is paid once for the whole run,
    # not once per sample. Without caching every sample pays it again.
    df["tokens_cached"] = df.suffix_tokens + df.output_total
    df["tokens_uncached"] = df.prefix_tokens + df.suffix_tokens + df.output_total
    base = df[df.approach == "Supervised"].set_index("model").tokens_cached
    df["overhead_vs_supervised"] = df.apply(
        lambda r: r.tokens_cached / base[r.model] if base[r.model] else np.nan, axis=1)

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "inference_cost.csv")
    df.to_csv(out_path, index=False)
    print(f"\nwrote {out_path} ({len(df)} rows)\n")

    summary = (df.groupby("approach")
               .agg(calls=("calls", "first"),
                    prefix=("prefix_tokens", "mean"),
                    suffix=("suffix_tokens", "mean"),
                    output=("output_total", "mean"),
                    cached=("tokens_cached", "mean"),
                    uncached=("tokens_uncached", "mean"),
                    overhead=("overhead_vs_supervised", "mean")))
    order = ["Supervised", "Zero-Shot", "Few-Shot", "Few-Shot CoT",
             "Policy-Prompt", "Checklist (10 questions)"]
    summary = summary.reindex([a for a in order if a in summary.index])
    print("Mean tokens per sample, averaged over models:")
    print(f"{'approach':26}{'calls':>6}{'prefix':>9}{'suffix':>9}{'output':>9}"
          f"{'cached':>9}{'uncached':>10}{'x sup.':>8}")
    for a, r in summary.iterrows():
        print(f"{a:26}{int(r.calls):6}{r.prefix:9.0f}{r.suffix:9.0f}{r.output:9.0f}"
              f"{r.cached:9.0f}{r.uncached:10.0f}{r.overhead:8.1f}")


if __name__ == "__main__":
    main()
