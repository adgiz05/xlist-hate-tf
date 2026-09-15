#!/usr/bin/env python3
"""Emit the commands for the prompting-strategy ablation, one per line.

Prints shell commands to stdout instead of running them, so the sweep can be fed
to whatever queue runner is at hand. Each line is self-contained and idempotent:
it writes to its own output directory and can be retried or reordered freely.

The ablation isolates one factor at a time:

    zero_shot     no exemplars                          (the prompt the paper described)
    few_shot      10 exemplars, bare answers            (effect of the examples)
    few_shot_cot  10 exemplars with rationales          (effect of the demonstrated
                                                         reasoning; this is the
                                                         published baseline and is
                                                         *not* re-generated)
    policy        few_shot_cot + Common-Core in prose   (effect of handing the model
                                                         the decision criterion)

Per-model runtime settings are copied from the ``args.yaml`` of the published
runs, so each model is served exactly as it was when the baseline was produced.

    uv run experiments/direct/prompting_ablation_commands.py > jobs.txt
    uv run experiments/direct/prompting_ablation_commands.py --skip_existing
"""
import os
import sys
import argparse

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.paths import (
    DATA_ROOT, PROMPTS_ROOT, PUBLISHED_CONDITION,
    prompt_ablation_dir, prompt_ablation_predictions,
)

PROMPTS_DIR = os.path.join(PROMPTS_ROOT, "baselines")
FEW_SHOT_PATH = os.path.join(PROMPTS_DIR, "few_shot.yml")

DATASETS = ["ethos", "hatecheck", "hatexplain", "measuring_hate_speech", "stormfront"]

# Conditions to generate, as (prompt file, extra flags). `few_shot_cot` is absent
# on purpose: it is the published run and is read from its existing location.
CONDITIONS = {
    # Zero-shot deliberately reuses prompt.yml, so it differs from the few-shot
    # conditions in exactly one thing: the absence of exemplars. A variant with a
    # more emphatic format instruction was tried and was strictly worse (it spells
    # both tags out in full, and the smaller models copy fragments of them), so the
    # original pipe-form wording is kept for every condition.
    "zero_shot": (os.path.join(PROMPTS_DIR, "prompt.yml"),
                  "--few_shot false"),
    "few_shot": (os.path.join(PROMPTS_DIR, "prompt.yml"),
                 "--few_shot true --few_shot_rationale false"),
    "policy": (os.path.join(PROMPTS_DIR, "prompt_policy.yml"),
               "--few_shot true --few_shot_rationale true"),
}

# Serving settings, verbatim from the published runs' args.yaml.
MODELS = [
    {"name": "llama3-1b", "id": "meta-llama/Llama-3.2-1B-Instruct",
     "gpu_mem": 0.8, "max_model_len": 4096},
    {"name": "llama3-3b", "id": "meta-llama/Llama-3.2-3B-Instruct",
     "gpu_mem": 0.8, "max_model_len": 4096},
    {"name": "gemma3-4b", "id": "google/gemma-3-4b-it",
     "gpu_mem": 0.8, "max_model_len": 4096},
    {"name": "mistral-7b", "id": "mistralai/Mistral-7B-Instruct-v0.3",
     "gpu_mem": 0.8, "max_model_len": 4096},
    {"name": "llama3-8b", "id": "lurker18/Llama_3.1_8B_Instruct_AWQ_4bit",
     "gpu_mem": 0.8, "max_model_len": 4096},
    {"name": "gemma3-12b", "id": "gaunernst/gemma-3-12b-it-int4-awq",
     "gpu_mem": 0.8, "max_model_len": 4096},
    {"name": "mistral-24b", "id": "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ",
     "gpu_mem": 0.8, "max_model_len": 4096, "quantization": "awq_marlin"},
    {"name": "gemma3-27b", "id": "gaunernst/gemma-3-27b-it-int4-awq",
     "gpu_mem": 0.95, "max_model_len": 3072},
]

TEMPLATE = (
    "VLLM_LOGGING_LEVEL=WARNING CUDA_DEVICE_ORDER=PCI_BUS_ID "
    "{uv} run scripts/direct/direct_prompt_eval.py"
    " --data_path {data_path}"
    " --prompts_path {prompts_path}"
    " --few_shot_path {few_shot_path}"
    " --output_path {output_path}"
    " --model_name {model_id}"
    " --dtype bfloat16"
    " --gpu_memory_utilization {gpu_mem}"
    " --max_model_len {max_model_len}"
    " --enforce_eager True"
    " --temperature 1.0 --top_p 1.0 --max_tokens 512 --seed {seed}"
    " --batch_size {batch_size}"
    "{extra}{quant}"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", default=",".join(CONDITIONS),
                        help="Comma-separated conditions to emit.")
    parser.add_argument("--models", default=",".join(m["name"] for m in MODELS),
                        help="Comma-separated models to emit.")
    parser.add_argument("--datasets", default=",".join(DATASETS),
                        help="Comma-separated benchmarks to emit.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Sampling seed. Decoding uses temperature 1.0, so this "
                             "is what makes a run reproducible.")
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--uv", default=os.environ.get("UV_PATH", "~/.local/bin/uv"))
    parser.add_argument("--skip_existing", action="store_true",
                        help="Omit commands whose predictions.csv already exists.")
    args = parser.parse_args()

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        if PUBLISHED_CONDITION in unknown:
            parser.error(f"'{PUBLISHED_CONDITION}' is the published baseline and is not "
                         f"regenerated; it is read from its existing location.")
        parser.error(f"Unknown conditions: {unknown}. Available: {list(CONDITIONS)}")

    wanted_models = [m.strip() for m in args.models.split(",") if m.strip()]
    models = [m for m in MODELS if m["name"] in wanted_models]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]

    emitted = skipped = 0
    for condition in conditions:
        prompts_path, extra = CONDITIONS[condition]
        for model in models:
            for dataset in datasets:
                if args.skip_existing and os.path.isfile(
                        prompt_ablation_predictions(condition, model["name"], dataset)):
                    skipped += 1
                    continue
                print(TEMPLATE.format(
                    uv=args.uv,
                    data_path=os.path.join(DATA_ROOT, dataset),
                    prompts_path=prompts_path,
                    few_shot_path=FEW_SHOT_PATH,
                    output_path=prompt_ablation_dir(condition, model["name"], dataset),
                    model_id=model["id"],
                    gpu_mem=model["gpu_mem"],
                    max_model_len=model["max_model_len"],
                    seed=args.seed,
                    batch_size=args.batch_size,
                    extra=f" {extra}" if extra else "",
                    quant=(f" --quantization {model['quantization']}"
                           if model.get("quantization") else ""),
                ))
                emitted += 1

    print(f"# {emitted} commands emitted, {skipped} skipped as already done",
          file=sys.stderr)


if __name__ == "__main__":
    main()
