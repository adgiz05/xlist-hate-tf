#!/usr/bin/env python3
"""Emit the commands for the cross-lingual evaluation, one per line.

Runs every approach in the paper, unchanged, over the eleven Multilingual
HateCheck samples built by ``scripts/misc/build_mhc_samples.py``. Nothing is
adapted to the target language: no translated prompts, no retraining, no
per-language thresholds. The quantity being measured is how far each approach
carries to a language it was not built for, so adapting any part of it would
measure something else.

English is regenerated on its own 500-case sample rather than reused from the
published HateCheck run. Decoding uses temperature 1.0, so a reused run would
differ anyway, and the point of the comparison is that every language is treated
identically. The English row here is therefore a subsample under the same
protocol, not the HateCheck row of the main table.

Serving settings per model are read from the ``args.yaml`` of the published
runs, so each model is loaded exactly as it was when the reported results were
produced; they were chosen to fit each checkpoint in 24GB and should not be
changed casually. The one exception is listed in ``SETUP_OVERRIDES``, with the
reason, because the published value cannot start on this hardware at all.

The commands pass several datasets per invocation (``--data_paths``), which
amortises one model load over all eleven languages. One load per (model, phase)
instead of one per (model, language) is the difference between roughly one hour
of engine startup and eleven.

    uv run experiments/crosslingual/crosslingual_commands.py > jobs.txt
    uv run experiments/crosslingual/crosslingual_commands.py --skip_existing

The emitted lines set no CUDA_VISIBLE_DEVICES: the scheduler assigns the GPU.
"""
import os
import sys
import glob
import yaml
import argparse

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from src.utils.paths import (
    DATA_ROOT, PROMPTS_ROOT, RESULTS_ROOT, ARTIFACTS_ROOT, DEFAULT_SEED,
    PROMPT_ABLATION_CONDITIONS, PUBLISHED_CONDITION,
    checklist_version_key, prompt_ablation_dir, prompt_ablation_predictions,
    supervised_run_dir, supervised_test_dir,
)

VERSION = "v2"
CHECKLIST_PROMPTS = PROMPTS_ROOT
DIRECT_PROMPTS = os.path.join(PROMPTS_ROOT, "baselines")

LANGUAGES = ["english", "arabic", "dutch", "french", "german", "hindi",
             "italian", "mandarin", "polish", "portuguese", "spanish"]

# The eight checklist models, in the size order of the paper.
MODELS = ["llama3-1b", "llama3-3b", "gemma3-4b", "mistral-7b",
          "llama3-8b", "gemma3-12b", "mistral-24b", "gemma3-27b"]

# Base checkpoints of the supervised classifiers, keyed by model name. Needed
# because the adapter directory does not record the base model to load.
SUPERVISED_BASE = {
    "llama3-1b": "meta-llama/Llama-3.2-1B",
    "llama3-3b": "meta-llama/Llama-3.2-3B",
    "gemma3-4b": "google/gemma-3-4b-pt",
    "mistral-7b": "mistralai/Mistral-7B-v0.3",
    "llama3-8b": "meta-llama/Llama-3.1-8B",
    "gemma3-12b": "google/gemma-3-12b-pt",
    "mistral-24b": "mistralai/Mistral-Small-24B-Base-2501",
    "gemma3-27b": "google/gemma-3-27b-pt",
}
SUPERVISED_MAX_LENGTH = {"gemma3-27b": 256}
TRAIN_DATASETS = ["measuring_hate_speech", "hatexplain", "stormfront"]

# Prompt file per condition. `few_shot_rationale` and `few_shot` are the flags
# that distinguish them; see the prompting ablation for the rationale.
CONDITION_FLAGS = {
    "zero_shot": ("prompt.yml", " --few_shot False"),
    "few_shot": ("prompt.yml", " --few_shot True --few_shot_rationale False"),
    "few_shot_cot": ("prompt.yml", " --few_shot True --few_shot_rationale True"),
    "policy": ("prompt_policy.yml", " --few_shot True --few_shot_rationale True"),
}

# Setup fields to carry over from a published args.yaml, with the flag name.
SETUP_FIELDS = ["dtype", "quantization", "gpu_memory_utilization",
                "max_model_len", "enforce_eager", "tensor_parallel_size"]

# Deviations from the published serving settings, per model, with the reason.
# Everything not listed here is used exactly as the reported runs used it.
SETUP_OVERRIDES = {
    # The published runs were served on an RTX 4500 Ada, where 0.99 of the
    # device fits. On a 3090 the same fraction asks for 23.45 GiB of the 23.40
    # that remain free once the CUDA context exists, so the engine refuses to
    # start -- deterministically, on an otherwise idle GPU. This only changes
    # how much VRAM vLLM reserves for weights plus KV cache, not the model, the
    # quantization, the context length or the sampling; the int4-awq weights are
    # about 15GB, so 0.95 still leaves ample cache for a 3072-token context.
    "gemma3-27b": {"gpu_memory_utilization": 0.95},
}


def published_checklist_args(model: str) -> dict:
    """Serving settings of the published checklist run for one model."""
    pattern = os.path.join(ARTIFACTS_ROOT, "checklist",
                           checklist_version_key(VERSION, model), "*", "args.yaml")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No published args.yaml for {model}; cannot reproduce its serving "
            f"configuration (looked for {pattern})")
    with open(matches[0]) as f:
        return yaml.safe_load(f)


def setup_flags(args: dict, model: str) -> str:
    overrides = SETUP_OVERRIDES.get(model, {})
    out = ""
    for field in SETUP_FIELDS:
        value = overrides.get(field, args.get(field))
        if value is None:
            continue
        out += f" --{field} {value}"
    return out


def data_paths(languages) -> str:
    return " ".join(os.path.join(DATA_ROOT, f"mhc_{l}") for l in languages)


def checklist_commands(models, languages, uv, seed, skip_existing):
    """One invocation per model, covering every language."""
    lines = []
    for model in models:
        published = published_checklist_args(model)
        root = os.path.join(ARTIFACTS_ROOT, "checklist",
                            checklist_version_key(VERSION, model))
        todo = [l for l in languages
                if not (skip_existing and os.path.isfile(
                    os.path.join(root, f"mhc_{l}", "test", "answers.csv")))]
        if not todo:
            continue
        lines.append(
            f"VLLM_LOGGING_LEVEL=WARNING CUDA_DEVICE_ORDER=PCI_BUS_ID "
            f"{uv} run "
            f"scripts/checklist/generate_checklist.py"
            f" --data_paths {data_paths(todo)}"
            f" --output_root {root}"
            f" --checklist_path {os.path.join(CHECKLIST_PROMPTS, 'checklist')}"
            f" --prompts_path {os.path.join(CHECKLIST_PROMPTS, 'checklist_prompt.yml')}"
            f" --model_name {published['model_name']}"
            f"{setup_flags(published, model)}"
            f" --temperature {published.get('temperature', 1.0)}"
            f" --top_p {published.get('top_p', 1.0)}"
            f" --max_tokens {published.get('max_tokens', 512)}"
            f" --batch_size {published.get('batch_size', 2048)}"
            f" --seed {seed}")
    return lines


def prompting_commands(models, languages, conditions, uv, seed, skip_existing):
    """One invocation per (model, prompting condition), covering every language."""
    lines = []
    for model in models:
        published = published_checklist_args(model)
        for condition in conditions:
            prompt_file, flags = CONDITION_FLAGS[condition]
            todo = [l for l in languages
                    if not (skip_existing and os.path.isfile(
                        prompt_ablation_predictions(condition, model, f"mhc_{l}")))]
            if not todo:
                continue
            # `prompt_ablation_dir` names the directory of one dataset; the
            # parent is what the script appends dataset names to.
            root = os.path.dirname(prompt_ablation_dir(condition, model, f"mhc_{todo[0]}"))
            lines.append(
                f"VLLM_LOGGING_LEVEL=WARNING CUDA_DEVICE_ORDER=PCI_BUS_ID "
                f"{uv} run "
                f"scripts/direct/direct_prompt_eval.py"
                f" --data_paths {data_paths(todo)}"
                f" --output_root {root}"
                f" --prompts_path {os.path.join(DIRECT_PROMPTS, prompt_file)}"
                f" --few_shot_path {os.path.join(DIRECT_PROMPTS, 'few_shot.yml')}"
                f" --model_name {published['model_name']}"
                f"{setup_flags(published, model)}"
                f" --temperature 1.0 --top_p 1.0 --max_tokens 512"
                f" --batch_size 2048 --seed {seed}"
                f"{flags}")
    return lines


def supervised_commands(models, languages, uv, seed, skip_existing):
    """One invocation per adapter; `test_classifier.py` already takes a list."""
    lines = []
    for model in models:
        for trained_on in TRAIN_DATASETS:
            adapter = supervised_run_dir(model, trained_on, seed)
            if not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
                continue
            out = supervised_test_dir(model, trained_on, seed)
            todo = [l for l in languages
                    if not (skip_existing and os.path.isfile(
                        os.path.join(out, f"mhc_{l}", "predictions.csv")))]
            if not todo:
                continue
            max_length = SUPERVISED_MAX_LENGTH.get(model, 512)
            lines.append(
                f"CUDA_DEVICE_ORDER=PCI_BUS_ID WANDB_DISABLED=true "
                f"{uv} run "
                f"scripts/supervised/test_classifier.py"
                f" --model_path {SUPERVISED_BASE[model]}"
                f" --lora_adapter_path {adapter}"
                f" --data_paths {data_paths(todo)}"
                f" --output_path {out}/"
                f" --save_predictions true"
                f" --enable_qlora true"
                f" --max_length {max_length}")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phases", default="checklist,prompting,supervised",
                        help="Comma-separated subset of the three phases.")
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--languages", default=",".join(LANGUAGES))
    parser.add_argument("--conditions", default=",".join(PROMPT_ABLATION_CONDITIONS))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Sampling seed for generation, and the training seed "
                             "whose adapters are evaluated.")
    parser.add_argument("--uv", default=os.environ.get("UV_PATH", "~/.local/bin/uv"))
    parser.add_argument("--skip_existing", action="store_true",
                        help="Drop languages whose output already exists, and omit "
                             "an invocation entirely if none are left.")
    args = parser.parse_args()

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    languages = [l.strip() for l in args.languages.split(",") if l.strip()]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    missing = [l for l in languages
               if not os.path.isdir(os.path.join(DATA_ROOT, f"mhc_{l}"))]
    if missing:
        parser.error(f"No dataset for {missing}; run scripts/misc/build_mhc_samples.py")

    lines = []
    if "checklist" in phases:
        lines += checklist_commands(models, languages, args.uv, args.seed,
                                    args.skip_existing)
    if "prompting" in phases:
        lines += prompting_commands(models, languages, conditions, args.uv,
                                    args.seed, args.skip_existing)
    if "supervised" in phases:
        lines += supervised_commands(models, languages, args.uv, args.seed,
                                     args.skip_existing)

    for line in lines:
        print(line)
    print(f"# {len(lines)} command(s): "
          f"{len(languages)} languages x {len(models)} models, "
          f"phases={','.join(phases)}", file=sys.stderr)


if __name__ == "__main__":
    main()
