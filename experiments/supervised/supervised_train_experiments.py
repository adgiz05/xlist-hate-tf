"""Supervised training sweep for the R2 revision: extra seeds per model.

Same sweep as ``supervised_train_experiments.py``, but it defaults to the
replicate seeds (43, 44) instead of all reported seeds, since seed 42 is
already on disk from the first submission.  Per-model arguments are kept
verbatim from the original driver -- the batch sizes and sequence lengths were
tuned to fit each checkpoint on a single 24GB GPU, so changing them breaks the
run.

Intended usage (Ray places one job per GPU). The driver runs on the
``ray-env`` conda interpreter; each scheduled job shells out to ``uv run``,
which resolves the repo's own ``.venv`` regardless. Launch from the repo root,
since Ray workers inherit the driver's working directory:

    ~/miniconda3/envs/ray-env/bin/python \
        experiments/supervised/supervised_train_experiments.py --use_ray

Add ``--skip_existing`` to resume a partially finished sweep without
re-scheduling the runs that already produced an adapter.
"""
import os
import re
import sys
import argparse
import subprocess
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import RUNS_ROOT, DEFAULT_SEED, R2_SEEDS, supervised_run_dir

# Optional Ray import
try:
    import ray
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False

load_dotenv()
print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)

PROMPT_VERSION = "v2"
UV_PATH = os.environ.get("UV_PATH")

BATCH_SIZE = 32  # Effective batch size for all experiments
DEFAULT_ARGS = {
    "train_batch_size": 2, # Maximum batch size with the biggest models (24B)
    "val_batch_size": 32,
    "enable_qlora": "true", # Enable QLoRA by default (for >1B models)
    "max_length": 512, # Maximum sequence length
    "num_train_epochs": 5
}

# ------------------#
# COMMAND TEMPLATE  #
# ------------------#
SUPERVISED_TRAINING_COMMAND_TEMPLATE = """
VLLM_LOGGING_LEVEL=DEBUG CUDA_DEVICE_ORDER=PCI_BUS_ID WANDB_DISABLED=true \
        {GPUS} {UV_PATH} run scripts/supervised/train_classifier.py \
        --data_path "{store}/data/{dataset}" \
        --model_name "{model_id}" \
        --lora_r 8 \
        --output_dir "{output_dir}" \
        --num_train_epochs {num_train_epochs} \
        --per_device_train_batch_size {train_batch_size} \
        --per_device_eval_batch_size {val_batch_size} \
        --gradient_accumulation_steps {gradient_accumulation_steps} \
        --enable_qlora {enable_qlora} \
        --learning_rate 2e-5 \
        --weight_decay 0.01 \
        --warmup_ratio 0.1 \
        --logging_steps 50 \
        --do_eval true \
        --max_length {max_length} \
        --eval_strategy epoch \
        --save_strategy epoch \
        --load_best_model_at_end true \
        --metric_for_best_model f1 \
        --greater_is_better true \
        --early_stopping_patience 2 \
        --save_total_limit 1 \
        --seed {seed} \
        --resume_if_possible true
""".strip()


# ------------------#
# MODELS & DATASETS #
# ------------------#
# Per-model overrides are GPU-fit constraints, not tuning knobs. Keep verbatim.
MODELS = [
    # ENCODERS
    # {
    #     "model_id": "google-bert/bert-base-uncased",
    #     "model_name": "bert-base-uncased",
    #     "num_devices": 1,
    #     "train_batch_size": 32,
    #     "enable_qlora": "false"
    # },
    # {
    #     "model_id": "FacebookAI/roberta-base",
    #     "model_name": "roberta-base",
    #     "num_devices": 1,
    #     "train_batch_size": 32,
    #     "enable_qlora": "false"
    # },
    # {
    #     "model_id": "microsoft/deberta-v3-base",
    #     "model_name": "deberta-v3-base",
    #     "num_devices": 1,
    #     "train_batch_size": 32,
    #     "enable_qlora": "false",
    #     "num_train_epochs": 10
    # },
    # {
    #     "model_id": "answerdotai/ModernBERT-base",
    #     "model_name": "modernbert-base-test",
    #     "num_devices": 1,
    #     "train_batch_size": 32,
    #     "enable_qlora": "false"
    # },
    # MISTRAL
    {
        "model_id": "mistralai/Mistral-7B-v0.3",
        "model_name": "mistral-7b",
        "num_devices": 1,
        "train_batch_size": 2,
    },
    {
        "model_id": "mistralai/Mistral-Small-24B-Base-2501",
        "model_name": "mistral-24b",
        "num_devices": 1,
        "train_batch_size": 2,
    },
    # GEMMA
    {
        "model_id": "google/gemma-3-1b-pt",
        "model_name": "gemma3-1b",
        "num_devices": 1,
        "train_batch_size": 4,
        "enable_qlora": "false"
    },
    {
        "model_id": "google/gemma-3-4b-pt",
        "model_name": "gemma3-4b",
        "num_devices": 1,
        "train_batch_size": 2,
    },
    {
        "model_id": "google/gemma-3-12b-pt",
        "model_name": "gemma3-12b",
        "num_devices": 1,
        "train_batch_size": 2,
        "max_length": 256
    },
    {
        "model_id": "google/gemma-3-27b-pt",
        "model_name": "gemma3-27b",
        "num_devices": 1,
        "train_batch_size": 1,
        "max_length": 128
    },
    # # LLaMA 3
    {
        "model_id": "meta-llama/Llama-3.2-1B",
        "model_name": "llama3-1b",
        "num_devices": 1,
        "train_batch_size": 16,
    },
    {
        "model_id": "meta-llama/Llama-3.2-3B",
        "model_name": "llama3-3b",
        "num_devices": 1,
        "train_batch_size": 4,
    },
    {
        "model_id": "meta-llama/Llama-3.1-8B",
        "model_name": "llama3-8b",
        "num_devices": 1,
        "train_batch_size": 2,
    }
]

DATASETS = [
    {
        "name": "measuring_hate_speech",
    },
    {
        "name": "hatexplain",
    },
    {
        "name": "stormfront",
    }
]

# Models reported in Table 3 (the eight checklist LLMs). Restricting the sweep
# to these with --reported_only cuts it from 78 runs to 48.
REPORTED_MODELS = {
    "llama3-1b", "llama3-3b", "gemma3-4b", "mistral-7b",
    "llama3-8b", "gemma3-12b", "mistral-24b", "gemma3-27b",
}


# ------------------#
# WORKER FUNCTION   #
# ------------------#
def run_shell(command: str):
    """Runs a shell command synchronously."""
    subprocess.run(command, shell=True, check=False)


# Ray remote version (only created if Ray is used)
if RAY_AVAILABLE:
    @ray.remote
    def ray_run_shell(command):
        """Runs a shell command inside Ray worker."""
        subprocess.run(command, shell=True, check=False)


# ------------------#
# GPU ASSIGNMENT    #
# ------------------#
def assign_gpus(num_required, available_gpus, all_gpus):
    """
    Assigns the first N GPUs from the list, refilling the pool once exhausted.

    Only used in sequential mode: under Ray, placement is delegated to the
    scheduler via `num_gpus`. The refill matters here because this sweep
    schedules far more jobs than there are GPUs.
    """
    if num_required > len(all_gpus):
        raise RuntimeError(
            f"Not enough GPUs: required {num_required}, available {len(all_gpus)}"
        )
    if num_required > len(available_gpus):
        available_gpus[:] = list(all_gpus)
    assigned = available_gpus[:num_required]
    del available_gpus[:num_required]
    return "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, assigned))


# Per-run training arguments, read from the run that produced the reported
# results. The MODELS table above carries one value per model, but the reported
# campaign used different values per (model, dataset) -- batch size and sequence
# length were lowered only where a checkpoint did not fit -- so a single value
# per model cannot reproduce it. The `args.yaml` each run wrote is the only
# faithful record, so a replicate reads its settings from there and falls back
# to the table when there is no reference run.
REFERENCE_SEED = DEFAULT_SEED
REFERENCE_FIELDS = ("per_device_train_batch_size",
                    "gradient_accumulation_steps",
                    "max_length")


def reference_args(model_name: str, trained_on: str) -> dict:
    """Training arguments of the reference run for one (model, dataset).

    Parsed with a regex rather than a YAML loader: the dumps embed
    ``transformers`` enum objects that ``safe_load`` refuses, and only three
    scalars are needed.
    """
    path = os.path.join(
        supervised_run_dir(model_name, trained_on, REFERENCE_SEED), "args.yaml")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        text = f.read()
    out = {}
    for field in REFERENCE_FIELDS:
        m = re.search(rf"^\s*{field}:\s*([0-9]+)\s*$", text, re.M)
        if m:
            out[field] = int(m.group(1))
    return out


def adapter_exists(model_name: str, trained_on: str, seed: int) -> bool:
    """True if this run already produced a LoRA adapter."""
    return os.path.isfile(
        os.path.join(supervised_run_dir(model_name, trained_on, seed), "adapter_config.json")
    )


# ------------------#
# MAIN LOGIC        #
# ------------------#
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--use_ray", action="store_true",
                        help="Enable Ray for parallel execution")
    parser.add_argument("--gpus", type=str, default="0",
                        help="Comma-separated list of GPUs to use (sequential mode only)")
    parser.add_argument("--seeds", type=str, default=",".join(map(str, R2_SEEDS)),
                        help="Comma-separated list of training seeds to run.")
    parser.add_argument("--reported_only", action="store_true",
                        help="Restrict the sweep to the eight LLMs reported in Table 3.")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip runs whose adapter is already on disk.")
    parser.add_argument("--dry_run", action="store_true",
                        help="List the jobs that would be scheduled and exit.")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    models = [m for m in MODELS if not args.reported_only or m["model_name"] in REPORTED_MODELS]

    all_gpus = list(map(int, args.gpus.split(",")))
    gpu_list = list(all_gpus)

    # Initialize Ray if requested
    if args.use_ray:
        if not RAY_AVAILABLE:
            raise RuntimeError("Ray is not installed but --use_ray was specified")
        print(">> Using Ray for parallel execution")
        if not args.dry_run:
            ray.init()
    else:
        print(">> Running without Ray (sequential execution)")

    futures = []
    scheduled = skipped = 0

    for model in models:
        for dataset in DATASETS:
            for seed in seeds:
                if args.skip_existing and adapter_exists(model["model_name"], dataset["name"], seed):
                    print(f"Skipping (adapter exists): {model['model_name']}/{dataset['name']}/seed={seed}")
                    skipped += 1
                    continue

                gpus_for_job = "" if args.use_ray else assign_gpus(
                    model["num_devices"], gpu_list, all_gpus)

                # Reference run wins over the per-model table; see reference_args.
                ref = reference_args(model["model_name"], dataset["name"])
                train_bs = ref.get(
                    "per_device_train_batch_size",
                    model.get("train_batch_size", DEFAULT_ARGS["train_batch_size"]))
                grad_accum = ref.get("gradient_accumulation_steps",
                                     BATCH_SIZE // train_bs)
                max_len = ref.get("max_length",
                                  model.get("max_length", DEFAULT_ARGS["max_length"]))

                training_command = SUPERVISED_TRAINING_COMMAND_TEMPLATE.format(
                    store=RUNS_ROOT,
                    UV_PATH=UV_PATH,
                    dataset=dataset["name"],
                    seed=seed,
                    output_dir=supervised_run_dir(model["model_name"], dataset["name"], seed),
                    version=PROMPT_VERSION,
                    model_id=model["model_id"],
                    model_name=model["model_name"],
                    GPUS=gpus_for_job,
                    num_train_epochs=model.get("num_train_epochs", DEFAULT_ARGS["num_train_epochs"]),
                    train_batch_size=train_bs,
                    val_batch_size=model.get("val_batch_size", DEFAULT_ARGS["val_batch_size"]),
                    enable_qlora=model.get("enable_qlora", DEFAULT_ARGS["enable_qlora"]),
                    gradient_accumulation_steps=grad_accum,
                    max_length=max_len
                )

                print(f"Scheduling training: model={model['model_name']}, dataset={dataset['name']}, "
                      f"seed={seed}, num_gpus={model['num_devices']}")
                scheduled += 1

                if args.dry_run:
                    continue

                if args.use_ray:
                    future = ray_run_shell.options(num_gpus=model["num_devices"]).remote(training_command)
                    futures.append(future)
                else:
                    run_shell(training_command)

    print(f"\n{scheduled} run(s) scheduled, {skipped} skipped.")

    if args.use_ray and futures:
        ray.get(futures)


if __name__ == "__main__":
    main()
