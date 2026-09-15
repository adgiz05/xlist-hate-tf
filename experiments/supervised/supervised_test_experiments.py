"""Supervised cross-dataset evaluation for the R2 revision: extra seeds per model.

Same sweep as ``supervised_test_experiments.py``, with two differences:

* it defaults to the replicate seeds (43, 44), since seed 42 is already on disk;
* every model and training dataset is enabled.  The original driver had all but
  ``deberta-v3-base`` / ``hatexplain`` commented out, which was the leftover of
  a partial re-run rather than the intended sweep.

Per-model arguments are kept verbatim from the original driver (including the
commented-out entries) -- the sequence lengths were chosen to fit each
checkpoint on a single 24GB GPU.

Each run evaluates one adapter on all five benchmarks, so this produces the
full source-to-target matrix that Reviewer #3 asks for, per seed.

Run it the same way as the training sweep: on the ``ray-env`` conda
interpreter, from the repo root.

    ~/miniconda3/envs/ray-env/bin/python \
        experiments/supervised/supervised_test_experiments.py --use_ray
"""
import os
import sys
import argparse
import subprocess
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import RUNS_ROOT, R2_SEEDS, supervised_run_dir, supervised_test_dir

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

DEFAULT_ARGS = {
    "enable_qlora": "true", # Enable QLoRA by default (for >1B models)
    "max_length": 512 # Maximum sequence length
}

# ------------------#
# COMMAND TEMPLATE  #
# ------------------#
EVAL_DATA_PATHS = [
    "{store}/data/stormfront",
    "{store}/data/hatexplain",
    "{store}/data/measuring_hate_speech",
    "{store}/data/ethos",
    "{store}/data/hatecheck",
]

SUPERVISED_EVAL_COMMAND_TEMPLATE = """
CUDA_DEVICE_ORDER=PCI_BUS_ID WANDB_DISABLED=true \
    {GPUS} {UV_PATH} run scripts/supervised/test_classifier.py \
    --model_path {model_id} \
    --lora_adapter_path "{adapter_path}" \
    --data_paths {EVAL_DATA_PATHS} \
    --output_path "{output_path}" \
    --save_predictions true \
    --enable_qlora {enable_qlora} \
    --max_length {max_length}
""".strip()


# ------------------#
# MODELS & DATASETS #
# ------------------#
# Per-model overrides are GPU-fit constraints, not tuning knobs. Keep verbatim.
MODELS = [
    # ENCODERS
    {
        "model_id": "google-bert/bert-base-uncased",
        "model_name": "bert-base-uncased",
        "num_devices": 1,
        "enable_qlora": "false",
    },
    {
        "model_id": "FacebookAI/roberta-base",
        "model_name": "roberta-base",
        "num_devices": 1,
        "enable_qlora": "false",
    },
    {
        "model_id": "microsoft/deberta-v3-base",
        "model_name": "deberta-v3-base",
        "num_devices": 1,
        "enable_qlora": "false",
    },
    {
        "model_id": "answerdotai/ModernBERT-base",
        "model_name": "modernbert-base-test",
        "enable_qlora": "false",
        "num_devices": 1,
    },
    # MISTRAL
    {
        "model_id": "mistralai/Mistral-7B-v0.3",
        "model_name": "mistral-7b",
        "num_devices": 1,
    },
    {
        "model_id": "mistralai/Mistral-Small-24B-Base-2501",
        "model_name": "mistral-24b",
        "num_devices": 1,
    },
    # GEMMA
    {
        "model_id": "google/gemma-3-1b-pt",
        "model_name": "gemma3-1b",
        "enable_qlora": "false",
        "num_devices": 1,
    },
    {
        "model_id": "google/gemma-3-4b-pt",
        "model_name": "gemma3-4b",
        "num_devices": 1,
    },
    {
        "model_id": "google/gemma-3-12b-pt",
        "model_name": "gemma3-12b",
        "num_devices": 1,
    },
    {
        "model_id": "google/gemma-3-27b-pt",
        "model_name": "gemma3-27b",
        "num_devices": 1,
        "max_length": 256
    },
    # # LLaMA 3
    {
        "model_id": "meta-llama/Llama-3.2-1B",
        "model_name": "llama3-1b",
        "num_devices": 1,
    },
    {
        "model_id": "meta-llama/Llama-3.2-3B",
        "model_name": "llama3-3b",
        "num_devices": 1,
    },
    {
        "model_id": "meta-llama/Llama-3.1-8B",
        "model_name": "llama3-8b",
        "num_devices": 1,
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

# Models reported in Table 3 (the eight checklist LLMs).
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
    scheduler via `num_gpus`.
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


def already_evaluated(model_name: str, trained_on: str, seed: int) -> bool:
    """True if this run already produced predictions on every eval dataset."""
    test_dir = supervised_test_dir(model_name, trained_on, seed)
    return all(
        os.path.isfile(os.path.join(test_dir, os.path.basename(p), "predictions.csv"))
        for p in EVAL_DATA_PATHS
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
                        help="Comma-separated list of training seeds to evaluate.")
    parser.add_argument("--reported_only", action="store_true",
                        help="Restrict the sweep to the eight LLMs reported in Table 3.")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip runs that already have predictions on every eval dataset.")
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
    scheduled = skipped = missing = 0

    for model in models:
        for dataset in DATASETS:
            for seed in seeds:
                adapter_path = supervised_run_dir(model["model_name"], dataset["name"], seed)
                # A run that died before saving still leaves its directory
                # behind with the dumped `args.yaml` in it, so the presence of
                # the directory does not mean there is an adapter to load. Test
                # for the adapter itself, as the training driver does.
                if not os.path.isfile(os.path.join(adapter_path, "adapter_config.json")):
                    print(f"Skipping (no adapter): {adapter_path}")
                    missing += 1
                    continue

                if args.skip_existing and already_evaluated(model["model_name"], dataset["name"], seed):
                    print(f"Skipping (already evaluated): {model['model_name']}/{dataset['name']}/seed={seed}")
                    skipped += 1
                    continue

                gpus_for_job = "" if args.use_ray else assign_gpus(
                    model["num_devices"], gpu_list, all_gpus)

                command = SUPERVISED_EVAL_COMMAND_TEMPLATE.format(
                    store=RUNS_ROOT,
                    UV_PATH=UV_PATH,
                    GPUS=gpus_for_job,
                    EVAL_DATA_PATHS=" ".join(EVAL_DATA_PATHS),
                    model_id=model["model_id"],
                    adapter_path=adapter_path,
                    output_path=supervised_test_dir(model["model_name"], dataset["name"], seed) + "/",
                    enable_qlora=model.get("enable_qlora", DEFAULT_ARGS["enable_qlora"]),
                    max_length=model.get("max_length", DEFAULT_ARGS["max_length"])
                )

                print(f"Scheduling testing: model={model['model_name']}, trained_on={dataset['name']}, "
                      f"seed={seed}, testing on {' '.join(EVAL_DATA_PATHS)}")
                scheduled += 1

                if args.dry_run:
                    continue

                if args.use_ray:
                    future = ray_run_shell.options(num_gpus=model["num_devices"]).remote(command)
                    futures.append(future)
                else:
                    run_shell(command)

    print(f"\n{scheduled} run(s) scheduled, {skipped} already evaluated, {missing} without adapter.")

    if args.use_ray and futures:
        ray.get(futures)


if __name__ == "__main__":
    main()
