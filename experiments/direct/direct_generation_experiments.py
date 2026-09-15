import os
import argparse
import subprocess
from dotenv import load_dotenv

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.utils.paths import RUNS_ROOT, PROMPTS_ROOT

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

DEFAULTS = {
    "dtype": "bfloat16",
    "gpu_memory_utilization": 0.8,
    "max_model_len": 4096,
    "max_tokens": 512,
}

# ------------------#
# COMMAND TEMPLATE  #
# ------------------#
GENERATION_COMMAND_TEMPLATE = """
VLLM_LOGGING_LEVEL=DEBUG CUDA_DEVICE_ORDER=PCI_BUS_ID WANDB_DISABLED=true \
    {GPUS} {UV_PATH} run scripts/direct_prompt_eval.py \
    --data_path {store}/data/{dataset} \
    --few_shot_path {prompts}/baselines/few_shot.yml \
    --prompts_path {prompts}/baselines/prompt.yml \
    --output_path {store}/results/direct_prompting/{model_name}/{dataset} \
    --model_name {model_id} \
    --dtype bfloat16 --max-model-len {max_model_len} --gpu_memory_utilization {gpu_memory_utilization} --enforce_eager True \
    --max_tokens {max_tokens} --batch_size 2048
""".strip()


# ------------------#
# MODELS & DATASETS #
# ------------------#
GENERATORS = [
    # {
    #     "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
    #     "model_name": "mistral-7b",
    #     "num_devices": 1
    # },
    # {
    #     "model_id": "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ",
    #     "model_name": "mistral-24b",
    #     "gpu_memory_utilization": 0.8,
    #     # "max_model_len": 3072,
    #     "num_devices": 1
    # },
    # {
    #     "model_id": "google/gemma-3-1b-it",
    #     "model_name": "gemma3-1b",
    #     "num_devices": 1
    # },
    # {
    #     "model_id": "google/gemma-3-4b-it",
    #     "model_name": "gemma3-4b",
    #     "num_devices": 1
    # },
    # {
    #     "model_id": "gaunernst/gemma-3-12b-it-int4-awq",
    #     "model_name": "gemma3-12b",
    #     "num_devices": 1
    # },
    {
        "model_id": "gaunernst/gemma-3-27b-it-int4-awq",
        "model_name": "gemma3-27b",
        "extra_options": "--dtype bfloat16",
        "gpu_memory_utilization": 0.95,
        "max_model_len": 3072,
        "num_devices": 1
    },
    # {
    #     "model_id": "meta-llama/Llama-3.2-1B-Instruct",
    #     "model_name": "llama3-1b",
    #     "num_devices": 1
    # },
    # {
    #     "model_id": "meta-llama/Llama-3.2-3B-Instruct",
    #     "model_name": "llama3-3b",
    #     "num_devices": 1
    # },
    # {
    #     "model_id": "lurker18/Llama_3.1_8B_Instruct_AWQ_4bit",
    #     "model_name": "llama3-8b",
    #     "num_devices": 1
    # }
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
    },
    {
        "name": "ethos",
    },
    {
        "name": "hatecheck",
    }
]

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
def assign_gpus(num_required, available_gpus):
    """
    Assigns the first N GPUs from the list.
    Returns a string like '0', '1,2', '0,3', etc.
    """
    if num_required > len(available_gpus):
        raise RuntimeError(
            f"Not enough GPUs: required {num_required}, available {len(available_gpus)}"
        )
    assigned = available_gpus[:num_required]
    del available_gpus[:num_required]
    return "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, assigned))

# ------------------#
# MAIN LOGIC        #
# ------------------#
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_ray", action="store_true",
                        help="Enable Ray for parallel execution")
    parser.add_argument("--gpus", type=str, default="0",
                        help="Comma-separated list of GPUs to use")
    args = parser.parse_args()

    gpu_list = list(map(int, args.gpus.split(",")))

    # Initialize Ray if requested
    if args.use_ray:
        if not RAY_AVAILABLE:
            raise RuntimeError("Ray is not installed but --use_ray was specified")
        print(">> Using Ray for parallel execution")
        ray.init()
    else:
        print(">> Running without Ray (sequential execution)")

    futures = []

    for model in GENERATORS:
        for dataset in DATASETS:
            
            gpus_for_job =  "" if args.use_ray else assign_gpus(model["num_devices"], gpu_list)

            training_command = GENERATION_COMMAND_TEMPLATE.format(
                store=RUNS_ROOT,
                prompts=PROMPTS_ROOT,
                UV_PATH=UV_PATH,
                GPUS=gpus_for_job,
                dataset=dataset["name"],
                version=PROMPT_VERSION,
                model_id=model["model_id"],
                model_name=model["model_name"],
                gpu_memory_utilization=model.get("gpu_memory_utilization", DEFAULTS["gpu_memory_utilization"]),
                max_model_len=model.get("max_model_len", DEFAULTS["max_model_len"]),
                max_tokens=model.get("max_tokens", DEFAULTS["max_tokens"]),
                dtype=model.get("dtype", DEFAULTS["dtype"]),
            )

            print(f"Scheduling training: model={model['model_name']}, dataset={dataset['name']}, num_gpus={model['num_devices']}")

            if args.use_ray:
                future = ray_run_shell.options(num_gpus=model["num_devices"]).remote(training_command)
                futures.append(future)
            else:
                run_shell(training_command)

    if args.use_ray and futures:
        ray.get(futures)


if __name__ == "__main__":
    main()