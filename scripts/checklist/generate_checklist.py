import sys
import os
import json
import yaml
import re

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from vllm import LLM, SamplingParams
from datasets import load_from_disk
from typing import Optional
from dataclasses import dataclass, field
from transformers import HfArgumentParser
from src.checklist.prompt_builder import PromptBuilder, ChecklistParams
from src.generation.config import SamplingConfig, SetupConfig

@dataclass
class Arguments:
    checklist_path: str = field(metadata={"help": "Path to the checklist questions."})
    prompts_path: str = field(metadata={"help": "Path to the prompt templates."})
    data_path: Optional[str] = field(
        default=None, metadata={"help": "Path to the dataset directory."})
    output_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to save the checklist features, responses, arguments..."})
    data_paths: list[str] = field(
        default_factory=list,
        metadata={"help": "Several dataset directories to run in one invocation, "
                          "sharing a single model load. Requires --output_root and "
                          "is mutually exclusive with --data_path."})
    output_root: Optional[str] = field(
        default=None,
        metadata={"help": "Parent directory for --data_paths runs. Each dataset is "
                          "written to <output_root>/<dataset directory name>."})
    batch_size: int = field(default=2048, metadata={"help": "Batch size for processing."})


def resolve_targets(args: Arguments) -> list[tuple]:
    """The (dataset, output directory) pairs to generate, as given on the CLI.

    Loading a model takes far longer than answering a few hundred prompts with
    it, so a sweep over many small datasets spends most of its time starting
    engines. ``--data_paths`` exists to amortise one load over several datasets;
    ``--data_path`` is kept unchanged so existing invocations behave exactly as
    before.
    """
    if args.data_paths:
        if args.data_path or args.output_path:
            raise ValueError("--data_paths cannot be combined with "
                             "--data_path/--output_path")
        if not args.output_root:
            raise ValueError("--data_paths requires --output_root")
        return [(p, os.path.join(args.output_root,
                                 os.path.basename(os.path.normpath(p))))
                for p in args.data_paths]
    if not (args.data_path and args.output_path):
        raise ValueError("Provide either --data_path with --output_path, or "
                         "--data_paths with --output_root")
    return [(args.data_path, args.output_path)]

def parse_args():
    parser = HfArgumentParser(
        [Arguments, SetupConfig, SamplingConfig, ChecklistParams],
        description="Generate checklist responses using vLLM",
    )
    args, setup_args, sampling_args, checklist_args = \
        parser.parse_args_into_dataclasses()
    return args, setup_args, sampling_args, checklist_args


def generate_checklist_responses(
    dataset,
    output_path: str,
    batch_size: int,
    llm: LLM,
    sampling_params: SamplingParams,
    question_keys: list[str],
    answer_regex: str,
):
    # Initialize output files for answers and rationales
    os.makedirs(output_path, exist_ok=True)

    answers_path = os.path.join(output_path, "answers.csv")
    rationales_path = os.path.join(output_path, "rationales.csv")
    full_response_path = os.path.join(output_path, "full_response.csv") # Full answers for debugging purposes
    
    with open(answers_path, "w") as f:
        header = ",".join(["example_id"] + question_keys + ["label"])
        f.write(header + "\n")

    with open(rationales_path, "w") as f:
        header = ",".join(["example_id"] + question_keys)
        f.write(header + "\n")

    with open(full_response_path, "w") as f:
        header = ",".join(["example_id"] + question_keys)
        f.write(header + "\n")

    # Iterate over the dataset in batches and generate responses
    for start_idx in range(0, len(dataset), batch_size):
        end_idx = min(start_idx + batch_size, len(dataset))
        batch = dataset[start_idx:end_idx]  # dict of columns (lists)

        # Determine the real number of examples in this batch
        num_examples = end_idx - start_idx  # or len(batch["example_id"])

        # Prepare inputs for vLLM
        inputs = []
        # Build prompts grouped by question_key, then by example order
        for question_key in question_keys:
            for example in batch[question_key]:
                inputs.append(example)

        # Generate responses
        responses = llm.chat(inputs, sampling_params=sampling_params)

        # Store responses back grouped per question key
        answers = {k: [] for k in question_keys}
        rationales = {k: [] for k in question_keys}
        full_responses = {k: [] for k in question_keys}

        # Unroll responses: for each question, there are `num_examples` consecutive responses
        for i, question_key in enumerate(question_keys):
            for j in range(num_examples):
                response_idx = i * num_examples + j
                response = responses[response_idx].outputs[0].text

                # Extract answer and rationale using the provided regex
                match = re.search(answer_regex, response)
                answer = match.group(1).strip() if match else "N/A"
                rationale = response.replace(match.group(0), "").strip() if match else response.strip()

                answers[question_key].append(answer)
                rationales[question_key].append(rationale)
                full_responses[question_key].append(response)

        # Append answers to CSV (iterate over real number of examples, not columns)
        with open(answers_path, "a") as f:
            for i in range(num_examples):
                item_answers = [answers[key][i] for key in question_keys]
                row = ",".join([
                    str(batch["example_id"][i]),
                    *item_answers,
                    str(batch["label"][i]),
                ])
                f.write(row + "\n")

        # Append rationales to CSV
        with open(rationales_path, "a") as f:
            for i in range(num_examples):
                item_rationales = [rationales[key][i] for key in question_keys]
                row = ",".join([str(batch["example_id"][i]), *item_rationales])
                f.write(row + "\n")

        # Write full responses
        with open(full_response_path, "a") as f:
            for i in range(num_examples):
                row = ",".join([
                    str(batch["example_id"][i]),
                    *[json.dumps(full_responses[k][i]) for k in question_keys],
                ])
                f.write(row + "\n")


def main():
    args, setup_args, sampling_args, checklist_args = parse_args()

    targets = resolve_targets(args)

    # Initialize PromptBuilder
    prompt_builder = PromptBuilder(
        checklist_path=args.checklist_path,
        prompts_path=args.prompts_path
    )
    checklist_params = ChecklistParams(**vars(checklist_args))
    prompt_builder_fn = prompt_builder.get_prompt_builder_fn(checklist_params)

    question_keys = list(prompt_builder.checklist.keys())
    answer_regex = prompt_builder.prompts["answer_regex"]

    # Initialize vLLM model once, before touching any dataset: the engine is
    # what makes this expensive, and every target reuses it.
    setup_args = vars(setup_args)
    model_name = setup_args.pop("model_name")
    llm = LLM(model=model_name, tokenizer=model_name, **setup_args)
    sampling_params = SamplingParams(**vars(sampling_args))

    for data_path, output_path in targets:
        print(f"=== dataset {data_path} -> {output_path}", flush=True)

        os.makedirs(output_path, exist_ok=True)
        with open(os.path.join(output_path, "args.yaml"), "w") as f:
            all_args = {**vars(args), **setup_args, **vars(sampling_args),
                        **vars(checklist_args),
                        "model_name": model_name,
                        "data_path": data_path, "output_path": output_path}
            yaml.dump(all_args, f)

        dataset = load_from_disk(data_path)
        dataset = dataset.map(
            lambda example: prompt_builder_fn(example["text"]),
            batched=False,
        )

        for split in dataset.keys():
            print(f"Generating checklist responses for split: {split}")
            generate_checklist_responses(
                dataset=dataset[split],
                output_path=os.path.join(output_path, split),
                batch_size=args.batch_size,
                llm=llm,
                sampling_params=sampling_params,
                question_keys=question_keys,
                answer_regex=answer_regex,
            )
    
            
if __name__ == "__main__":
    main()