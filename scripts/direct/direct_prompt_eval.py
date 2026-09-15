import sys
import os
import csv
import pandas as pd
import yaml
import re
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from vllm import LLM, SamplingParams
from datasets import load_from_disk
from typing import Optional
from dataclasses import dataclass, field
from transformers import HfArgumentParser
from src.direct_prompting.prompt_builder import PromptBuilder, DirectPromptParams
from src.generation.config import SamplingConfig, SetupConfig
from src.utils.compute_metrics import compute_metrics
from src.direct_prompting.scoring import (
    score_direct_predictions, recover_verdict, is_refusal,
)


@dataclass
class Arguments:
    prompts_path: str = field(metadata={"help": "Path to the prompt templates."})
    few_shot_path: str = field(metadata={"help": "Path to the few-shot examples."})
    data_path: Optional[str] = field(
        default=None, metadata={"help": "Path to the dataset directory."})
    output_path: Optional[str] = field(
        default=None, metadata={"help": "Path to save the predictions."})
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
    """The (dataset, output directory) pairs to evaluate, as given on the CLI.

    Loading a model takes far longer than scoring a few hundred prompts with it,
    so a sweep over many small datasets spends most of its time starting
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
        [Arguments, SetupConfig, SamplingConfig, DirectPromptParams],
        description="Generate direct prompt responses using vLLM",
    )
    args, setup_args, sampling_args, direct_prompt_args = parser.parse_args_into_dataclasses()
    return args, setup_args, sampling_args, direct_prompt_args


def _normalize_token(tok: str) -> str:
    # Normalize token text for matching "Yes"/"No" across tokenizers
    return tok.replace("\u2581", " ").strip().lower()


def _extract_yes_no_probs_from_output(output) -> tuple[float | None, float | None]:
    """
    Try to extract probabilities for 'Yes' and 'No' from vLLM output logprobs.

    Returns:
        (p_yes, p_no) where each can be None if not recoverable.
    """
    if not hasattr(output, "logprobs") or output.logprobs is None:
        return None, None
    if len(output.logprobs) == 0 or output.logprobs[0] is None:
        return None, None

    # vLLM returns a list per generated token position.
    # With max_tokens=1, we only care about position 0.
    pos0 = output.logprobs[0]

    # pos0 can be a dict-like mapping token_str -> Logprob object
    # where Logprob has .logprob. We'll keep it defensive.
    yes_lp = None
    no_lp = None

    try:
        items = pos0.items()
    except AttributeError:
        items = []

    for tok, info in items:
        t = _normalize_token(str(tok))
        lp = getattr(info, "logprob", None)
        if lp is None:
            continue

        # Match common variants. Some tokenizers may include leading space.
        if t in {"yes", " yes", "Yes", " Yes"}:
            yes_lp = lp
        elif t in {"no", " no", "No", " No"}:
            no_lp = lp

    if yes_lp is None or no_lp is None:
        return None, None

    # Convert from log-prob to prob and renormalize between Yes/No
    p_yes = float(np.exp(yes_lp))
    p_no = float(np.exp(no_lp))
    denom = p_yes + p_no
    if denom <= 0:
        return None, None
    return p_yes / denom, p_no / denom


def generate_direct_prompt_responses(
    dataset,
    output_path: str,
    batch_size: int,
    llm: LLM,
    sampling_params: SamplingParams,
    answer_regex: str,
):
    # Initialize output files for answers and rationales
    os.makedirs(output_path, exist_ok=True)
    predictions_path = os.path.join(output_path, "predictions.csv")
    rationales_path = os.path.join(output_path, "rationales.csv")

    # We add a `prob_yes` column to enable AUC computation.
    with open(predictions_path, "w") as f:
        header = ",".join(["example_id", "prediction", "label", "prob_yes", "answer_source"])
        f.write(header + "\n")

    with open(rationales_path, "w") as f:
        header = ",".join(["example_id", "rationale"])
        f.write(header + "\n")

    # Iterate over the dataset in batches and generate responses
    for start_idx in range(0, len(dataset), batch_size):
        end_idx = min(start_idx + batch_size, len(dataset))
        batch = dataset[start_idx:end_idx]  # dict of columns (lists)
        num_examples = end_idx - start_idx

        # Prepare inputs for vLLM
        inputs = [p for p in batch["prompt"]]

        # Generate responses
        responses = llm.chat(inputs, sampling_params=sampling_params)

        predictions = []
        rationales = []
        sources = []
        prob_yes_list = []

        for j in range(num_examples):
            resp = responses[j]
            output = resp.outputs[0]
            response_text = output.text

            # Extract prediction and rationale using the provided regex
            match = re.search(answer_regex, response_text)
            if match:
                prediction = match.group(1).strip()
                rationale = response_text.replace(match.group(0), "").strip()
                source = "tag"
            else:
                # No well-formed tag. A model given no exemplars very often answers
                # correctly but plainly ("Yes"), so try to recover the verdict from
                # the whole response before giving up; distinguish an alignment
                # refusal from an unreadable answer.
                rationale = response_text.strip()
                recovered = recover_verdict(rationale)
                if recovered is not None:
                    prediction = "Yes" if recovered == 1 else "No"
                    source = "recovered"
                else:
                    prediction = "N/A"
                    source = "refusal" if is_refusal(rationale) else "unreadable"

            # Extract P(Yes) from logprobs if available
            p_yes, _p_no = _extract_yes_no_probs_from_output(output)

            # Fallback if logprobs did not contain Yes/No:
            # Use a weak heuristic based on the discrete answer.
            if p_yes is None:
                if prediction.strip().lower() == "yes":
                    p_yes = 1.0
                elif prediction.strip().lower() == "no":
                    p_yes = 0.0
                else:
                    p_yes = float("nan")

            predictions.append(prediction)
            rationales.append(rationale)
            prob_yes_list.append(p_yes)
            sources.append(source)

        # Append predictions to CSV
        with open(predictions_path, "a", newline="") as f:
            w = csv.writer(f)
            for i in range(num_examples):
                w.writerow([batch["example_id"][i], predictions[i],
                            batch["label"][i], prob_yes_list[i], sources[i]])

        # Append rationales to CSV. Written with csv.writer because a rationale can
        # contain commas and newlines, which a manual join would leave unquoted and
        # so corrupt the file.
        with open(rationales_path, "a", newline="") as f:
            w = csv.writer(f)
            for i in range(num_examples):
                w.writerow([batch["example_id"][i], rationales[i]])


def main():
    args, setup_args, sampling_args, direct_prompt_args = parse_args()

    targets = resolve_targets(args)

    # Initialize PromptBuilder
    prompt_builder = PromptBuilder(few_shot_path=args.few_shot_path, prompts_path=args.prompts_path)
    direct_prompt_params = DirectPromptParams(**vars(direct_prompt_args))
    prompt_builder_fn = prompt_builder.get_prompt_builder_fn(direct_prompt_params)

    answer_regex = prompt_builder.prompts["answer_regex"]

    # Initialize vLLM model
    setup_args_dict = vars(setup_args)
    model_name = setup_args_dict.pop("model_name")
    llm = LLM(model_name, **setup_args_dict)

    # Force stable binary classification and enable logprobs for AUC scoring
    sampling_args_dict = vars(sampling_args)
    # Ensure at most 1 token output and deterministic decoding for classification
    sampling_args_dict.setdefault("temperature", 0.0)
    sampling_args_dict.setdefault("max_tokens", 1)
    # Request top-k token logprobs so "Yes"/"No" appear in candidates
    sampling_args_dict.setdefault("logprobs", 20)

    sampling_params = SamplingParams(**sampling_args_dict)

    for data_path, output_path in targets:
        print(f"=== dataset {data_path} -> {output_path}", flush=True)

        os.makedirs(output_path, exist_ok=True)
        with open(os.path.join(output_path, "args.yaml"), "w") as f:
            all_args = {**vars(args), **setup_args_dict, **sampling_args_dict,
                        **vars(direct_prompt_args),
                        "model_name": model_name,
                        "data_path": data_path, "output_path": output_path}
            yaml.dump(all_args, f)

        dataset = load_from_disk(data_path)
        dataset = dataset.map(
            lambda example: prompt_builder_fn(example["text"]),
            batched=False,
        )

        print("Generating direct prompt responses for split: test")
        generate_direct_prompt_responses(
            dataset=dataset["test"],
            output_path=output_path,
            batch_size=args.batch_size,
            llm=llm,
            sampling_params=sampling_params,
            answer_regex=answer_regex,
        )

        print("Evaluating predictions...")
        df = pd.read_csv(os.path.join(output_path, "predictions.csv"))

        # Scoring (including how unparseable verdicts are handled) lives in
        # src/direct_prompting/scoring.py so that it stays identical here and in
        # any later recomputation from the same predictions.csv.
        metrics = score_direct_predictions(df)
        if metrics["n_unparseable"]:
            print(f"  {metrics['n_unparseable']} of {metrics['n']} predictions were "
                  f"not parseable; counted as the negative class.")

        with open(os.path.join(output_path, "results.yaml"), "w") as f:
            yaml.dump(metrics, f)


if __name__ == "__main__":
    main()