#!/usr/bin/env python3
"""
Test a hate speech classifier and save results.
"""

import os
import sys
import yaml
import torch
import numpy as np
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from datasets import load_from_disk, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
)
from peft import PeftModel
from src.utils.compute_metrics import compute_metrics


@dataclass
class TestArguments:
    model_path: str = field(
        metadata={"help": "Path to the trained model directory or base model (for LoRA)."}
    )
    output_path: str = field(
        metadata={"help": "Path to save the test results (YAML file)."}
    )
    data_paths: list[str] = field(
        default_factory=list,
        metadata={"help": "List of paths to test datasets."}
    )
    lora_adapter_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the LoRA adapter directory (optional)."}
    )
    max_length: int = field(
        default=512,
        metadata={"help": "Maximum sequence length for tokenization."}
    )
    batch_size: int = field(
        default=32,
        metadata={"help": "Batch size for evaluation."}
    )
    model_load_dtype: str = field(
        default="auto",
        metadata={"help": "Model data type (e.g., float16, bfloat16, float32)."}
    )
    save_predictions: bool = field(
        default=False,
        metadata={"help": "Whether to save individual predictions to a separate file."}
    )

    # QLoRA-related flags
    enable_qlora: bool = field(
        default=False,
        metadata={"help": "Enable 4-bit evaluation using bitsandbytes (QLoRA mode)."}
    )
    load_in_4bit: bool = field(default=True)
    bnb_4bit_quant_type: str = field(default="nf4")
    bnb_4bit_use_double_quant: bool = field(default=True)
    bnb_4bit_compute_dtype: str = field(default="bfloat16")

def parse_args():
    parser = HfArgumentParser(
        [TestArguments],
        description="Test a hate speech classifier and save results",
    )
    args, unknown_args = parser.parse_args_into_dataclasses(
        return_remaining_strings=True
    )
    
    if len(unknown_args) > 0:
        print(f"Warning: Unknown arguments: {unknown_args}", file=sys.stderr)
    
    return args


def load_dataset(data_path: str, split: str = "test") -> Dataset:
    """Load test dataset from disk."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    print(f"Loading dataset from {data_path}")
    dataset = load_from_disk(data_path)
    
    # Handle both DatasetDict and Dataset
    if hasattr(dataset, "keys"):
        if split in dataset:
            dataset = dataset[split]
        else:
            available_splits = list(dataset.keys())
            raise ValueError(
                f"Split '{split}' not found in dataset. "
                f"Available splits: {available_splits}"
            )
    
    return dataset

def load_tokenizer(args: TestArguments):
    # Load tokenizer
    print(f"Loading tokenizer from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    # Ensure pad token exists for decoder-only models (e.g., Mistral)
    if tokenizer.pad_token is None:
        print("Tokenizer has no pad_token, assigning eos_token as pad_token.")
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
    return tokenizer

def load_model(args: TestArguments, tokenizer=None):
    # Load model (supports standard + QLoRA modes)
    # Layout is .../supervised/<model>/<trained_on>/seed=<S>, so the training
    # dataset is the component just above the seed key.
    trained_on = "Unknown"
    if args.lora_adapter_path:
        parts = [p for p in args.lora_adapter_path.rstrip("/").split("/") if p]
        trained_on = parts[-2] if parts[-1].startswith("seed=") and len(parts) >= 2 else parts[-1]
    print(f"Loading model from: {args.model_path} trained on {trained_on}")
    model_kwargs = {"device_map": "auto"}

    if args.enable_qlora:
        # English comment: Use bf16 compute dtype to reduce NaNs/inf in 4-bit inference
        compute_dtype = getattr(torch, args.bnb_4bit_compute_dtype)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=args.load_in_4bit,
            bnb_4bit_use_double_quant=args.bnb_4bit_use_double_quant,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["torch_dtype"] = compute_dtype
    elif args.model_load_dtype != "auto":
        model_kwargs["torch_dtype"] = getattr(torch, args.model_load_dtype)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_path,
        **model_kwargs,
    )
    
    # Load LoRA adapter if provided
    if args.lora_adapter_path is not None:
        print(f"Loading LoRA adapter from: {args.lora_adapter_path}")
        model = PeftModel.from_pretrained(model, args.lora_adapter_path)

        if args.enable_qlora:
            # In QLoRA mode, KEEP the PeftModel (do not merge), otherwise Trainer
            # will see a purely quantized model and raise an error.
            print("LoRA adapter loaded (QLoRA mode, not merging).")
        else:
            # In non-QLoRA mode (FP16/FP32), we can safely merge for inference.
            model = model.merge_and_unload()
            print("LoRA adapter loaded and merged.")

    # Make sure model config is consistent with tokenizer
    # This is required for decoder-only models with batch_size > 1
    if getattr(model.config, "pad_token_id", None) is None and tokenizer.pad_token_id is not None:
        print(f"Setting model.config.pad_token_id = {tokenizer.pad_token_id}")
        model.config.pad_token_id = tokenizer.pad_token_id

    if getattr(model.config, "eos_token_id", None) is None and tokenizer.eos_token_id is not None:
        # Not strictly required, but good for safety
        model.config.eos_token_id = tokenizer.eos_token_id

    # For testing we do not want training, so disable gradients and set eval mode
    for p in model.parameters():
        p.requires_grad = False
    model.eval()

    # If the model carries 4/8-bit flags but we are only evaluating, make sure
    # Trainer does not treat this as a fine-tuning attempt on a pure quantized model.
    if getattr(model, "is_loaded_in_4bit", False) and not isinstance(model, PeftModel):
        print("Model is 4-bit and not a PeftModel; marking as non-quantized for Trainer.")
        setattr(model, "is_loaded_in_4bit", False)
    if getattr(model, "is_loaded_in_8bit", False) and not isinstance(model, PeftModel):
        print("Model is 8-bit and not a PeftModel; marking as non-quantized for Trainer.")
        setattr(model, "is_loaded_in_8bit", False)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    return model

def preprocess_function(examples, tokenizer, max_length):
    """Tokenize the texts."""
    return tokenizer(
        examples["text"],
        padding=False,
        max_length=max_length,
        truncation=True,
    )

def main():
    args = parse_args()
    
    # Create output directory if it doesn't exist
    output_dir = Path(args.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load tokenizer
    tokenizer = load_tokenizer(args)
    # Load model
    model = load_model(args, tokenizer=tokenizer)
    
    for data_path in args.data_paths:
        # Load dataset
        dataset_name = data_path.split("/")[-1]
        print(f"Loading test dataset from: {dataset_name}")
        test_dataset = load_dataset(data_path, split="test")
        print(f"Test samples: {len(test_dataset)}")
    
        # Tokenize dataset
        print("Tokenizing dataset...")
        tokenized_dataset = test_dataset.map(
            lambda examples: preprocess_function(
                examples,
                tokenizer,
                args.max_length,
            ),
            batched=True,
            desc="Tokenizing",
        )
    
        # Create minimal TrainingArguments for Trainer
        training_args = TrainingArguments(
            output_dir="./tmp_trainer_output",
            per_device_eval_batch_size=args.batch_size,
            do_train=False,
            do_eval=True,
            dataloader_drop_last=False,
            report_to=[],
        )

        # Use a data collator that pads dynamically using the tokenizer
        data_collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            pad_to_multiple_of=8 if args.enable_qlora else None,  # helps with tensor cores
        )

        # Initialize Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )
        
        # Run prediction
        print("\n" + "=" * 50)
        print("Running evaluation...")
        print("=" * 50 + "\n")
        
        predictions_output = trainer.predict(tokenized_dataset)
        
        # Extract predictions and labels
        logits = predictions_output.predictions
        labels = predictions_output.label_ids
        
        # Get predicted classes
        preds = np.argmax(logits, axis=1)
        
        # Get probabilities for positive class (class 1)
        logits_tensor = torch.from_numpy(logits).float()
        probs = torch.softmax(logits_tensor, dim=1)[:, 1].cpu().numpy()

        # Compute metrics
        print("Computing metrics...")
        metrics = compute_metrics(preds, labels, probs=probs)
        
        # Add metadata
        results = {
            "args": vars(args),
            "test_split_size": len(test_dataset),
            "metrics": metrics,
        }
        
        # Save results
        dataset_dir = os.path.join(args.output_path, dataset_name)
        os.makedirs(dataset_dir, exist_ok=True)

        results_path = os.path.join(dataset_dir, "results.yaml")
        print(f"\nSaving results to: {results_path}")
        with open(results_path, 'w') as f:
            yaml.dump(results, f)
        
        # Save predictions if requested
        if args.save_predictions:
            predictions_path = os.path.join(dataset_dir, "predictions.csv")
            print(f"Saving predictions to: {predictions_path}")
            predictions_df = pd.DataFrame({
                "predictions": preds,
                "labels": labels,
                "probabilities": probs,
            })
            
            # Optionally include text if available
            if "text" in test_dataset.column_names:
                predictions_df["text"] = test_dataset["text"]
            
            predictions_df.to_csv(predictions_path, index=False)
        
        print(f"\nTesting complete! Results saved to {args.output_path}")


if __name__ == "__main__":
    main()