#!/usr/bin/env python3
"""
Train a hate speech classifier using HuggingFace Trainer.
"""

import os
import sys
import torch
import numpy as np
import re
import yaml

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
sys.path.append(project_root)

from dataclasses import dataclass, field
from typing import Optional
from datasets import load_from_disk, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    HfArgumentParser,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    BitsAndBytesConfig,
)
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, TaskType
from src.utils.compute_metrics import compute_metrics_huggingface

@dataclass
class Arguments:
    data_path: str = field(metadata={"help": "Path to the dataset directory."})
    model_name: str = field(metadata={"help": "Pretrained model name or path."})

    max_length: int = field(default=512, metadata={"help": "Maximum sequence length for tokenization."})
    model_load_dtype: str = field(default="auto", metadata={"help": "Model data type (e.g., float16, bfloat16, float32)."})
    early_stopping_patience: int = field(
        default=None,
        metadata={"help": "Number of evaluation calls with no improvement to wait before stopping training."}
    )
    resume_if_possible: bool = field(
        default=False,
        metadata={"help": "Automatically resume from the latest checkpoint if available."}
    )

@dataclass
class LoraArguments:
    lora_r: Optional[int] = field(default=None, metadata={"help": "Lora rank."})
    lora_alpha: int = field(default=32, metadata={"help": "Lora alpha."})
    lora_dropout: float = field(default=0.1, metadata={"help": "Lora dropout."})

@dataclass
class QloraArguments:
    enable_qlora: bool = field(default=False, metadata={"help": "Enable 4-bit QLoRA training with bitsandbytes."})
    load_in_4bit: bool = field(default=True, metadata={"help": "Whether to load model in 4-bit mode."})
    bnb_4bit_quant_type: str = field(default="nf4", metadata={"help": "Quantization type, e.g., 'nf4' or 'fp4'."})
    bnb_4bit_use_double_quant: bool = field(default=True, metadata={"help": "Use nested quantization (double quant)."})
    bnb_4bit_compute_dtype: str = field(default="bfloat16", metadata={"help": "Computation dtype: float16 or bfloat16."})


def parse_args():
    parser = HfArgumentParser(
        [Arguments, TrainingArguments, LoraArguments, QloraArguments],
        description="Train a hate speech classifier using HuggingFace Trainer",
    )
    args, training_args, lora_args, qlora_args, unknown_args = \
        parser.parse_args_into_dataclasses(return_remaining_strings=True)
    return args, training_args, lora_args, qlora_args, unknown_args


def load_dataset(data_path: str) -> DatasetDict:
    """Load dataset from disk."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    print(f"Loading dataset from {data_path}")
    dataset = load_from_disk(data_path)

    return dataset


def preprocess_function(examples, tokenizer, max_length):
    """Tokenize the texts."""
    result = tokenizer(
        examples["text"],
        padding=False,
        max_length=max_length,
        truncation=True,
    )
    
    return result

def main():
    args, training_args, lora_args, qlora_args, unknown_args = parse_args()

    if len(unknown_args) > 0:
        print(f"Warning: Unknown arguments: {unknown_args}", file=sys.stderr)

    # Remove keys raising errors from training args
    training_args = vars(training_args)
    key_patterns_to_remove = ["distributed_state", "_.*", "deepspeed_plugin"]
    for pattern in key_patterns_to_remove:
        pattern = re.compile(pattern)
        keys_to_delete = [k for k in training_args.keys() if pattern.match(k)]
        for k in keys_to_delete:
            training_args.pop(k)

    # Set some default training args
    training_args["metric_for_best_model"] = "f1"
    training_args["greater_is_better"] = True
    training_args["save_total_limit"] = 1

    # Save all arguments to output directory
    training_args_copy = training_args.copy()
    training_args_copy.pop("accelerator_config")

    os.makedirs(training_args["output_dir"], exist_ok=True)
    with open(os.path.join(training_args["output_dir"], "args.yaml"), "w") as f:
        yaml.dump({
            "args": vars(args),
            "training_args": training_args_copy,
            "lora_args": vars(lora_args),
        }, f)

    # Set random seed for reproducibility
    torch.manual_seed(training_args["seed"])
    np.random.seed(training_args["seed"])

    # Load dataset
    print(f"Loading dataset: {args.data_path}")
    dataset = load_dataset(args.data_path)
    print(f"Dataset splits: {list(dataset.keys())}")
    
    # Load tokenizer
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    if tokenizer.pad_token is None:
        print("Tokenizer has no [PAD] token, assigning [EOS] token as [PAD].")
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
    
    # Tokenize datasets
    print("Tokenizing datasets...")
    tokenized_datasets = dataset.map(
        lambda examples: preprocess_function(
            examples,
            tokenizer,
            args.max_length,
        ),
        batched=True,
        desc="Tokenizing",
    )

    # Configure bitsandbytes for QLoRA if enabled
    def resolve_torch_dtype(name: str):
        if name == "auto":
            return "auto"
        return getattr(torch, name)

    model_kwargs = {"device_map": "auto"}

    if qlora_args.enable_qlora:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=qlora_args.load_in_4bit,
            bnb_4bit_use_double_quant=qlora_args.bnb_4bit_use_double_quant,
            bnb_4bit_quant_type=qlora_args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, qlora_args.bnb_4bit_compute_dtype),
        )
        model_kwargs["torch_dtype"] = getattr(torch, qlora_args.bnb_4bit_compute_dtype)
    else:
        model_kwargs["torch_dtype"] = resolve_torch_dtype(args.model_load_dtype)


    # Load model
    print(f"Loading model: {args.model_name}")
    
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=2,
            **model_kwargs,
        )

    except Exception as e:
        print("Falling back to AutoModel with custom classification head.")
        print("Reason:", e)

        class CustomSequenceClassifier(nn.Module):
            def __init__(self, base_model, config):
                super().__init__()
                self.base = base_model
                self.config = config  # Needed so PEFT and Trainer can access model config
                self.num_labels = config.num_labels
                self.hidden = config.hidden_size
                self.classifier = nn.Linear(self.hidden, self.num_labels)

                if getattr(config, "pad_token_id", None) is None:
                    self.pad_token_id = None
                else:
                    self.pad_token_id = config.pad_token_id

            def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
                outputs = self.base(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **kwargs,
                )
                hidden = outputs.last_hidden_state

                if input_ids is not None:
                    batch = input_ids.size(0)
                else:
                    batch = hidden.size(0)

                if self.pad_token_id is None:
                    pooled = hidden[:, 0]
                else:
                    mask = (input_ids != self.pad_token_id).long()
                    idx = torch.argmax(
                        mask * torch.arange(input_ids.size(1), device=hidden.device),
                        dim=1,
                    )
                    pooled = hidden[torch.arange(batch, device=hidden.device), idx]

                logits = self.classifier(pooled)

                loss = None
                if labels is not None:
                    loss_fn = nn.CrossEntropyLoss()
                    loss = loss_fn(logits, labels)

                return {"loss": loss, "logits": logits}

        config = AutoConfig.from_pretrained(args.model_name)
        config.num_labels = 2

        base = AutoModel.from_pretrained(args.model_name, **model_kwargs)

        model = CustomSequenceClassifier(base, config)
        dtype = next(base.parameters()).dtype
        model.classifier = model.classifier.to(dtype)

    if lora_args.lora_r is not None:

        # Define target modules for LoRA based on model
        match args.model_name:

            case "google-bert/bert-base-uncased":
                target_modules = ["query", "key", "value"]

            case "FacebookAI/roberta-base":
                target_modules = ["query", "key", "value"]

            case "microsoft/deberta-v3-base":
                target_modules = ["query_proj", "key_proj", "value_proj"]

            case "answerdotai/ModernBERT-base":
                target_modules = ["Wqkv", "Wo", "Wi"]

            case "mistralai/Mistral-7B-v0.3":
                target_modules = [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ]

            # The 24B is the only model adapted in the attention projections
            # alone: adding the MLP projections does not fit in 24GB alongside
            # the QLoRA base. Kept as it was for the seed 42 run reported in the
            # first submission, whose adapter_config.json lists exactly these
            # four modules -- the replicate seeds must train the same way.
            case "mistralai/Mistral-Small-24B-Base-2501":
                target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

            case (
                "google/gemma-3-1b-pt"
                | "google/gemma-3-4b-pt"
                | "google/gemma-3-12b-pt"
                | "google/gemma-3-27b-pt"
            ):
                target_modules = [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ]

            case (
                "meta-llama/Llama-3.2-1B"
                | "meta-llama/Llama-3.2-3B"
                | "meta-llama/Llama-3.1-8B"
            ):
                target_modules = [
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ]

            case _:
                raise ValueError(f"LoRA not configured for model {args.model_name}")

        print("Applying LoRA...")
        lora_config = LoraConfig(
            r=lora_args.lora_r,
            lora_alpha=lora_args.lora_alpha,
            task_type=TaskType.SEQ_CLS,
            lora_dropout=lora_args.lora_dropout,
            target_modules=target_modules,
            modules_to_save=["classifier"], # Keep the classification head trainable
        )
        model = get_peft_model(model, lora_config)
        print("LoRA applied.")

    # Print total params and trainable params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params} / {total_params} ({(trainable_params/total_params)*100:.2f}%)")
    print(f"Total parameters: {total_params}")

    training_args = TrainingArguments(**training_args)
    
    # Prepare callbacks
    callbacks = []
    if args.early_stopping_patience is not None:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
            )
        )
    
    # Get train and eval datasets
    train_dataset = tokenized_datasets.get("train")
    eval_dataset = tokenized_datasets.get("validation")
    
    if train_dataset is None:
        raise ValueError("No training dataset found. Expected 'train' split.")
    
    print(f"Training samples: {len(train_dataset)}")
    if eval_dataset is not None:
        print(f"Evaluation samples: {len(eval_dataset)}")
    
    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_huggingface,
        callbacks=callbacks,
    )
    
    # Train
    print("\n" + "=" * 50)
    print("Starting training...")
    print("=" * 50 + "\n")
    
    # Auto-resume logic
    if args.resume_if_possible:
        print("\nChecking for existing checkpoints to resume from...")
        last_checkpoint = None
        if os.path.isdir(training_args.output_dir):
            last_checkpoint = get_last_checkpoint(training_args.output_dir)
        if last_checkpoint is not None:
            print(f"Found checkpoint: {last_checkpoint}")
            print("Resuming training from the last checkpoint...")
            train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
        else:
            print("No checkpoint found — starting fresh training.")
            train_result = trainer.train()
    else:
        print("Starting training from scratch.")
        train_result = trainer.train()
    
    # Save the final model
    print("\nSaving final model...")
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    
    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    
    # Evaluate on validation/test set
    if eval_dataset is not None:
        print("\nEvaluating model...")
        eval_metrics = trainer.evaluate()
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)
        
        print("\nEvaluation Results:")
        for key, value in eval_metrics.items():
            print(f"  {key}: {value:.4f}")
    
    print(f"\nTraining complete! Model saved to {training_args.output_dir}")


if __name__ == "__main__":
    main()
