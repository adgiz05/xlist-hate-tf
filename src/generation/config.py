from typing import Optional
from dataclasses import dataclass, field

@dataclass
class SetupConfig:
    """Configuration for model and hardware usage."""
    model_name: str = field(metadata={"help": "Name or path of the model to load."})
    dtype: str = field(default="auto", metadata={"help": "Data type for model weights."})
    quantization: Optional[str] = field(default=None, metadata={"help": "Optional quantization scheme."})
    tensor_parallel_size: int = field(default=1, metadata={"help": "Tensor parallel size."})
    gpu_memory_utilization: float = field(default=0.9, metadata={"help": "Target fraction of GPU memory to use."})
    enforce_eager: bool = field(default=False, metadata={"help": "Enforce eager execution."})
    max_model_len: Optional[int] = field(default=2048, metadata={"help": "Maximum model context length."})
    tokenizer_mode: str = field(default="auto", metadata={"help": "Tokenizer mode to use."})

@dataclass
class SamplingConfig:
    """Holds default sampling parameters for a model family."""
    temperature: float = field(default=1.0, metadata={"help": "Sampling temperature."})
    top_p: float = field(default=1.0, metadata={"help": "Top-p (nucleus) sampling cutoff."})
    max_tokens: int = field(default=512, metadata={"help": "Maximum tokens to generate."})
    repetition_penalty: float = field(default=1.0, metadata={"help": "Repetition penalty."})
    seed: Optional[int] = field(
        default=None,
        metadata={"help": "Sampling seed. Required to obtain reproducible answers whenever "
                          "temperature > 0; leave unset for non-deterministic decoding."},
    )
