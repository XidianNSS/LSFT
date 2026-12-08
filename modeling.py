import logging

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from common import get_num_labels, is_generation_task

logger = logging.getLogger("lsft")


MODEL_TYPE_TO_LORA_TARGETS = {
    "roberta": ["query", "key", "value", "dense"],
    "bert": ["query", "key", "value"],
    "qwen2": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "mistral": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def _model_config(args):
    return AutoConfig.from_pretrained(args.model_name, cache_dir=args.cache_dir,
                                     revision=getattr(args, "model_revision", None))


def _model_dtype(name):
    return {
        "auto": "auto",
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def _target_modules(args, model_type):
    value = args.target_modules.strip()
    if value.lower() != "auto":
        modules = [name.strip() for name in value.split(",") if name.strip()]
        if not modules:
            raise ValueError("target_modules must contain at least one module name")
        return modules
    if model_type not in MODEL_TYPE_TO_LORA_TARGETS:
        supported = ", ".join(sorted(MODEL_TYPE_TO_LORA_TARGETS))
        raise ValueError(
            f"No automatic LoRA targets are configured for model_type={model_type!r}; "
            f"pass --target_modules explicitly. Built-in model types: {supported}"
        )
    return MODEL_TYPE_TO_LORA_TARGETS[model_type]


def load_tokenizer(args):
    config = _model_config(args)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        cache_dir=args.cache_dir,
        use_fast=True,
        revision=getattr(args, "model_revision", None),
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.sep_token_id is not None:
            tokenizer.pad_token = tokenizer.sep_token
        elif tokenizer.unk_token_id is not None:
            tokenizer.pad_token = tokenizer.unk_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    if is_generation_task(args.dataset):
        tokenizer.padding_side = "left"
    elif getattr(config, "model_type", None) == "qwen2":
        tokenizer.padding_side = "left"
    logger.info(
        "[Model] tokenizer model_type=%s padding_side=%s pad_token_id=%s",
        getattr(config, "model_type", "unknown"),
        tokenizer.padding_side,
        tokenizer.pad_token_id,
    )
    return tokenizer


def build_lora_model(args, tokenizer=None):
    model_config = _model_config(args)
    model_type = getattr(model_config, "model_type", "unknown")
    common_kwargs = {
        "cache_dir": args.cache_dir,
        "torch_dtype": _model_dtype(args.torch_dtype),
        "revision": getattr(args, "model_revision", None),
    }
    if is_generation_task(args.dataset):
        if model_type in {"roberta", "bert", "albert", "distilbert"}:
            raise ValueError(
                f"model_type={model_type!r} is encoder-only and cannot run SAMSum; "
                "use a causal language model such as Qwen/Qwen2.5-1.5B"
            )
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            **common_kwargs,
        )
        task_type = "CAUSAL_LM"
        base_model.config.use_cache = False
    else:
        base_model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=get_num_labels(args.dataset),
            **common_kwargs,
        )
        task_type = "SEQ_CLS"

    if tokenizer is not None:
        if len(tokenizer) != base_model.get_input_embeddings().num_embeddings:
            base_model.resize_token_embeddings(len(tokenizer))
        base_model.config.pad_token_id = tokenizer.pad_token_id

    target_modules = _target_modules(args, model_type)
    logger.info(
        "[Model] model_type=%s task_type=%s dtype=%s LoRA_targets=%s",
        model_type,
        task_type,
        args.torch_dtype,
        target_modules,
    )
    config = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=task_type,
    )
    return get_peft_model(base_model, config)


def freeze_non_lora_parameters(model):
    for parameter in model.parameters():
        parameter.requires_grad = False
    for name, parameter in model.named_parameters():
        if "lora_A" in name or "lora_B" in name or "lora_a" in name or "lora_b" in name:
            parameter.requires_grad = True


def get_lora_parameter_names(model):
    names_a = []
    names_b = []
    for name, _ in model.named_parameters():
        if "lora_A" in name or "lora_a" in name:
            names_a.append(name)
        elif "lora_B" in name or "lora_b" in name:
            names_b.append(name)
    return names_a, names_b


def initialize_parameter_metadata(model, matrix_type):
    token = "lora_A" if matrix_type == "A" else "lora_B"
    token_lower = "lora_a" if matrix_type == "A" else "lora_b"
    metadata = []
    total_length = 0
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (token in name or token_lower in name):
            metadata.append({
                "name": name,
                "shape": parameter.shape,
                "length": parameter.numel(),
            })
            total_length += parameter.numel()
    if not metadata:
        raise RuntimeError(f"No trainable LoRA {matrix_type} parameters were found")
    return metadata, total_length
