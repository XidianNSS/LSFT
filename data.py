import logging

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

from common import is_generation_task

logger = logging.getLogger("lsft")


def load_raw_dataset(args):
    logger.info(f"[Data] loading dataset={args.dataset}")
    if args.dataset == "dolly":
        from instruction import load_dolly
        raw = load_dolly(args)
    elif args.dataset == "samsum":
        raw = load_dataset("knkarthick/samsum", cache_dir=args.cache_dir)
    elif args.dataset == "imdb":
        raw = load_dataset("imdb", cache_dir=args.cache_dir)
    else:
        raw = load_dataset("nyu-mll/glue", args.dataset, cache_dir=args.cache_dir)
    max_train_samples = getattr(args, "max_train_samples", None)
    if max_train_samples is not None:
        sample_count = min(int(max_train_samples), len(raw["train"]))
        raw["train"] = raw["train"].select(range(sample_count))
        logger.warning(
            "[Data] max_train_samples=%d is active; this is a debug subset, not a full experiment",
            sample_count,
        )
    return raw


def _text_keys(dataset_name):
    if dataset_name in {"sst2", "cola"}:
        return "sentence", None
    if dataset_name == "mnli":
        return "premise", "hypothesis"
    if dataset_name == "qqp":
        return "question1", "question2"
    if dataset_name == "qnli":
        return "question", "sentence"
    if dataset_name == "imdb":
        return "text", None
    return "sentence1", "sentence2"


def _build_samsum_prompt(dialogue):
    return (
        "You are a helpful assistant for dialogue summarization.\n\n"
        "### Dialogue:\n"
        f"{dialogue}\n\n"
        "### Summary:\n"
    )


def _encode_prompt_summary(tokenizer, prompt, summary, args):
    eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    summary_ids = tokenizer(summary, add_special_tokens=False)["input_ids"]
    reserved_summary = min(
        max(len(summary_ids), 1),
        int(args.min_summary_tokens),
    )
    prompt_budget = max(
        1,
        min(
            int(args.max_prompt_length),
            int(args.max_seq_length) - reserved_summary - len(eos_ids),
        ),
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"][:prompt_budget]
    summary_budget = int(args.max_seq_length) - len(prompt_ids) - len(eos_ids)
    summary_ids = summary_ids[:max(summary_budget, 0)]
    if not summary_ids:
        raise ValueError(
            "SAMSum preprocessing produced an empty summary target; increase "
            "max_seq_length or reduce max_prompt_length"
        )

    input_ids = prompt_ids + summary_ids + eos_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + summary_ids + eos_ids,
        "prompt_text": prompt,
        "reference_text": summary,
    }


class CausalLMDataCollator:
    """Pad token-level labels while ignoring text kept for generation evaluation."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        model_features = [
            {
                key: feature[key]
                for key in ("input_ids", "attention_mask")
                if key in feature
            }
            for feature in features
        ]
        batch = self.tokenizer.pad(model_features, return_tensors="pt")
        sequence_length = int(batch["input_ids"].shape[1])
        padded_labels = []
        for feature in features:
            labels = list(feature["labels"])
            padding = [-100] * (sequence_length - len(labels))
            if self.tokenizer.padding_side == "left":
                labels = padding + labels
            else:
                labels = labels + padding
            padded_labels.append(labels)
        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch


def _data_collator(tokenizer, args):
    if is_generation_task(args.dataset):
        return CausalLMDataCollator(tokenizer)
    return DataCollatorWithPadding(tokenizer=tokenizer)


def _tokenize_dataset(raw_dataset, tokenizer, args):
    if args.dataset == "dolly":
        from instruction import tokenize_dolly
        return tokenize_dolly(raw_dataset, tokenizer, args)
    if args.dataset == "samsum":
        def tokenize_samsum(examples):
            encoded = [
                _encode_prompt_summary(
                    tokenizer,
                    _build_samsum_prompt(dialogue),
                    summary,
                    args,
                )
                for dialogue, summary in zip(examples["dialogue"], examples["summary"])
            ]
            return {
                key: [item[key] for item in encoded]
                for key in encoded[0]
            }

        return raw_dataset.map(
            tokenize_samsum,
            batched=True,
            remove_columns=raw_dataset["train"].column_names,
        )

    key1, key2 = _text_keys(args.dataset)

    def tokenize(examples):
        if key2 is None:
            encoded = tokenizer(
                examples[key1],
                truncation=True,
                max_length=args.max_seq_length,
            )
        else:
            encoded = tokenizer(
                examples[key1],
                examples[key2],
                truncation=True,
                max_length=args.max_seq_length,
            )
        encoded["labels"] = examples["label"]
        return encoded

    return raw_dataset.map(
        tokenize,
        batched=True,
        remove_columns=raw_dataset["train"].column_names,
    )


def _eval_split_names(dataset_name):
    if dataset_name == "mnli":
        return ["validation_matched", "validation_mismatched"]
    if dataset_name == "imdb":
        return ["test"]
    return ["validation"]


def resolve_public_data_size(total_size, public_data_ratio):
    value = float(public_data_ratio)
    if total_size <= 0:
        raise ValueError("the training set is empty")
    if value <= 0:
        raise ValueError("public_data_ratio must be positive")
    if value < 1:
        return max(1, int(total_size * value))
    if value == 1:
        return total_size
    if not value.is_integer():
        raise ValueError(
            "public_data_ratio values greater than 1 must be positive integers"
        )
    public_size = int(value)
    if public_size > total_size:
        raise ValueError(
            f"requested {public_size} public samples, but the training set has only {total_size}"
        )
    return public_size


def partition_train_indices(total_size, public_data_ratio, seed):
    public_size = resolve_public_data_size(total_size, public_data_ratio)
    permutation = np.random.default_rng(seed).permutation(total_size).astype(np.int64)
    public_indices = permutation[:public_size]
    private_indices = permutation[public_size:]
    return {
        "total_size": int(total_size),
        "public_size": int(public_indices.size),
        "private_size": int(private_indices.size),
        "public_data_ratio": float(public_data_ratio),
        "partition_seed": int(seed),
        "public_indices": public_indices,
        "private_indices": private_indices,
    }


def _build_eval_loaders(processed, tokenizer, args, batch_size):
    if args.dataset == "dolly":
        return {"ifeval": processed["validation"]}
    collator = _data_collator(tokenizer, args)
    eval_batch_size = int(args.eval_batch_size) if args.eval_batch_size > 0 else batch_size
    return {
        split: DataLoader(
            processed[split],
            batch_size=eval_batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=args.num_workers,
            collate_fn=collator,
        )
        for split in _eval_split_names(args.dataset)
    }


def build_stage1_data(args, tokenizer):
    raw = load_raw_dataset(args)
    partition = partition_train_indices(
        len(raw["train"]),
        args.public_data_ratio,
        args.seed,
    )
    raw["train"] = raw["train"].select(partition["public_indices"].tolist())
    processed = _tokenize_dataset(raw, tokenizer, args)
    collator = _data_collator(tokenizer, args)
    train_loader = DataLoader(
        processed["train"],
        batch_size=args.stage1_batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.num_workers,
        collate_fn=collator,
        pin_memory=args.device.startswith("cuda"),
    )
    eval_loaders = _build_eval_loaders(
        processed,
        tokenizer,
        args,
        args.stage1_batch_size,
    )
    return train_loader, eval_loaders, partition


class PoissonBatchLoader:
    """Poisson batches matching the subsampling model used by the RDP accountant."""

    def __init__(self, dataset, tokenizer, args):
        self.dataset = dataset
        self.dataset_size = len(dataset)
        if not 0 < args.stage2_batch_size <= self.dataset_size:
            raise ValueError(
                f"stage2_batch_size must be in [1, {self.dataset_size}], "
                f"got {args.stage2_batch_size}"
            )
        self.expected_batch_size = int(args.stage2_batch_size)
        self.sample_rate = self.expected_batch_size / self.dataset_size
        self.seed = int(args.seed)
        self.device = args.device
        self.collator = _data_collator(tokenizer, args)

    def get_batch(self, step):
        # K~Binomial(N,q) followed by a uniform K-subset is equivalent to
        # independently including each record with probability q.
        rng = np.random.default_rng(self.seed + int(step))
        actual_size = int(rng.binomial(self.dataset_size, self.sample_rate))
        if actual_size == 0:
            return None
        indices = rng.choice(
            self.dataset_size,
            size=actual_size,
            replace=False,
        ).tolist()
        batch = self.collator([self.dataset[index] for index in indices])
        return {key: value.to(self.device) for key, value in batch.items()}


def build_stage2_data(args, tokenizer, partition):
    raw = load_raw_dataset(args)
    total_size = len(raw["train"])
    if total_size != int(partition["total_size"]):
        raise ValueError(
            f"training set size changed: Stage 1 saw {partition['total_size']}, "
            f"but Stage 2 sees {total_size}"
        )

    private_indices = np.asarray(partition["private_indices"], dtype=np.int64)
    if private_indices.ndim != 1:
        raise ValueError("private_indices must be one-dimensional")
    if private_indices.size == 0:
        raise ValueError(
            "Stage 2 has no private samples because Stage 1 used the full training set"
        )
    if private_indices.min() < 0 or private_indices.max() >= total_size:
        raise ValueError("private_indices contains an out-of-range index")

    raw["train"] = raw["train"].select(private_indices.tolist())
    processed = _tokenize_dataset(raw, tokenizer, args)
    train_loader = PoissonBatchLoader(processed["train"], tokenizer, args)
    eval_loaders = _build_eval_loaders(
        processed,
        tokenizer,
        args,
        args.stage2_batch_size,
    )
    return train_loader, eval_loaders
