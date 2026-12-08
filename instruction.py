"""Dolly response-only training and the pinned official IFEval strict scorer."""

from contextlib import contextmanager
import json
import logging
from pathlib import Path
import random
import sys
import time

import torch

logger = logging.getLogger("lsft")


def dolly_prompt(instruction, context=""):
    text = "### Instruction:\n" + instruction
    if context:
        text += "\n\n### Input:\n" + context
    return text + "\n\n### Response:\n"


def load_dolly(args):
    from datasets import load_dataset

    train = load_dataset("json", data_files=args.dolly_data_path,
                         cache_dir=args.cache_dir, split="train")
    examples = [json.loads(line) for line in Path(args.ifeval_data_path).read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if (len(examples) != 541 or len({x["key"] for x in examples}) != 541
            or len({x["prompt"] for x in examples}) != 541):
        raise ValueError("IFEval requires all 541 unique, unmodified prompts")
    return {"train": train, "validation": examples}


def encode_dolly(example, tokenizer, args):
    prompt = dolly_prompt(example["instruction"], example.get("context", ""))
    marker = "\n\n### Response:\n"
    body = prompt[:-len(marker)]
    marker_ids = tokenizer(marker, add_special_tokens=False)["input_ids"]
    response_ids = tokenizer(example["response"], add_special_tokens=False)["input_ids"]
    if not response_ids:
        raise ValueError("Dolly contains an empty response target")
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    reserved = min(len(response_ids), args.min_response_tokens)
    prompt_budget = min(args.max_prompt_length, args.max_seq_length - reserved - len(eos))
    if prompt_budget <= len(marker_ids):
        raise ValueError("The sequence budget cannot preserve the response marker")
    body_ids = tokenizer(body, add_special_tokens=False)["input_ids"]
    prompt_ids = body_ids[:prompt_budget - len(marker_ids)] + marker_ids
    response_ids = response_ids[:args.max_seq_length - len(prompt_ids) - len(eos)]
    if not response_ids:
        raise ValueError("Dolly preprocessing removed the entire response")
    tokens = prompt_ids + response_ids + eos
    return {"input_ids": tokens, "attention_mask": [1] * len(tokens),
            "labels": [-100] * len(prompt_ids) + response_ids + eos}


def tokenize_dolly(raw, tokenizer, args):
    train = raw["train"].map(lambda example: encode_dolly(example, tokenizer, args),
                             remove_columns=raw["train"].column_names,
                             load_from_cache_file=False)
    return {"train": train, "validation": raw["validation"]}


@contextmanager
def materialized_generation_model(model):
    """Apply theta once for generation, then restore the original frozen LoRA."""
    if not hasattr(model, "projection_matrix_A"):
        yield model
        return
    parameters = dict(model.model.named_parameters())
    backups = {}
    try:
        with torch.no_grad():
            for kind in ("A", "B"):
                adjustment = model._adjustment(kind)
                mapping = model.indices_a if kind == "A" else model.indices_b
                for name, item in mapping.items():
                    parameter = parameters[name]
                    backups[name] = parameter.detach().clone()
                    parameter.add_(adjustment[item["start"]:item["end"]].reshape(item["shape"]))
        yield model.model
    finally:
        with torch.no_grad():
            for name, original in backups.items():
                parameters[name].copy_(original)


def strict_scores(inputs, responses, evaluation_lib):
    if len(inputs) != 541 or len(responses) != 541:
        raise ValueError("Strict scoring requires exactly 541 responses")
    if set(responses) != {example.prompt for example in inputs}:
        raise ValueError("IFEval prompt/response alignment mismatch")
    outputs = [evaluation_lib.test_instruction_following_strict(example, responses)
               for example in inputs]
    instruction_count = sum(len(output.follow_instruction_list) for output in outputs)
    if not instruction_count:
        raise ValueError("IFEval has no instructions")
    return {
        "n": len(outputs), "instruction_n": instruction_count,
        "strict_prompt_accuracy": sum(x.follow_all_instructions for x in outputs) / len(outputs),
        "strict_instruction_accuracy": sum(sum(x.follow_instruction_list) for x in outputs) / instruction_count,
    }, outputs


@torch.no_grad()
def evaluate_ifeval(model, examples, device, tokenizer, args):
    import nltk
    from langdetect import DetectorFactory
    from transformers import GenerationConfig

    sys.path.insert(0, str(Path(args.ifeval_code_dir).resolve()))
    from instruction_following_eval import evaluation_lib

    nltk.data.path.insert(0, args.nltk_data_dir)
    DetectorFactory.seed = 0
    if args.generation_eval_max_samples is not None:
        raise ValueError("Dolly experiments always evaluate the complete 541-prompt IFEval")
    if len(examples) != 541:
        raise ValueError("IFEval prompt count changed")
    inputs = [evaluation_lib.InputExample(**example) for example in examples]
    generation = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=args.eval_max_new_tokens,
        use_cache=True, repetition_penalty=1.0, no_repeat_ngram_size=0,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model.eval()
    started = time.monotonic()
    responses, records = {}, []
    batch_size = args.generation_eval_batch_size
    with materialized_generation_model(model) as generation_model:
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            wrapped = [dolly_prompt(example["prompt"]) for example in batch]
            encoded = tokenizer(wrapped, padding=True, truncation=False, return_tensors="pt")
            width = encoded["input_ids"].shape[1]
            context_limit = generation_model.config.max_position_embeddings
            if width + args.eval_max_new_tokens > context_limit:
                raise ValueError("IFEval input exceeds the model context; prompts are never truncated")
            encoded = {key: value.to(device) for key, value in encoded.items()}
            generated = generation_model.generate(**encoded, generation_config=generation)
            new_tokens = generated[:, width:]
            texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)
            for example, text, tokens in zip(batch, texts, new_tokens.tolist()):
                # Preserve whitespace and formatting for the official strict checks.
                responses[example["prompt"]] = text
                hit_limit = len(tokens) == args.eval_max_new_tokens and tokenizer.eos_token_id not in tokens
                records.append({"key": example["key"], "prompt": example["prompt"],
                                "response": text, "hit_generation_limit": hit_limit})
            logger.info("[IFEval Generate] completed=%d/541 elapsed_seconds=%.1f",
                        len(records), time.monotonic() - started)
    random_state = random.getstate()
    try:
        random.seed(0)
        scores, outputs = strict_scores(inputs, responses, evaluation_lib)
    finally:
        random.setstate(random_state)
    for record, output in zip(records, outputs):
        record["follow_all_instructions"] = output.follow_all_instructions
        record["follow_instruction_list"] = output.follow_instruction_list
    call = getattr(args, "_ifeval_call", 0) + 1
    args._ifeval_call = call
    path = Path(args.log_root) / f"ifeval_{args.mode}_{args.run_tag}_seed_{args.seed}_call_{call}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    temporary.replace(path)
    scores.update(generation_seconds=time.monotonic() - started,
                  generation_limit_hits=sum(x["hit_generation_limit"] for x in records),
                  responses_file=str(path), max_new_tokens=args.eval_max_new_tokens,
                  decoding="greedy", repetition_penalty=1.0, no_repeat_ngram_size=0)
    logger.info("[IFEval Strict] metrics=%s", scores)
    return {"splits": {"ifeval": scores}, "main_metric": scores["strict_prompt_accuracy"]}
