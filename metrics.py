import logging
import os
import re
from collections import Counter

import torch
from tqdm import tqdm

from common import is_generation_task

logger = logging.getLogger("lsft")


def _binary_f1(predictions, labels):
    true_positive = ((predictions == 1) & (labels == 1)).sum().item()
    false_positive = ((predictions == 1) & (labels == 0)).sum().item()
    false_negative = ((predictions == 0) & (labels == 1)).sum().item()
    denominator = 2 * true_positive + false_positive + false_negative
    return 0.0 if denominator == 0 else (2 * true_positive) / denominator


def _evaluate_classification(model, eval_loaders, device, task_name):
    result = {"splits": {}, "main_metric": None}

    for split, loader in eval_loaders.items():
        predictions_all = []
        labels_all = []
        total_loss = 0.0
        total = 0

        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            labels = batch["labels"]
            predictions = (
                outputs.logits.squeeze(-1)
                if task_name == "stsb"
                else outputs.logits.argmax(dim=-1)
            )
            predictions_all.append(predictions.detach().cpu())
            labels_all.append(labels.detach().cpu())
            total_loss += float(outputs.loss.item()) * labels.shape[0]
            total += labels.shape[0]

        predictions = torch.cat(predictions_all)
        labels = torch.cat(labels_all)
        split_metrics = {
            "loss": total_loss / max(total, 1),
            "n": int(total),
        }

        if task_name == "stsb":
            pred_centered = predictions.float() - predictions.float().mean()
            label_centered = labels.float() - labels.float().mean()
            denominator = pred_centered.norm() * label_centered.norm()
            split_metrics["pearson"] = (
                0.0
                if denominator.item() == 0
                else float((pred_centered @ label_centered / denominator).item())
            )
        else:
            split_metrics["accuracy"] = float(
                (predictions == labels).float().mean().item()
            )
            if task_name == "qqp":
                split_metrics["f1"] = float(_binary_f1(predictions, labels))
        result["splits"][split] = split_metrics

    if task_name == "mnli":
        result["main_metric"] = sum(
            values["accuracy"] for values in result["splits"].values()
        ) / len(result["splits"])
    elif task_name == "qqp":
        values = result["splits"]["validation"]
        result["main_metric"] = (values["accuracy"] + values["f1"]) / 2
    elif task_name == "stsb":
        result["main_metric"] = result["splits"]["validation"]["pearson"]
    else:
        result["main_metric"] = next(iter(result["splits"].values()))["accuracy"]
    return result


def _rouge_tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngram_counts(tokens, size):
    if len(tokens) < size:
        return Counter()
    return Counter(
        tuple(tokens[index:index + size])
        for index in range(len(tokens) - size + 1)
    )


def _overlap_f1(prediction_counts, reference_counts):
    overlap = sum((prediction_counts & reference_counts).values())
    prediction_total = sum(prediction_counts.values())
    reference_total = sum(reference_counts.values())
    if prediction_total == 0 or reference_total == 0 or overlap == 0:
        return 0.0
    precision = overlap / prediction_total
    recall = overlap / reference_total
    return 2 * precision * recall / (precision + recall)


def _lcs_length(left, right):
    if len(left) < len(right):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    return previous[-1]


def _rouge_scores(predictions, references):
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    if not predictions:
        return totals
    for prediction, reference in zip(predictions, references):
        prediction_tokens = _rouge_tokens(prediction)
        reference_tokens = _rouge_tokens(reference)
        totals["rouge1"] += _overlap_f1(
            _ngram_counts(prediction_tokens, 1),
            _ngram_counts(reference_tokens, 1),
        )
        totals["rouge2"] += _overlap_f1(
            _ngram_counts(prediction_tokens, 2),
            _ngram_counts(reference_tokens, 2),
        )
        if prediction_tokens and reference_tokens:
            overlap = _lcs_length(prediction_tokens, reference_tokens)
            precision = overlap / len(prediction_tokens)
            recall = overlap / len(reference_tokens)
            totals["rougeL"] += (
                0.0
                if overlap == 0
                else 2 * precision * recall / (precision + recall)
            )
    return {name: value / len(predictions) for name, value in totals.items()}


def _apply_repetition_penalty(logits, histories, penalty):
    if penalty == 1.0:
        return logits
    for batch_index, history in enumerate(histories):
        if not history:
            continue
        token_ids = torch.tensor(
            sorted(set(history)),
            dtype=torch.long,
            device=logits.device,
        )
        selected = logits[batch_index, token_ids]
        logits[batch_index, token_ids] = torch.where(
            selected < 0,
            selected * penalty,
            selected / penalty,
        )
    return logits


def _banned_ngram_tokens(history, size):
    if size <= 0 or len(history) + 1 < size:
        return []
    if size == 1:
        return list(set(history))
    prefix = tuple(history[-(size - 1):])
    banned = []
    for index in range(len(history) - size + 1):
        if tuple(history[index:index + size - 1]) == prefix:
            banned.append(history[index + size - 1])
    return banned


@torch.no_grad()
def _greedy_generate(model, input_ids, attention_mask, args, tokenizer):
    histories = [
        row[mask.bool()].tolist()
        for row, mask in zip(input_ids, attention_mask)
    ]
    batch_size = int(input_ids.shape[0])
    finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
    generated_steps = []
    past_key_values = None
    current_input_ids = input_ids

    for _ in range(int(args.eval_max_new_tokens)):
        outputs = model(
            input_ids=current_input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits = outputs.logits[:, -1, :].float().clone()
        logits = _apply_repetition_penalty(
            logits,
            histories,
            float(args.repetition_penalty),
        )
        if args.no_repeat_ngram_size > 0:
            for batch_index, history in enumerate(histories):
                banned = _banned_ngram_tokens(history, int(args.no_repeat_ngram_size))
                if banned:
                    logits[batch_index, banned] = -torch.inf

        next_tokens = logits.argmax(dim=-1)
        previously_finished = finished.clone()
        if tokenizer.pad_token_id is not None:
            next_tokens = torch.where(
                previously_finished,
                torch.full_like(next_tokens, tokenizer.pad_token_id),
                next_tokens,
            )
        generated_steps.append(next_tokens)
        for index, token in enumerate(next_tokens.tolist()):
            if not previously_finished[index]:
                histories[index].append(token)

        if tokenizer.eos_token_id is not None:
            finished |= next_tokens.eq(tokenizer.eos_token_id)
        if bool(finished.all()):
            break

        attention_mask = torch.cat(
            [attention_mask, (~previously_finished).long().unsqueeze(1)],
            dim=1,
        )
        current_input_ids = next_tokens.unsqueeze(1)
        past_key_values = outputs.past_key_values

    if not generated_steps:
        return torch.empty(
            (batch_size, 0),
            dtype=torch.long,
            device=input_ids.device,
        )
    return torch.stack(generated_steps, dim=1)


@torch.no_grad()
def _generation_loss(model, loader, device, max_examples=None):
    weighted_loss = 0.0
    target_tokens = 0
    processed_examples = 0
    for batch in loader:
        if max_examples is not None:
            remaining = int(max_examples) - processed_examples
            if remaining <= 0:
                break
            batch_size = int(batch["input_ids"].shape[0])
            if batch_size > remaining:
                batch = {
                    key: value[:remaining] if torch.is_tensor(value) else value
                    for key, value in batch.items()
                }
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        valid_tokens = int(batch["labels"][:, 1:].ne(-100).sum().item())
        weighted_loss += float(outputs.loss.item()) * valid_tokens
        target_tokens += valid_tokens
        processed_examples += int(batch["input_ids"].shape[0])
    return weighted_loss / max(target_tokens, 1)


@torch.no_grad()
def _evaluate_samsum(model, eval_loaders, device, tokenizer, args):
    if tokenizer is None or args is None:
        raise ValueError("SAMSum evaluation requires tokenizer and args")
    result = {"splits": {}, "main_metric": None}
    for split, loader in eval_loaders.items():
        dataset = loader.dataset
        sample_count = len(dataset)
        if args.generation_eval_max_samples is not None:
            sample_count = min(sample_count, int(args.generation_eval_max_samples))
        loss = _generation_loss(
            model,
            loader,
            device,
            max_examples=sample_count,
        )

        predictions = []
        references = []
        batch_size = int(args.generation_eval_batch_size)
        starts = range(0, sample_count, batch_size)
        for start in tqdm(
            starts,
            desc=f"Generate {split}",
            dynamic_ncols=True,
            disable=os.environ.get("LSFT_DISABLE_PROGRESS") == "1",
        ):
            examples = dataset[start:min(start + batch_size, sample_count)]
            prompts = examples["prompt_text"]
            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_prompt_length,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            generated = _greedy_generate(
                model,
                encoded["input_ids"],
                encoded["attention_mask"],
                args,
                tokenizer,
            )
            predictions.extend(
                text.strip()
                for text in tokenizer.batch_decode(generated, skip_special_tokens=True)
            )
            references.extend(text.strip() for text in examples["reference_text"])

        split_metrics = {
            "loss": loss,
            "n": int(len(dataset)),
            "generation_n": int(sample_count),
            **_rouge_scores(predictions, references),
        }
        for index in range(min(2, len(predictions))):
            logger.info(
                "[SAMSum Preview] split=%s index=%d prediction=%r reference=%r",
                split,
                index,
                predictions[index],
                references[index],
            )
        result["splits"][split] = split_metrics
    result["main_metric"] = next(iter(result["splits"].values()))["rougeL"]
    return result


@torch.no_grad()
def evaluate(model, eval_loaders, device, task_name, tokenizer=None, args=None):
    model.eval()
    if task_name == "dolly":
        from instruction import evaluate_ifeval
        return evaluate_ifeval(model, eval_loaders["ifeval"], device, tokenizer, args)
    if is_generation_task(task_name):
        return _evaluate_samsum(model, eval_loaders, device, tokenizer, args)
    return _evaluate_classification(model, eval_loaders, device, task_name)
