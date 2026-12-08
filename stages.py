import logging
import math
import os

import torch
from opacus.accountants import RDPAccountant
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup, get_scheduler

from artifacts import (
    load_stage1_artifacts,
    save_stage1_artifacts,
    save_stage2_results,
    stage1_artifact_paths,
)
from data import build_stage1_data, build_stage2_data
from metrics import evaluate
from modeling import (
    build_lora_model,
    freeze_non_lora_parameters,
    get_lora_parameter_names,
    initialize_parameter_metadata,
    load_tokenizer,
)
from privacy import calculate_noise_multiplier, dp_theta_step
from subspace import SubspaceLoRAWrapper, build_subspace, flatten_lora_snapshot

logger = logging.getLogger("lsft")


def build_snapshot_steps(total_steps, num_snapshots):
    if total_steps <= 0:
        raise ValueError("total_steps must be positive")
    if num_snapshots <= 0:
        raise ValueError("num_snapshots must be positive")
    if num_snapshots > total_steps:
        raise ValueError(
            f"num_snapshots ({num_snapshots}) cannot exceed the number "
            f"of Stage-1 optimizer steps ({total_steps})"
        )
    steps = [
        math.ceil(index * total_steps / num_snapshots)
        for index in range(1, num_snapshots + 1)
    ]
    if len(set(steps)) != num_snapshots or steps[-1] != total_steps:
        raise RuntimeError("failed to construct exact Stage-1 snapshot schedule")
    return steps


def run_stage1(args):
    logger.info("[Stage 1] public subspace extraction started")
    tokenizer = load_tokenizer(args)
    model = build_lora_model(args, tokenizer=tokenizer).to(args.device)
    freeze_non_lora_parameters(model)
    names_a, names_b = get_lora_parameter_names(model)
    if not names_a or not names_b:
        raise RuntimeError("No LoRA A/B parameters were found")

    train_loader, eval_loaders, partition = build_stage1_data(args, tokenizer)
    logger.info(
        f"[Partition] total={partition['total_size']} public={partition['public_size']} "
        f"private={partition['private_size']}"
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.stage1_lr,
        weight_decay=args.stage1_weight_decay,
    )
    optimizer_steps_per_epoch = math.ceil(
        len(train_loader) / args.stage1_gradient_accumulation_steps
    )
    total_steps = optimizer_steps_per_epoch * args.stage1_epochs
    if total_steps <= 0:
        raise ValueError("Stage 1 needs at least one optimizer step")
    effective_batch_size = (
        args.stage1_batch_size * args.stage1_gradient_accumulation_steps
    )
    logger.info(
        f"[Stage 1] physical_batch_size={args.stage1_batch_size} "
        f"gradient_accumulation_steps={args.stage1_gradient_accumulation_steps} "
        f"effective_batch_size={effective_batch_size} "
        f"optimizer_steps_per_epoch={optimizer_steps_per_epoch} "
        f"total_optimizer_steps={total_steps}"
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.stage1_warmup_ratio),
        num_training_steps=total_steps,
    )
    capture_steps = build_snapshot_steps(total_steps, args.num_snapshots)

    initial_a, initial_b = flatten_lora_snapshot(model, names_a, names_b)
    trajectory_a = [initial_a]
    trajectory_b = [initial_b]
    snapshot_steps = [0]
    loss_trace = []
    eval_history = []
    global_step = 0
    next_capture_index = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.stage1_epochs):
        model.train()
        progress = tqdm(
            train_loader,
            desc=f"Stage 1 epoch {epoch + 1}/{args.stage1_epochs}",
            dynamic_ncols=True,
            disable=os.environ.get("LSFT_DISABLE_PROGRESS") == "1",
        )
        accumulated_loss = 0.0
        num_micro_batches = len(train_loader)
        for batch_index, batch in enumerate(progress):
            batch = {key: value.to(args.device) for key, value in batch.items()}
            loss = model(**batch).loss
            window_start = (
                batch_index // args.stage1_gradient_accumulation_steps
            ) * args.stage1_gradient_accumulation_steps
            accumulation_window_size = min(
                args.stage1_gradient_accumulation_steps,
                num_micro_batches - window_start,
            )
            (loss / accumulation_window_size).backward()
            accumulated_loss += float(loss.detach().item()) / accumulation_window_size

            should_update = (
                (batch_index + 1) % args.stage1_gradient_accumulation_steps == 0
                or batch_index + 1 == num_micro_batches
            )
            if not should_update:
                progress.set_postfix(
                    loss=f"{loss.item():.4f}",
                    optimizer_step=global_step,
                    snapshots=len(trajectory_a),
                    refresh=False,
                )
                continue

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            global_step += 1
            loss_trace.append(accumulated_loss)
            accumulated_loss = 0.0
            if (
                next_capture_index < len(capture_steps)
                and global_step == capture_steps[next_capture_index]
            ):
                flat_a, flat_b = flatten_lora_snapshot(model, names_a, names_b)
                trajectory_a.append(flat_a)
                trajectory_b.append(flat_b)
                snapshot_steps.append(global_step)
                next_capture_index += 1
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                optimizer_step=global_step,
                snapshots=len(trajectory_a),
                refresh=False,
            )

        # Full IFEval is generated once, at the final public epoch.
        if args.dataset != "dolly" or epoch + 1 == args.stage1_epochs:
            evaluation = evaluate(
                model, eval_loaders, args.device, args.dataset, tokenizer=tokenizer, args=args,
            )
            eval_history.append({"epoch": epoch + 1, **evaluation})
            logger.info(f"[Stage 1 Eval] epoch={epoch + 1} metrics={evaluation}")

    if next_capture_index != args.num_snapshots or snapshot_steps[-1] != global_step:
        raise RuntimeError("Stage 1 did not capture the requested final snapshot schedule")

    projection_a = build_subspace(
        trajectory_a,
        args.r_sub,
        args.svd_method,
        args.svd_niter,
        args.svd_oversample,
        args.seed,
    )
    projection_b = build_subspace(
        trajectory_b,
        args.r_sub,
        args.svd_method,
        args.svd_niter,
        args.svd_oversample,
        args.seed,
    )
    training_metadata = {
        "loss_trace_tail": loss_trace[-min(50, len(loss_trace)):],
        "num_optimizer_steps": global_step,
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "stage1_effective_batch_size": effective_batch_size,
        "num_captured_snapshots": args.num_snapshots,
        "num_trajectory_points": len(trajectory_a),
        "snapshot_steps": snapshot_steps,
        "stage1_eval": eval_history[-1],
        "stage1_eval_history": eval_history,
    }
    artifact_directory = save_stage1_artifacts(
        args,
        trajectory_a,
        trajectory_b,
        projection_a,
        projection_b,
        partition,
        training_metadata,
    )
    logger.info(f"[Stage 1] artifacts saved to {artifact_directory}")
    return artifact_directory


def run_stage2(args, artifact_paths):
    logger.info("[Stage 2] private subspace optimization started")
    artifacts = load_stage1_artifacts(args, artifact_paths)
    partition = artifacts["partition"]
    logger.info(
        f"[Partition] total={partition['total_size']} public={partition['public_size']} "
        f"private={partition['private_size']} ratio={partition['public_data_ratio']}"
    )

    tokenizer = load_tokenizer(args)
    model = build_lora_model(args, tokenizer=tokenizer)
    train_loader, eval_loaders = build_stage2_data(args, tokenizer, partition)
    metadata_a, _ = initialize_parameter_metadata(model, "A")
    metadata_b, _ = initialize_parameter_metadata(model, "B")
    wrapper = SubspaceLoRAWrapper(
        model=model,
        projection_paths={
            "A": artifact_paths["projection_A"],
            "B": artifact_paths["projection_B"],
        },
        delta_flat_a=artifacts["delta_A"],
        delta_flat_b=artifacts["delta_B"],
        parameter_metadata={"A": metadata_a, "B": metadata_b},
        theta_init_norm=args.theta_init_norm,
        device=args.device,
    )

    steps_per_epoch = math.ceil(
        train_loader.dataset_size / train_loader.expected_batch_size
    )
    total_steps = steps_per_epoch * args.stage2_epochs
    if total_steps <= 0:
        raise ValueError("Stage 2 needs at least one optimizer step")
    noise_multiplier = calculate_noise_multiplier(
        args.epsilon,
        args.delta,
        train_loader.sample_rate,
        total_steps,
    )
    accountant = RDPAccountant()
    logger.info(
        f"[DP] sampling=poisson accountant=rdp q={train_loader.sample_rate:.8f} "
        f"sigma={noise_multiplier:.6f} steps={total_steps}"
    )

    optimizer = torch.optim.AdamW(
        wrapper.trainable_parameters(),
        lr=args.stage2_lr,
        weight_decay=args.stage2_weight_decay,
    )
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=int(total_steps * args.stage2_warmup_ratio),
        num_training_steps=total_steps,
    )
    history = {"train_loss": [], "eval": [], "privacy": []}
    final_eval = None
    global_step = 0
    progress = tqdm(
        total=total_steps,
        desc="Stage 2",
        dynamic_ncols=True,
        disable=os.environ.get("LSFT_DISABLE_PROGRESS") == "1",
    )

    for epoch in range(args.stage2_epochs):
        wrapper.train()
        for _ in range(steps_per_epoch):
            batch = train_loader.get_batch(global_step)
            optimizer.zero_grad(set_to_none=True)
            stats = dp_theta_step(
                wrapper,
                batch,
                noise_multiplier,
                args.clip_norm,
                train_loader.expected_batch_size,
                trim_padding=args.dataset == "dolly",
            )
            optimizer.step()
            scheduler.step()
            accountant.step(
                noise_multiplier=float(noise_multiplier),
                sample_rate=train_loader.sample_rate,
            )
            history["train_loss"].append(stats["loss"])
            progress.update(1)
            progress.set_postfix(
                epoch=f"{epoch + 1}/{args.stage2_epochs}",
                batch=stats["actual_batch_size"],
                loss=f"{stats['loss']:.4f}" if stats["loss"] is not None else "empty",
                refresh=False,
            )
            global_step += 1

            if args.log_every > 0 and global_step % args.log_every == 0:
                logger.info(f"[Stage 2 Grad] step={global_step} stats={stats}")

        epsilon_now = float(accountant.get_epsilon(delta=args.delta))
        if args.dataset == "dolly":
            # Preserve the completed DP update before expensive generation.
            torch.save({"theta_A": wrapper.theta_A.detach().cpu(),
                        "theta_B": wrapper.theta_B.detach().cpu(), "seed": args.seed,
                        "artifact_paths": artifact_paths, "step": global_step,
                        "epsilon": epsilon_now, "delta": args.delta},
                       os.path.join(args.log_root, f"theta_before_ifeval_{args.run_tag}_seed_{args.seed}.pt"))
        history["privacy"].append({
            "epoch": epoch + 1,
            "step": global_step,
            "epsilon": epsilon_now,
            "delta": float(args.delta),
        })
        if getattr(args, "stage2_eval_final_only", 0) and epoch + 1 < args.stage2_epochs:
            logger.info(
                f"[Stage 2 Epoch] epoch={epoch + 1} step={global_step} "
                f"epsilon={epsilon_now:.6f} delta={args.delta} evaluation=final_epoch_only"
            )
            continue
        final_eval = evaluate(
            wrapper,
            eval_loaders,
            args.device,
            args.dataset,
            tokenizer=tokenizer,
            args=args,
        )
        history["eval"].append({"epoch": epoch + 1, **final_eval})
        logger.info(
            f"[Stage 2 Eval] epoch={epoch + 1} metrics={final_eval} "
            f"epsilon={epsilon_now:.6f} delta={args.delta}"
        )

    progress.close()
    result_directory = save_stage2_results(
        args,
        final_eval,
        history,
        partition["public_data_ratio"],
    )
    if args.dataset == "dolly":
        torch.save({"theta_A": wrapper.theta_A.detach().cpu(),
                    "theta_B": wrapper.theta_B.detach().cpu(),
                    "seed": args.seed, "artifact_paths": artifact_paths,
                    "final_privacy": history["privacy"][-1]},
                   os.path.join(result_directory, "theta_checkpoint.pt"))
    logger.info(f"[Stage 2] results saved to {result_directory}")
    return result_directory, final_eval


def paths_for_artifact_directory(directory):
    return stage1_artifact_paths(directory)
