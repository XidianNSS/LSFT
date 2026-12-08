import gc
import logging
import shlex
from pathlib import Path

import torch

from artifacts import stage1_artifact_paths
from common import configure_compact_library_output, set_seed, setup_logger
from config import get_config
from stages import run_stage1, run_stage2


def _paths_from_args(args):
    return {
        "final_flat_A": args.stage1_final_flat_A_path,
        "final_flat_B": args.stage1_final_flat_B_path,
        "projection_A": args.projection_A_path,
        "projection_B": args.projection_B_path,
        "private_indices": args.stage1_private_indices_path,
    }


def _release_accelerator_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _resolve_runtime_paths(args):
    project_directory = Path(__file__).resolve().parent.parent
    for name in ("cache_dir", "save_root", "log_root", "dolly_data_path", "ifeval_data_path",
                 "ifeval_code_dir", "nltk_data_dir"):
        if not getattr(args, name, None):
            continue
        path = Path(getattr(args, name)).expanduser()
        if not path.is_absolute():
            path = project_directory / path
        setattr(args, name, str(path.resolve()))


def main():
    args = get_config()
    _resolve_runtime_paths(args)
    configure_compact_library_output()
    logger = setup_logger(args)

    if args.mode in {"stage1", "all"}:
        set_seed(args.seed)
        artifact_directory = run_stage1(args)
        artifact_paths = stage1_artifact_paths(artifact_directory)
        args.stage1_final_flat_A_path = artifact_paths["final_flat_A"]
        args.stage1_final_flat_B_path = artifact_paths["final_flat_B"]
        args.projection_A_path = artifact_paths["projection_A"]
        args.projection_B_path = artifact_paths["projection_B"]
        args.stage1_private_indices_path = artifact_paths["private_indices"]

        logger.info("----- Standalone Stage 2 command -----")
        sample_limit_option = (
            f"--max_train_samples {args.max_train_samples} "
            if args.max_train_samples is not None
            else ""
        )
        generation_limit_option = (
            f"--generation_eval_max_samples {args.generation_eval_max_samples} "
            if args.generation_eval_max_samples is not None
            else ""
        )
        instruction_options = ""
        if args.dataset == "dolly":
            instruction_options = "".join(
                f"--{name} {shlex.quote(str(getattr(args, name)))} "
                for name in ("dolly_data_path", "ifeval_data_path", "ifeval_code_dir", "nltk_data_dir",
                             "min_response_tokens", "model_revision", "stage2_eval_final_only")
                if getattr(args, name, None) is not None
            )
        logger.info(
            "python main/main.py --mode stage2 "
            f"--model_name {args.model_name} --dataset {args.dataset} "
            f"--seed {args.seed} --rank {args.rank} --r_sub {args.r_sub} "
            f"--target_modules {args.target_modules} "
            f"--lora_dropout {args.lora_dropout} "
            f"--max_seq_length {args.max_seq_length} "
            f"--max_prompt_length {args.max_prompt_length} "
            f"--min_summary_tokens {args.min_summary_tokens} "
            f"--torch_dtype {args.torch_dtype} "
            f"--eval_batch_size {args.eval_batch_size} "
            f"--generation_eval_batch_size {args.generation_eval_batch_size} "
            f"--eval_max_new_tokens {args.eval_max_new_tokens} "
            f"--repetition_penalty {args.repetition_penalty} "
            f"--no_repeat_ngram_size {args.no_repeat_ngram_size} "
            f"{sample_limit_option}"
            f"{generation_limit_option}"
            f"{instruction_options}"
            f"--stage1_final_flat_A_path {artifact_paths['final_flat_A']} "
            f"--stage1_final_flat_B_path {artifact_paths['final_flat_B']} "
            f"--projection_A_path {artifact_paths['projection_A']} "
            f"--projection_B_path {artifact_paths['projection_B']} "
            f"--stage1_private_indices_path {artifact_paths['private_indices']}"
        )
        logger.info("--------------------------------------")

        if args.mode == "stage1":
            logger.info("[DONE] Stage 1 completed")
            return
        _release_accelerator_memory()
    else:
        artifact_paths = _paths_from_args(args)

    # Resetting the seed makes all-mode Stage 2 equivalent to standalone Stage 2.
    set_seed(args.seed)
    run_stage2(args, artifact_paths)
    logger.info(f"[DONE] mode={args.mode} completed")


if __name__ == "__main__":
    main()
