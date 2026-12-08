import argparse

import torch


SUPPORTED_DATASETS = [
    "mnli",
    "qnli",
    "sst2",
    "qqp",
    "mrpc",
    "rte",
    "wnli",
    "cola",
    "stsb",
    "imdb",
    "samsum",
    "dolly",
]


def get_config():
    parser = argparse.ArgumentParser(
        "LSFT: public LoRA subspace extraction and private subspace optimization"
    )
    parser.add_argument(
        "--mode",
        choices=["stage1", "stage2", "all"],
        default="all",
        help="run extraction only, optimization only, or both stages sequentially",
    )

    # Common configuration.
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--cache_dir", type=str, default="../cache")
    parser.add_argument("--save_root", type=str, default="./saved_model")
    parser.add_argument("--log_root", type=str, default="./logs")
    parser.add_argument("--run_tag", type=str, default="")
    parser.add_argument("--model_name", type=str, default="FacebookAI/roberta-base")
    parser.add_argument("--model_revision", type=str, default=None)
    parser.add_argument(
        "--dataset",
        choices=SUPPORTED_DATASETS,
        default="sst2",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=None,
        help="maximum sequence length (default: 512 for SAMSum, 128 otherwise)",
    )
    parser.add_argument(
        "--max_prompt_length",
        type=int,
        default=None,
        help="maximum SAMSum prompt length within max_seq_length",
    )
    parser.add_argument(
        "--min_summary_tokens",
        type=int,
        default=32,
        help="minimum sequence budget reserved for a SAMSum target summary",
    )
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="debug-only cap on the original training split before public/private partitioning",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=0,
        help=(
            "loss/metric evaluation batch size; 0 follows the stage batch size, "
            "except SAMSum defaults to 1"
        ),
    )
    parser.add_argument(
        "--torch_dtype",
        choices=["auto", "float32", "float16", "bfloat16"],
        default="auto",
        help="model loading dtype; auto follows the checkpoint configuration",
    )

    # LoRA and subspace configuration shared by both stages.
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--r_sub", type=int, default=32)
    parser.add_argument(
        "--target_modules",
        type=str,
        default=None,
        help=(
            "comma-separated LoRA targets, or auto to infer them from the model "
            "type (default: auto for SAMSum, query/key/value/dense otherwise)"
        ),
    )
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # Stage 1: public-data trajectory extraction.
    parser.add_argument("--public_data_ratio", type=float, default=0.01)
    parser.add_argument(
        "--stage1_batch_size",
        type=int,
        default=None,
        help="Stage-1 batch size (default: 1 for SAMSum, 32 otherwise)",
    )
    parser.add_argument(
        "--stage1_gradient_accumulation_steps",
        type=int,
        default=1,
        help=(
            "number of Stage-1 micro-batches accumulated per optimizer step; "
            "effective batch size is stage1_batch_size times this value"
        ),
    )
    parser.add_argument("--stage1_epochs", type=int, default=5)
    parser.add_argument("--stage1_lr", type=float, default=1e-5)
    parser.add_argument("--stage1_weight_decay", type=float, default=0.01)
    parser.add_argument("--stage1_warmup_ratio", type=float, default=0.1)
    parser.add_argument(
        "--num_snapshots",
        "--snapshot_freq",
        dest="num_snapshots",
        type=int,
        default=32,
        help=(
            "exact number of Stage-1 snapshots captured after the initial "
            "pretrained snapshot; the last snapshot is always the final step"
        ),
    )
    parser.add_argument(
        "--svd_method",
        choices=["randomized", "exact"],
        default="randomized",
    )
    parser.add_argument("--svd_oversample", type=int, default=8)
    parser.add_argument("--svd_niter", type=int, default=5)

    # Stage 2: private optimization in theta coordinates.
    parser.add_argument("--stage2_batch_size", type=int, default=32)
    parser.add_argument("--stage2_epochs", type=int, default=1)
    parser.add_argument("--stage2_eval_final_only", type=int, choices=[0, 1], default=0,
                        help="evaluate only the final private epoch; privacy is recorded every epoch")
    parser.add_argument("--stage2_lr", type=float, default=1e-3)
    parser.add_argument("--stage2_weight_decay", type=float, default=0.01)
    parser.add_argument("--stage2_warmup_ratio", type=float, default=0.1)
    parser.add_argument("--theta_init_norm", type=float, default=1e-6)
    parser.add_argument("--clip_norm", type=float, default=0.1)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--log_every", type=int, default=100)

    # Generation evaluation (currently used by SAMSum).
    parser.add_argument("--generation_eval_batch_size", type=int, default=None)
    parser.add_argument("--eval_max_new_tokens", type=int, default=None)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--no_repeat_ngram_size", type=int, default=6)
    parser.add_argument("--dolly_data_path", type=str)
    parser.add_argument("--ifeval_data_path", type=str)
    parser.add_argument("--ifeval_code_dir", type=str)
    parser.add_argument("--nltk_data_dir", type=str)
    parser.add_argument("--min_response_tokens", type=int, default=64)
    parser.add_argument(
        "--generation_eval_max_samples",
        type=int,
        default=None,
        help="optionally run SAMSum loss and generation evaluation on the first N examples",
    )

    # Required only when Stage 2 runs independently.
    parser.add_argument("--stage1_final_flat_A_path", type=str)
    parser.add_argument("--stage1_final_flat_B_path", type=str)
    parser.add_argument("--projection_A_path", type=str)
    parser.add_argument("--projection_B_path", type=str)
    parser.add_argument("--stage1_private_indices_path", type=str)

    args = parser.parse_args()
    if args.max_seq_length is None:
        args.max_seq_length = {"samsum": 512, "dolly": 1024}.get(args.dataset, 128)
    if args.max_prompt_length is None:
        args.max_prompt_length = 768 if args.dataset == "dolly" else 384
    if args.generation_eval_batch_size is None:
        args.generation_eval_batch_size = 8 if args.dataset == "dolly" else 1
    if args.eval_max_new_tokens is None:
        args.eval_max_new_tokens = 2048 if args.dataset == "dolly" else 128
    if args.stage1_batch_size is None:
        args.stage1_batch_size = {"samsum": 1, "dolly": 2}.get(args.dataset, 32)
    if args.stage1_batch_size <= 0:
        parser.error("--stage1_batch_size must be positive")
    if args.stage1_gradient_accumulation_steps <= 0:
        parser.error("--stage1_gradient_accumulation_steps must be positive")
    if args.target_modules is None:
        args.target_modules = (
            "auto" if args.dataset in {"samsum", "dolly"} else "query,key,value,dense"
        )
    if args.eval_batch_size < 0:
        parser.error("--eval_batch_size must be non-negative")
    if args.max_train_samples is not None and args.max_train_samples <= 1:
        parser.error("--max_train_samples must be greater than 1")
    if args.dataset == "samsum" and args.eval_batch_size == 0:
        args.eval_batch_size = 1
    if args.dataset == "dolly":
        for flag in ("dolly_data_path", "ifeval_data_path", "ifeval_code_dir", "nltk_data_dir"):
            if not getattr(args, flag):
                parser.error(f"Dolly/IFEval requires --{flag}")
        if args.max_seq_length <= 16 or args.max_prompt_length <= 8 or args.min_response_tokens <= 0:
            parser.error("Invalid Dolly sequence or response budget")
        if args.generation_eval_batch_size <= 0 or args.eval_max_new_tokens <= 0:
            parser.error("IFEval generation batch size and output length must be positive")
        if args.generation_eval_max_samples is not None:
            parser.error("Dolly requires the full 541-prompt IFEval evaluation")
        args.repetition_penalty = 1.0
        args.no_repeat_ngram_size = 0
    if args.dataset == "samsum":
        if args.max_seq_length <= 1:
            parser.error("SAMSum requires --max_seq_length greater than 1")
        if args.max_prompt_length <= 0:
            parser.error("SAMSum requires --max_prompt_length greater than 0")
        if args.min_summary_tokens <= 0:
            parser.error("SAMSum requires --min_summary_tokens greater than 0")
        if args.generation_eval_batch_size <= 0:
            parser.error("--generation_eval_batch_size must be positive")
        if args.eval_max_new_tokens <= 0:
            parser.error("--eval_max_new_tokens must be positive")
        if args.repetition_penalty <= 0:
            parser.error("--repetition_penalty must be positive")
        if args.no_repeat_ngram_size < 0:
            parser.error("--no_repeat_ngram_size must be non-negative")
        if (
            args.generation_eval_max_samples is not None
            and args.generation_eval_max_samples <= 0
        ):
            parser.error("--generation_eval_max_samples must be positive")
    if args.mode == "stage2":
        required = [
            "stage1_final_flat_A_path",
            "stage1_final_flat_B_path",
            "projection_A_path",
            "projection_B_path",
            "stage1_private_indices_path",
        ]
        missing = [name for name in required if not getattr(args, name)]
        if missing:
            parser.error(
                "--mode stage2 requires: "
                + ", ".join(f"--{name}" for name in missing)
            )
    return args
