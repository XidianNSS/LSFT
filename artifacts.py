import json
import os

import numpy as np


STAGE1_FILENAMES = {
    "final_flat_A": "final_flat_A.npy",
    "final_flat_B": "final_flat_B.npy",
    "projection_A": "projection_A.npy",
    "projection_B": "projection_B.npy",
    "private_indices": "private_indices.npy",
}


def stage1_artifact_paths(directory):
    return {
        key: os.path.join(directory, filename)
        for key, filename in STAGE1_FILENAMES.items()
    }


def save_stage1_artifacts(
    args,
    trajectory_a,
    trajectory_b,
    projection_a,
    projection_b,
    partition,
    training_metadata,
):
    public_spec = f"{args.public_data_ratio:g}".replace(".", "p")
    tag = f"_{args.run_tag}" if args.run_tag else ""
    directory = os.path.join(
        args.save_root,
        "stage1_artifacts",
        args.model_name.replace("/", "_"),
        args.dataset,
        f"rank{args.rank}_sub{args.r_sub}",
        f"public_{public_spec}",
        f"snapshots_{args.num_snapshots}",
        f"seed_{args.seed}{tag}",
    )
    os.makedirs(directory, exist_ok=True)

    trajectory_a = np.asarray(trajectory_a)
    trajectory_b = np.asarray(trajectory_b)
    delta_flat_a = trajectory_a[-1] - trajectory_a[0]
    delta_flat_b = trajectory_b[-1] - trajectory_b[0]

    np.save(os.path.join(directory, "trajectory_A.npy"), trajectory_a)
    np.save(os.path.join(directory, "trajectory_B.npy"), trajectory_b)
    np.save(os.path.join(directory, "final_flat_A.npy"), delta_flat_a)
    np.save(os.path.join(directory, "final_flat_B.npy"), delta_flat_b)
    np.save(os.path.join(directory, "projection_A.npy"), projection_a)
    np.save(os.path.join(directory, "projection_B.npy"), projection_b)
    np.save(os.path.join(directory, "public_indices.npy"), partition["public_indices"])
    np.save(os.path.join(directory, "private_indices.npy"), partition["private_indices"])

    metadata = dict(vars(args))
    metadata["shapes"] = {
        "trajectory_A": list(trajectory_a.shape),
        "trajectory_B": list(trajectory_b.shape),
        "final_flat_A": list(delta_flat_a.shape),
        "final_flat_B": list(delta_flat_b.shape),
        "projection_A": list(np.asarray(projection_a).shape),
        "projection_B": list(np.asarray(projection_b).shape),
        "public_indices": list(np.asarray(partition["public_indices"]).shape),
        "private_indices": list(np.asarray(partition["private_indices"]).shape),
    }
    metadata["partition"] = {
        key: value
        for key, value in partition.items()
        if key not in {"public_indices", "private_indices"}
    }
    metadata.update(training_metadata)
    with open(os.path.join(directory, "meta.json"), "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    return directory


def _validate_partition(args, artifact_directory):
    public_path = os.path.join(artifact_directory, "public_indices.npy")
    private_path = os.path.join(artifact_directory, "private_indices.npy")
    metadata_path = os.path.join(artifact_directory, "meta.json")
    for path in (public_path, private_path, metadata_path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Stage-1 partition artifact not found: {path}")

    public_indices = np.load(public_path)
    private_indices = np.load(private_path)
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    for name, indices in (("public", public_indices), ("private", private_indices)):
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(f"{name}_indices must be a one-dimensional integer array")

    partition_metadata = metadata.get("partition")
    if not partition_metadata:
        raise ValueError("Stage-1 metadata does not contain partition information")
    if int(partition_metadata.get("partition_seed", -1)) != int(args.seed):
        raise ValueError(
            f"seed mismatch: Stage 1 partition used "
            f"{partition_metadata.get('partition_seed')}, Stage 2 requested {args.seed}"
        )
    if metadata.get("dataset") != args.dataset:
        raise ValueError(
            f"dataset mismatch: Stage 1 used {metadata.get('dataset')}, "
            f"Stage 2 requested {args.dataset}"
        )
    compatibility_fields = [
        "model_name",
        "rank",
        "r_sub",
        "target_modules",
        "lora_dropout",
        "max_train_samples",
    ]
    if args.dataset == "dolly":
        compatibility_fields.extend(["model_revision", "max_seq_length", "max_prompt_length",
                                     "min_response_tokens", "dolly_data_path"])
    if args.dataset == "samsum":
        compatibility_fields.extend([
            "max_seq_length",
            "max_prompt_length",
            "min_summary_tokens",
            "torch_dtype",
        ])
    for field in compatibility_fields:
        stage1_value = metadata.get(field)
        stage2_value = getattr(args, field)
        if stage1_value != stage2_value:
            raise ValueError(
                f"Stage-1 artifact mismatch for {field}: "
                f"Stage 1 used {stage1_value}, Stage 2 requested {stage2_value}"
            )
    total_size = int(partition_metadata["total_size"])
    if public_indices.size != int(partition_metadata["public_size"]):
        raise ValueError("public_indices size does not match Stage-1 metadata")
    if private_indices.size != int(partition_metadata["private_size"]):
        raise ValueError("private_indices size does not match Stage-1 metadata")
    combined = np.concatenate([public_indices, private_indices])
    if combined.size != total_size or not np.array_equal(
        np.sort(combined),
        np.arange(total_size, dtype=combined.dtype),
    ):
        raise ValueError("public/private indices are not a disjoint exhaustive partition")

    return {
        "public_indices": public_indices.astype(np.int64, copy=False),
        "private_indices": private_indices.astype(np.int64, copy=False),
        **partition_metadata,
    }


def load_stage1_artifacts(args, paths):
    absolute_paths = {key: os.path.abspath(path) for key, path in paths.items()}
    directories = {os.path.dirname(path) for path in absolute_paths.values()}
    if len(directories) != 1:
        raise ValueError("all Stage-1 artifacts must come from the same directory")
    directory = directories.pop()

    for path in absolute_paths.values():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Stage-1 artifact not found: {path}")
    delta_a = np.load(absolute_paths["final_flat_A"])
    delta_b = np.load(absolute_paths["final_flat_B"])
    projection_a = np.load(absolute_paths["projection_A"])
    projection_b = np.load(absolute_paths["projection_B"])

    if delta_a.ndim != 1 or delta_b.ndim != 1:
        raise ValueError("final_flat_A/B must be one-dimensional")
    if projection_a.ndim != 2 or projection_b.ndim != 2:
        raise ValueError("projection_A/B must be two-dimensional")
    if projection_a.shape[0] != delta_a.shape[0]:
        raise ValueError("projection_A and final_flat_A dimensions do not match")
    if projection_b.shape[0] != delta_b.shape[0]:
        raise ValueError("projection_B and final_flat_B dimensions do not match")

    partition = _validate_partition(args, directory)
    return {
        "delta_A": delta_a,
        "delta_B": delta_b,
        "projection_A": projection_a,
        "projection_B": projection_b,
        "partition": partition,
        "directory": directory,
        "paths": absolute_paths,
    }


def save_stage2_results(args, final_eval, history, public_data_ratio):
    public_spec = f"{public_data_ratio:g}".replace(".", "p")
    tag = f"_{args.run_tag}" if args.run_tag else ""
    directory = os.path.join(
        args.save_root,
        "stage2_results",
        args.model_name.replace("/", "_"),
        args.dataset,
        f"rank{args.rank}_sub{args.r_sub}",
        f"public_{public_spec}",
        f"epsilon_{args.epsilon:g}_delta_{args.delta:g}",
        f"lr_{args.stage2_lr:g}_clip_{args.clip_norm:g}",
        f"seed_{args.seed}{tag}",
    )
    os.makedirs(directory, exist_ok=True)
    metadata = dict(vars(args))
    metadata["public_data_ratio"] = float(public_data_ratio)
    metadata["final_eval"] = final_eval
    with open(os.path.join(directory, "meta.json"), "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    with open(os.path.join(directory, "history.json"), "w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)
    return directory
