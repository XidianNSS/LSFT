import logging
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.utils.extmath import randomized_svd
from torch.func import functional_call

logger = logging.getLogger("lsft")


@torch.no_grad()
def flatten_lora_snapshot(model, names_a, names_b):
    parameters = dict(model.named_parameters())
    flat_a = torch.cat([
        parameters[name].detach().float().cpu().reshape(-1) for name in names_a
    ]).numpy()
    flat_b = torch.cat([
        parameters[name].detach().float().cpu().reshape(-1) for name in names_b
    ]).numpy()
    return flat_a, flat_b


def build_subspace(
    trajectory,
    rank,
    method,
    n_iter,
    n_oversamples,
    seed,
):
    trajectory = np.asarray(trajectory)
    if trajectory.ndim != 2 or trajectory.shape[0] < 2:
        raise ValueError(
            f"trajectory must contain at least two flat snapshots, got {trajectory.shape}"
        )
    centered = trajectory - trajectory[0]
    snapshot_count, parameter_count = centered.shape
    effective_rank = min(int(rank), snapshot_count - 1, parameter_count)
    if effective_rank <= 0:
        raise ValueError(f"invalid subspace rank={rank} for {centered.shape}")

    if method == "randomized":
        _, singular_values, vt = randomized_svd(
            centered,
            n_components=effective_rank,
            n_oversamples=int(n_oversamples),
            n_iter=int(n_iter),
            random_state=int(seed),
        )
    elif method == "exact":
        _, singular_values, vt_full = np.linalg.svd(centered, full_matrices=False)
        singular_values = singular_values[:effective_rank]
        vt = vt_full[:effective_rank]
    else:
        raise ValueError(f"unknown SVD method: {method}")

    logger.info(f"[SVD] singular_values={singular_values}")
    return vt.T


class SubspaceLoRAWrapper(nn.Module):
    """Freeze a fresh LoRA model and optimize only theta_A and theta_B."""

    def __init__(
        self,
        model,
        projection_paths,
        delta_flat_a,
        delta_flat_b,
        parameter_metadata,
        theta_init_norm,
        device,
    ):
        super().__init__()
        self.device_name = device
        self.model = model.to(device)
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        self.metadata_a = parameter_metadata["A"]
        self.metadata_b = parameter_metadata["B"]
        model_parameters = dict(self.model.named_parameters())
        dtype_a = model_parameters[self.metadata_a[0]["name"]].dtype
        dtype_b = model_parameters[self.metadata_b[0]["name"]].dtype
        projection_a = self._load_projection(
            projection_paths["A"], device, dtype_a
        )
        projection_b = self._load_projection(
            projection_paths["B"], device, dtype_b
        )
        self.register_buffer("projection_matrix_A", projection_a)
        self.register_buffer("projection_matrix_B", projection_b)

        delta_a = torch.from_numpy(np.asarray(delta_flat_a)).to(
            device,
            dtype=dtype_a,
        )
        delta_b = torch.from_numpy(np.asarray(delta_flat_b)).to(
            device,
            dtype=dtype_b,
        )
        projected_a = self.projection_matrix_A.T @ delta_a
        projected_b = self.projection_matrix_B.T @ delta_b
        joint_norm = torch.sqrt(projected_a.square().sum() + projected_b.square().sum())

        target_norm = float(theta_init_norm)
        if target_norm < 0:
            raise ValueError("theta_init_norm must be non-negative")
        scale = 0.0 if joint_norm.item() == 0 else target_norm / joint_norm.item()
        self.theta_A = nn.Parameter(projected_a * scale)
        self.theta_B = nn.Parameter(projected_b * scale)

        self.indices_a = self._build_mapping(
            self.metadata_a,
            self.projection_matrix_A.shape[0],
            "A",
        )
        self.indices_b = self._build_mapping(
            self.metadata_b,
            self.projection_matrix_B.shape[0],
            "B",
        )
        actual_norm = torch.sqrt(
            self.theta_A.square().sum() + self.theta_B.square().sum()
        ).item()
        logger.info(
            f"[Theta] dim_A={self.theta_A.numel()} dim_B={self.theta_B.numel()} "
            f"joint_init_norm={actual_norm:.6e}"
        )

    @staticmethod
    def _load_projection(path, device, dtype):
        if not os.path.exists(path):
            raise FileNotFoundError(f"projection not found: {path}")
        return torch.from_numpy(np.load(path)).to(device, dtype=dtype)

    @staticmethod
    def _build_mapping(metadata, projection_rows, matrix_type):
        mapping = {}
        position = 0
        for item in metadata:
            end = position + int(item["length"])
            mapping[item["name"]] = {
                "start": position,
                "end": end,
                "shape": item["shape"],
            }
            position = end
        if position != projection_rows:
            raise ValueError(
                f"LoRA {matrix_type} layout has {position} values, but its projection "
                f"has {projection_rows} rows"
            )
        return mapping

    def _adjustment(self, matrix_type):
        if matrix_type == "A":
            return self.projection_matrix_A @ self.theta_A
        return self.projection_matrix_B @ self.theta_B

    def forward(self, **model_inputs):
        model_inputs = {
            key: value.to(self.device_name) if torch.is_tensor(value) else value
            for key, value in model_inputs.items()
        }
        adjustment_a = self._adjustment("A")
        adjustment_b = self._adjustment("B")
        functional_parameters = {}

        for name, parameter in self.model.named_parameters():
            if name in self.indices_a:
                item = self.indices_a[name]
                delta = adjustment_a[item["start"]:item["end"]].reshape(item["shape"])
                functional_parameters[name] = parameter + delta
            elif name in self.indices_b:
                item = self.indices_b[name]
                delta = adjustment_b[item["start"]:item["end"]].reshape(item["shape"])
                functional_parameters[name] = parameter + delta
            else:
                functional_parameters[name] = parameter

        return functional_call(
            self.model,
            functional_parameters,
            args=(),
            kwargs=model_inputs,
        )

    def trainable_parameters(self):
        return [self.theta_A, self.theta_B]
