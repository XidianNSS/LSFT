import torch
from opacus.accountants.utils import get_noise_multiplier


def calculate_noise_multiplier(target_epsilon, target_delta, sample_rate, total_steps):
    return get_noise_multiplier(
        target_epsilon=float(target_epsilon),
        target_delta=float(target_delta),
        sample_rate=float(sample_rate),
        steps=int(total_steps),
        accountant="rdp",
        epsilon_tolerance=0.01,
    )


def dp_theta_step(
    subspace_model,
    batch,
    noise_multiplier,
    clip_norm,
    expected_batch_size,
    trim_padding=False,
):
    subspace_model.train()
    if expected_batch_size <= 0:
        raise ValueError("expected_batch_size must be positive")
    if clip_norm <= 0:
        raise ValueError("clip_norm must be positive")

    actual_batch_size = 0 if batch is None else int(batch["input_ids"].shape[0])
    gradients_a = []
    gradients_b = []
    losses = []

    for index in range(actual_batch_size):
        subspace_model.zero_grad(set_to_none=True)
        sample = {
            key: value[index:index + 1]
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == actual_batch_size
            else value
            for key, value in batch.items()
        }
        if trim_padding:
            # Response-only causal loss ignores padding. Avoid forwarding each
            # Dolly record at the length of the longest record in its DP batch.
            keep = sample["attention_mask"][0].bool()
            sample = {key: value[:, keep] if torch.is_tensor(value) and value.ndim == 2
                      and value.shape[1] == keep.numel() else value
                      for key, value in sample.items()}
        loss = subspace_model(**sample).loss
        loss.backward()
        losses.append(float(loss.detach().item()))
        gradients_a.append(subspace_model.theta_A.grad.detach().clone().reshape(-1))
        gradients_b.append(subspace_model.theta_B.grad.detach().clone().reshape(-1))

    if actual_batch_size:
        per_sample_a = torch.stack(gradients_a)
        per_sample_b = torch.stack(gradients_b)
        norms_a = torch.linalg.vector_norm(per_sample_a, dim=1)
        norms_b = torch.linalg.vector_norm(per_sample_b, dim=1)
        joint_norms = torch.sqrt(norms_a.square() + norms_b.square())
        scales = torch.clamp(
            float(clip_norm) / joint_norms.clamp_min(1e-12),
            max=1.0,
        )
        clipped_a = per_sample_a * scales[:, None]
        clipped_b = per_sample_b * scales[:, None]
        sum_a = clipped_a.sum(dim=0)
        sum_b = clipped_b.sum(dim=0)
        before_clip_a = float(norms_a.mean().item())
        before_clip_b = float(norms_b.mean().item())
        after_clip_a = float(torch.linalg.vector_norm(clipped_a, dim=1).mean().item())
        after_clip_b = float(torch.linalg.vector_norm(clipped_b, dim=1).mean().item())
    else:
        # An empty Poisson sample still executes the Gaussian mechanism.
        sum_a = torch.zeros_like(subspace_model.theta_A).reshape(-1)
        sum_b = torch.zeros_like(subspace_model.theta_B).reshape(-1)
        before_clip_a = before_clip_b = 0.0
        after_clip_a = after_clip_b = 0.0

    denominator = float(expected_batch_size)
    before_noise_a = float((sum_a / denominator).norm().item())
    before_noise_b = float((sum_b / denominator).norm().item())
    noise_scale = float(noise_multiplier) * float(clip_norm)
    final_a = ((sum_a + torch.randn_like(sum_a) * noise_scale) / denominator).view_as(
        subspace_model.theta_A
    )
    final_b = ((sum_b + torch.randn_like(sum_b) * noise_scale) / denominator).view_as(
        subspace_model.theta_B
    )
    subspace_model.theta_A.grad = final_a
    subspace_model.theta_B.grad = final_b

    return {
        "actual_batch_size": actual_batch_size,
        "loss": None if not losses else sum(losses) / len(losses),
        "before_clip_A": before_clip_a,
        "after_clip_A": after_clip_a,
        "before_noise_norm_A": before_noise_a,
        "after_noise_norm_A": float(final_a.norm().item()),
        "before_clip_B": before_clip_b,
        "after_clip_B": after_clip_b,
        "before_noise_norm_B": before_noise_b,
        "after_noise_norm_B": float(final_b.norm().item()),
    }

