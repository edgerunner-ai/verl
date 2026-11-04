# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch

logger = logging.getLogger(__name__)
from tensordict import TensorDict

from verl.base_config import BaseConfig
from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
from verl.utils.metric import AggregationType, Metric
from verl.workers.config import ActorConfig, DistillationConfig, DistillationLossConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding

DistillationLossFn = Callable[
    [
        ActorConfig,  # actor_config
        DistillationConfig,  # distillation_config
        dict,  # model_output
        TensorDict,  # micro batch input
    ],
    tuple[torch.Tensor, dict[str, Any]],
]


def is_distillation_enabled(config: Optional[DistillationConfig]) -> bool:
    """Check if distillation is enabled based on the provided configuration."""
    if config is None:
        return False
    return config.enabled


@dataclass
class DistillationLossSettings(BaseConfig):
    """
    Settings for a distillation loss function to be registered.

    Args:
        names (str | list[str]): Name(s) to register the distillation loss function under.
        use_topk (bool): Whether the loss function uses top-k log probabilities.
        use_estimator (bool): Whether the loss function uses single-sample KL estimators.
    """

    names: str | list[str] = field(default_factory=list)
    use_topk: bool = False
    use_estimator: bool = False

    _mutable_fields = {"names"}

    def __post_init__(self):
        self.names = [self.names] if isinstance(self.names, str) else self.names
        if sum([self.use_topk, self.use_estimator]) != 1:
            raise ValueError(
                f"Expected only one of use_estimator, use_topk, but got {self.use_estimator=}, {self.use_topk=}."
            )


DISTILLATION_LOSS_REGISTRY: dict[str, DistillationLossFn] = {}
DISTILLATION_SETTINGS_REGISTRY: dict[str, DistillationLossSettings] = {}


def register_distillation_loss(
    loss_settings: DistillationLossSettings,
) -> Callable[[DistillationLossFn], DistillationLossFn]:
    """Register a distillation loss function with the given name."""

    def decorator(func: DistillationLossFn) -> DistillationLossFn:
        for name in loss_settings.names:
            if name in DISTILLATION_LOSS_REGISTRY:
                raise ValueError(f"Distillation loss function with name '{name}' is already registered.")
            DISTILLATION_LOSS_REGISTRY[name] = func
            DISTILLATION_SETTINGS_REGISTRY[name] = loss_settings
        return func

    return decorator


def get_distillation_loss_fn(loss_name: str) -> DistillationLossFn:
    """Get the distillation loss function with a given name."""
    if loss_name not in DISTILLATION_LOSS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_LOSS_REGISTRY.keys())}"
        )
    return DISTILLATION_LOSS_REGISTRY[loss_name]


def get_distillation_loss_settings(loss_name: str) -> DistillationLossSettings:
    """Get the distillation loss settings with a given name."""
    if loss_name not in DISTILLATION_SETTINGS_REGISTRY:
        raise ValueError(
            f"Unsupported loss mode: {loss_name}. Supported modes are: {list(DISTILLATION_SETTINGS_REGISTRY.keys())}"
        )
    return DISTILLATION_SETTINGS_REGISTRY[loss_name]


def compute_distillation_loss_range(
    distillation_losses: torch.Tensor, response_mask: torch.Tensor
) -> dict[str, Metric]:
    """Compute min and max distillation loss over valid response tokens."""
    if response_mask.is_nested:
        distillation_losses_response = distillation_losses[response_mask.bool().to_padded_tensor(False)]
    else:
        distillation_losses_response = distillation_losses[response_mask.bool()]
    # A micro-batch can have no valid response tokens after rejection sampling.
    # min/max on a 0-element tensor raises; report zeros instead of killing the step.
    if distillation_losses_response.numel() == 0:
        logger.warning("distillation loss range skipped: response_mask selected no tokens")
        zero = distillation_losses.detach().new_zeros(())
        return {
            "distillation/loss_min": Metric(AggregationType.MIN, zero),
            "distillation/loss_max": Metric(AggregationType.MAX, zero),
        }
    return {
        "distillation/loss_min": Metric(AggregationType.MIN, distillation_losses_response.min()),
        "distillation/loss_max": Metric(AggregationType.MAX, distillation_losses_response.max()),
    }


def compute_topk_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    data: TensorDict,
    student_logits: torch.Tensor,
    data_format: str,
) -> torch.Tensor:
    """Compute the topk loss in logit processor.

    Returns:
    - distillation_losses: (bsz, seqlen/cp_size)
    - student_mass: (bsz, seqlen/cp_size)
    - teacher_mass: (bsz, seqlen/cp_size)
    """
    match config.strategy:
        # VeOmni uses FSDP2 internally, so its loss computation is identical to FSDP.
        case "fsdp" | "veomni":
            import verl.trainer.distillation.fsdp.losses as fsdp_losses

            distillation_loss_fn = fsdp_losses.compute_forward_kl_topk
        case "megatron":
            import verl.trainer.distillation.megatron.losses as megatron_losses

            distillation_loss_fn = megatron_losses.compute_forward_kl_topk
        case _:
            raise NotImplementedError(f"Unsupported strategy: {config.strategy=}")

    outputs = distillation_loss_fn(
        student_logits=student_logits,
        teacher_topk_log_probs=data["teacher_logprobs"],
        teacher_topk_ids=data["teacher_ids"],
        config=distillation_config,
        data_format=data_format,
    )

    expected_shape = student_logits.shape[:2]
    for k, v in outputs.items():
        assert v.shape == expected_shape, f"Expected shape {expected_shape}, but got {v.shape} for {k=}."

    return outputs


def distillation_ppo_loss(
    config: ActorConfig,
    distillation_config: Optional[DistillationConfig],
    model_output: dict = None,
    data: TensorDict = None,
    dp_group=None,
    student_logits: torch.Tensor = None,
    data_format: str = "thd",
):
    """Loss function used both for logit processor and final policy loss.
    - student_logits is not None, compute the topk loss in logit processor.
    - student_logits is None, compute final policy loss.

    [split sequence across sp/cp groups]
                   |
    [model forward and output logits: (bsz, seqlen/cp_size, vocab_size/tp_size)]
                   |
    [logits processor compute topk loss: (bsz, seqlen/cp_size)]
                   |
    [all gather topk loss across sp/cp groups: (bsz, seqlen)]
                   |
    [combine topk loss with policy loss]

    Args:
        config: Actor configuration.
        distillation_config: Distillation configuration.
        model_output: Model output, including log_probs, entropy.
        data: Micro input batch, contains
          - teacher_logprobs: (bsz, seqlen, topk)
          - teacher_ids: (bsz, seqlen, topk)
        student_logits: (bsz, seqlen/cp_size, vocab_size/tp_size).
        data_format: "thd" or "bshd", models not support THD format, e.g GPT-OSS, Qwen3.5

    Returns:
    - student_logits is not None, return the topk loss tensor (bsz, seqlen/cp_size).
    - student_logits is None, return the final policy loss scalar and metrics.
    """

    # Called as logits processor
    if student_logits is not None:
        return compute_topk_loss(config, distillation_config, data, student_logits, data_format)

    # Called as final policy loss
    distillation_loss_config = distillation_config.distillation_loss
    distill_loss, distill_metrics = distillation_loss(config, distillation_config, model_output, data)
    if not distillation_loss_config.use_task_rewards and not distillation_loss_config.use_policy_gradient:
        # no need to compute policy loss
        policy_loss = 0.0
        policy_metrics = {}
    else:
        policy_loss, policy_metrics = ppo_loss(config, model_output, data, dp_group)
        if not distillation_loss_config.use_task_rewards:
            # ppo_loss's pg term trains on task rewards, which this run does not use, and
            # dropping it also dropped actor.use_kl_loss. Keep that KL to the reference
            # policy (the student without its adapter, for LoRA) so it can anchor the student.
            policy_loss = _reference_kl_loss(config, model_output, data) if config.use_kl_loss else 0.0

    # Combine distillation with policy loss
    policy_metrics.update(distill_metrics)
    distillation_loss_coef = (
        distillation_loss_config.distillation_loss_coef if distillation_loss_config.use_task_rewards else 1.0
    )
    policy_loss += distill_loss * distillation_loss_coef
    policy_metrics["distillation/loss"] = Metric(value=distill_loss, aggregation=AggregationType.SUM)

    return policy_loss, policy_metrics


def _reference_kl_loss(config: ActorConfig, model_output: dict, data: TensorDict) -> torch.Tensor:
    """actor.kl_loss_coef * KL(student || reference) over response tokens, as ppo_loss adds it."""
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    ref_log_prob = data["ref_log_prob"]
    if ref_log_prob.is_nested:
        ref_log_prob = ref_log_prob.to_padded_tensor(0.0)
    response_mask = data["response_mask"]
    if response_mask.is_nested:
        response_mask = response_mask.to_padded_tensor(False)
    kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=config.kl_loss_type)
    kl_loss = agg_loss(
        loss_mat=kld, loss_mask=response_mask.to(bool), loss_agg_mode=config.loss_agg_mode, **config.global_batch_info
    )
    return kl_loss * config.kl_loss_coef


def distillation_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics.

    Returns:
    - distillation_loss: Aggregated distillation loss scalar.
    - distillation_metrics: Dictionary of metrics.
    """
    assert distillation_config is not None
    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    distillation_loss_fn = get_distillation_loss_fn(loss_config.loss_mode)
    distillation_losses, distillation_metrics = distillation_loss_fn(
        config=config,
        distillation_config=distillation_config,
        model_output=model_output,
        data=data,
    )
    response_mask = data["response_mask"]
    loss_agg_mode = config.loss_agg_mode

    distillation_metrics.update(
        compute_distillation_loss_range(distillation_losses=distillation_losses, response_mask=response_mask)
    )
    if loss_config.loss_max_clamp is not None:
        # clamping min is for k1 loss which can be negative
        distillation_losses = distillation_losses.clamp(min=-loss_config.loss_max_clamp, max=loss_config.loss_max_clamp)

    # global batch info for loss aggregation
    config.global_batch_info["dp_size"] = data["dp_size"]
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = data["global_batch_size"]
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    if loss_config.use_policy_gradient:
        # Use negative distillation loss as reward, as done by https://thinkingmachines.ai/blog/on-policy-distillation/.
        policy_loss_fn = get_policy_loss_fn(loss_config.policy_loss_mode)
        for k, v in config.global_batch_info.items():
            loss_config.global_batch_info[k] = v
        log_prob = no_padding_2_padding(model_output["log_probs"], data)
        old_log_prob = data["old_log_probs"]
        if old_log_prob.is_nested:
            old_log_prob = data["old_log_probs"].to_padded_tensor(0.0)
        if response_mask.is_nested:
            response_mask = response_mask.to_padded_tensor(False)
        rollout_is_weights = data.get("rollout_is_weights", None)
        if rollout_is_weights is not None and getattr(rollout_is_weights, "is_nested", False):
            rollout_is_weights = rollout_is_weights.to_padded_tensor(0.0)
        distillation_loss, pg_metrics = policy_loss_fn(
            old_log_prob=old_log_prob,
            log_prob=log_prob,
            advantages=-distillation_losses.detach(),
            response_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            config=loss_config,
            rollout_is_weights=rollout_is_weights,
        )
        if loss_config.k3_add_pathwise_loss:
            if loss_config.loss_mode not in ("k3", "low_var_kl"):
                raise ValueError("k3_add_pathwise_loss requires loss_mode k3/low_var_kl")
            if loss_config.policy_loss_mode != "vanilla":
                raise ValueError("clamp-consistent K3 correction requires policy_loss_mode=vanilla")
            teacher_log_prob = no_padding_2_padding(data["teacher_logprobs"], data).squeeze(-1)
            target_k1 = log_prob - teacher_log_prob
            if loss_config.loss_max_clamp is not None:
                target_k1 = target_k1.clamp(min=-loss_config.loss_max_clamp, max=loss_config.loss_max_clamp)
            # Detached K3 contributes `distillation_losses` as its score
            # coefficient. The residual makes the sum equal target_k1,
            # including where the clamp saturates.
            correction_loss_mat = (target_k1.detach() - distillation_losses.detach()) * log_prob
            if rollout_is_weights is not None:
                correction_loss_mat = correction_loss_mat * rollout_is_weights.detach()
            correction_loss = agg_loss(
                loss_mat=correction_loss_mat,
                loss_mask=response_mask,
                loss_agg_mode=loss_agg_mode,
                **config.global_batch_info,
            )
            distillation_loss = distillation_loss + correction_loss
            distillation_metrics["distillation/k3_clamp_correction_loss"] = Metric(
                value=correction_loss, aggregation=AggregationType.SUM
            )
        pg_metrics = {f"distillation/{k[len('actor/') :]}": v for k, v in pg_metrics.items()}
        distillation_metrics.update(pg_metrics)
    else:
        # Directly backpropagate distillation loss as a supervised loss, as in https://arxiv.org/abs/2306.13649.
        if response_mask.is_nested:
            response_mask = response_mask.to_padded_tensor(False)
        distillation_loss = agg_loss(
            loss_mat=distillation_losses,
            loss_mask=response_mask,
            loss_agg_mode=loss_agg_mode,
            **config.global_batch_info,
        )

    closure_cfg = distillation_config.closure_aware
    if closure_cfg.get("enabled", False) and "student_close_log_probs" in model_output:
        distillation_loss, closure_metrics = _closure_proposal_loss(
            config=config,
            closure_cfg=closure_cfg,
            model_output=model_output,
            data=data,
            distillation_loss=distillation_loss,
        )
        distillation_metrics.update(closure_metrics)

    return distillation_loss, distillation_metrics


def _closure_proposal_loss(
    config: ActorConfig,
    closure_cfg,
    model_output: dict,
    data: TensorDict,
    distillation_loss: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Importance-weighted proposal estimate of -lambda * grad p(close | prefix)."""
    student_close = model_output["student_close_log_probs"]
    teacher_close = data["teacher_close_log_probs"]
    anchor_mask = data["closure_anchor_mask"]
    anchor_depths = data["closure_anchor_depths"]
    if getattr(teacher_close, "is_nested", False):
        teacher_close = teacher_close.to_padded_tensor(float("nan"))
    if getattr(anchor_mask, "is_nested", False):
        anchor_mask = anchor_mask.to_padded_tensor(False)
    if getattr(anchor_depths, "is_nested", False):
        anchor_depths = anchor_depths.to_padded_tensor(-1)
    teacher_close = teacher_close.to(student_close.device)
    anchor_mask = anchor_mask.to(student_close.device).bool()
    anchor_depths = anchor_depths.to(student_close.device).long()
    if (
        student_close.shape != teacher_close.shape
        or student_close.shape != anchor_mask.shape
        or student_close.shape != anchor_depths.shape
    ):
        raise RuntimeError("closure probe tensor shapes differ")
    finite = torch.isfinite(student_close) & torch.isfinite(teacher_close)
    valid = anchor_mask & finite
    student_probability = torch.where(finite, student_close.exp(), torch.zeros_like(student_close))
    teacher_probability = torch.where(finite, teacher_close.exp(), torch.zeros_like(teacher_close))
    eligible = valid & (teacher_probability >= closure_cfg.get("teacher_min_probability", 1e-6))
    active = eligible & (student_probability < closure_cfg.get("target_ratio", 0.5) * teacher_probability)
    proposal_probability = (
        (1.0 - closure_cfg.get("proposal_rate", 0.25)) * student_probability + closure_cfg.get("proposal_rate", 0.25)
    ).clamp(max=1.0)
    sampled_close = torch.rand_like(proposal_probability) < proposal_probability.detach()
    proposal_weight = (student_probability / proposal_probability.clamp_min(1e-12)).detach()
    coefficient = (
        proposal_weight * sampled_close.to(proposal_weight.dtype) * active.to(proposal_weight.dtype)
    ).detach()
    constraint_weight = closure_cfg.get("constraint_weight", 0.0)
    closure_loss_mat = (-constraint_weight * coefficient) * student_close.nan_to_num()
    if valid.any():
        closure_constraint_loss = agg_loss(
            loss_mat=closure_loss_mat,
            loss_mask=valid,
            loss_agg_mode="seq-mean-token-mean",
            **config.global_batch_info,
        )
    else:
        closure_constraint_loss = student_close.nan_to_num().sum() * 0.0
    distillation_loss = distillation_loss + closure_constraint_loss

    opportunity_weight = teacher_probability * eligible.to(teacher_probability.dtype)
    required = closure_cfg.get("target_ratio", 0.5) * teacher_probability
    covered = torch.minimum(
        student_probability / required.clamp_min(1e-12),
        torch.ones_like(student_probability),
    )
    per_sequence_mass = opportunity_weight.sum(dim=-1)
    per_sequence_coverage = torch.where(
        per_sequence_mass > 0,
        (opportunity_weight * covered).sum(dim=-1) / per_sequence_mass.clamp_min(1e-12),
        torch.ones_like(per_sequence_mass),
    )
    has_opportunity = per_sequence_mass > 0
    valid_count = valid.sum().clamp_min(1)
    coverage_mean = (
        per_sequence_coverage[has_opportunity].mean()
        if has_opportunity.any()
        else per_sequence_coverage.new_tensor(1.0)
    )
    metrics = {
        "distillation/closure_constraint_loss": Metric(
            value=closure_constraint_loss.detach(), aggregation=AggregationType.SUM
        ),
        "distillation/closure_coverage": Metric(value=coverage_mean.detach(), aggregation=AggregationType.MEAN),
        "distillation/closure_teacher_probability": Metric(
            value=(teacher_probability * valid).sum().detach() / valid_count,
            aggregation=AggregationType.MEAN,
        ),
        "distillation/closure_student_probability": Metric(
            value=(student_probability * valid).sum().detach() / valid_count,
            aggregation=AggregationType.MEAN,
        ),
    }
    return distillation_loss, metrics


@register_distillation_loss(DistillationLossSettings(names=["forward_kl_topk"], use_topk=True))  # type: ignore[arg-type]
def compute_forward_kl_topk(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute forward KL distillation loss and related metrics using top-k log probabilities.

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    # topk loss has been computed in logits processor
    distillation_losses = no_padding_2_padding(model_output["distillation_losses"], data)
    student_mass = no_padding_2_padding(model_output["student_mass"], data)
    teacher_mass = no_padding_2_padding(model_output["teacher_mass"], data)
    overlap_count = model_output.get("overlap_count")
    overlap_token_advantage = model_output.get("overlap_token_advantage")
    if overlap_count is not None and overlap_token_advantage is not None:
        overlap_count = no_padding_2_padding(overlap_count, data)
        overlap_token_advantage = no_padding_2_padding(overlap_token_advantage, data)
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    assert distillation_losses.shape == student_mass.shape == teacher_mass.shape == response_mask_bool.shape

    overlap_metrics = {}
    if overlap_count is not None and overlap_token_advantage is not None:
        assert overlap_count.shape == overlap_token_advantage.shape == response_mask_bool.shape
        valid_overlap_count = overlap_count[response_mask_bool]
        k = distillation_config.distillation_loss.topk
        assert k is not None
        # Diagnostics for tracking teacher/student top-k overlap in OPD, following
        # "Rethinking On-Policy Distillation of Large Language Models" (arXiv:2604.13016):
        # overlap ratio and average teacher-token KL contribution on overlapped tokens.
        overlap_metrics["distillation/overlap_ratio"] = (valid_overlap_count.float().mean() / k).item()
        overlap_position_mask = response_mask_bool & (overlap_count > 0)
        if overlap_position_mask.any():
            overlap_metrics["distillation/overlap_token_advantage"] = (
                overlap_token_advantage[overlap_position_mask].mean().item()
            )
        else:
            overlap_metrics["distillation/overlap_token_advantage"] = 0.0

    # Log amount of mass in the top-k log probabilities for both student and teacher.
    student_mass = student_mass[response_mask_bool]
    teacher_mass = teacher_mass[response_mask_bool]
    distillation_metrics = {
        "distillation/student_mass": student_mass.mean().item(),
        "distillation/student_mass_min": Metric(AggregationType.MIN, student_mass.min()),
        "distillation/student_mass_max": Metric(AggregationType.MAX, student_mass.max()),
        "distillation/teacher_mass": teacher_mass.mean().item(),
        "distillation/teacher_mass_min": Metric(AggregationType.MIN, teacher_mass.min()),
        "distillation/teacher_mass_max": Metric(AggregationType.MAX, teacher_mass.max()),
        **overlap_metrics,
    }

    # Due to use of top-k, student and teacher distributions don't sum to 1 -> divergences can be negative.
    distillation_losses = distillation_losses.clamp_min(0.0)

    return distillation_losses, distillation_metrics


@register_distillation_loss(
    DistillationLossSettings(names=["kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3"], use_estimator=True)
)  # type: ignore[arg-type]
def compute_distillation_loss_reverse_kl_estimator(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """
    Compute the distillation loss and related metrics using single-sample KL estimators.

    Uses the kl_penalty function from core_algos which supports various KL divergence
    estimators: "kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3".

    Returns:
    - distillation_losses: (bsz, resp_len)
    - distillation_metrics: Dictionary of metrics.
    """
    student_log_probs = no_padding_2_padding(model_output["log_probs"], data)
    teacher_log_probs = no_padding_2_padding(data["teacher_logprobs"], data).squeeze(-1)
    if data["response_mask"].is_nested:
        response_mask_bool = data["response_mask"].bool().to_padded_tensor(False)
    else:
        response_mask_bool = data["response_mask"].bool()
    assert teacher_log_probs.shape == student_log_probs.shape == response_mask_bool.shape

    loss_config: DistillationLossConfig = distillation_config.distillation_loss
    distillation_losses = kl_penalty(
        logprob=student_log_probs, ref_logprob=teacher_log_probs, kl_penalty=loss_config.loss_mode
    )
    # Since k1 can be negative, log the mean absolute loss.
    selected_abs = distillation_losses[response_mask_bool].abs()
    abs_loss = selected_abs.mean() if selected_abs.numel() else distillation_losses.detach().new_zeros(())
    metrics = {
        "distillation/abs_loss": Metric(AggregationType.MEAN, abs_loss),
    }
    return distillation_losses, metrics
