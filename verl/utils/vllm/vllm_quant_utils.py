# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

"""Entry point for refitting a quantized vLLM engine during RL rollout.

Everything the rollout worker calls lives here: startup patching
(``apply_vllm_quant_patches``), the BF16 -> FP8 quantization of the outgoing
weight stream (``quant_weights``), the load itself (``load_quanted_weights``),
and the prepare/finalize pair that brackets a bucketed transfer
(``prepare_quanted_weights_for_loading`` / ``process_quanted_weights_after_loading``).

The layout surgery each quantization scheme needs is delegated to a sibling
module: ``vllm_fp8_utils`` for ``Fp8LinearMethod`` / ``Fp8MoEMethod``, and
``vllm_fp4_utils`` for ``Mxfp4MoEMethod``. Each exposes a stage/process pair
that returns an empty result when the model has no layer it owns, so the
dispatch below stays unconditional.
"""

import importlib.metadata
import logging
import os
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch
from packaging import version

try:
    from vllm.model_executor.layers.linear import LinearBase
except ImportError as e:
    raise ImportError("FP8 quantization not available") from e

try:
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE
except ImportError:
    FusedMoE = None

from verl.utils.kernel.fp8_kernel import scaled_fp8_blockwise
from verl.utils.vllm.vllm_fp4_utils import (
    is_deepseek_v4_model,
    iter_deepseek_v4_weights,
    process_mxfp4_moe_weights_after_loading,
    stage_mxfp4_moe_params_for_loading,
)
from verl.utils.vllm.vllm_fp8_utils import (
    build_fp8_method_patchers,
    process_fp8_weights_after_loading,
    stage_fp8_params_for_loading,
)

logger = logging.getLogger(__name__)


def _get_vllm_version():
    return version.parse(importlib.metadata.version("vllm"))


# Ref: https://github.com/NVIDIA-NeMo/RL/commit/bc24887c72a6e1b2699a228bc87c588546dfe6b7
@dataclass()
class FP8State:
    # A cache of fp8 parameter names, we can check this cache to see if a
    # param name corresponds to a fp8 weight
    seen_params: set = field(default_factory=lambda: set())
    fp8_param_names: set = field(default_factory=lambda: set())
    vllm_patches: list = field(default_factory=lambda: [])


fp8_state: FP8State = FP8State()


def is_modelopt_per_tensor_fp8(quant_config) -> bool:
    """NVIDIA ModelOpt FP8: one weight scale and one activation scale per tensor.

    This is the scheme in the Nemotron-3 Super FP8 checkpoint. It is not the
    block-128 recipe ``Fp8Config`` uses. ``quant_method`` on the parsed config
    is the algo string ``FP8`` (the warning in vLLM prints it as quant_algo).
    """
    if quant_config is None:
        return False
    if type(quant_config).__name__ != "ModelOptFp8Config":
        return False
    method = getattr(quant_config, "quant_method", None)
    return method in (None, "FP8", "modelopt")


def _model_uses_modelopt_per_tensor_fp8(model) -> bool:
    """True when this vLLM module tree was built with ModelOpt per-tensor FP8."""
    if is_modelopt_per_tensor_fp8(getattr(model, "quant_config", None)):
        return True
    for module in model.modules():
        quant_method = getattr(module, "quant_method", None)
        if type(quant_method).__name__ in ("ModelOptFp8LinearMethod", "ModelOptFp8MoEMethod"):
            return True
    return False


def is_fp8_model(vllm_config):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    if hasattr(vllm_config, "quant_config"):
        if isinstance(vllm_config.quant_config, Fp8Config):
            return True
        elif is_modelopt_per_tensor_fp8(vllm_config.quant_config):
            return True
        elif is_mxfp8_vllm_ascend(vllm_config.quant_config):
            return True

    return False


# vLLM 0.24.0 (MoE refactor, vllm-project/vllm#41184) removed the ``FusedMoE``
# ``nn.Module`` class. ``FusedMoE`` is now a factory *function* that builds a
# ``MoERunner``, and the fused expert weight tensors (``w13_weight`` /
# ``w2_weight``) moved onto a ``RoutedExperts`` submodule owned by the runner
# (i.e. ``experts`` -> ``experts.routed_experts``). vLLM 0.26.1 removed the
# ``FusedMoE`` name entirely. Resolve the concrete module classes once so
# ``isinstance`` checks keep working across vLLM versions -- calling
# ``isinstance(x, FusedMoE)`` when ``FusedMoE`` is a function raises
# ``TypeError: isinstance() arg 2 must be a type``, and ``FusedMoE`` may be
# ``None`` when the name no longer exists.
if isinstance(FusedMoE, type):
    # vLLM < 0.24: ``FusedMoE`` is itself the expert-weight-holding module.
    _MOE_STOP_CLASSES = (FusedMoE,)
    _EXPERT_WEIGHT_CLASSES = (FusedMoE,)
else:
    _stop_classes: list[type] = []
    _weight_classes: list[type] = []
    try:
        from vllm.model_executor.layers.fused_moe import RoutedExperts

        _stop_classes.append(RoutedExperts)
        _weight_classes.append(RoutedExperts)
    except ImportError:
        pass
    try:
        from vllm.model_executor.layers.fused_moe import MoERunner

        _stop_classes.append(MoERunner)
    except ImportError:
        pass
    _MOE_STOP_CLASSES = tuple(_stop_classes)
    _EXPERT_WEIGHT_CLASSES = tuple(_weight_classes)


def _is_expert_weight_module(module) -> bool:
    """Return whether ``module`` directly owns fused expert weights.

    True for the pre-0.24 ``FusedMoE`` module and the post-0.24 ``RoutedExperts``
    module (both expose ``w13_weight`` / ``w2_weight``). Falls back to duck typing
    so the check keeps working even if the concrete classes cannot be imported.
    """
    if _EXPERT_WEIGHT_CLASSES and isinstance(module, _EXPERT_WEIGHT_CLASSES):
        return True
    return hasattr(module, "w13_weight") and hasattr(module, "w2_weight")


def _is_fused_moe_block(module) -> bool:
    """Return whether ``module`` is the fused-MoE block reached while walking the
    module tree, so traversal must stop before descending into per-expert name
    parts (e.g. the expert index) that are not real submodules."""
    if _MOE_STOP_CLASSES and isinstance(module, _MOE_STOP_CLASSES):
        return True
    # ``MoERunner`` owns a ``routed_experts`` child; the weight holder owns the
    # expert weight tensors directly.
    return hasattr(module, "routed_experts") or _is_expert_weight_module(module)


def _resolve_expert_weight_module(module):
    """Return the submodule that actually owns the fused expert weights.

    On vLLM >= 0.24 the walked module is a ``MoERunner`` whose ``routed_experts``
    child holds the weights; on older vLLM the module already holds them.
    """
    routed_experts = getattr(module, "routed_experts", None)
    if routed_experts is not None:
        return routed_experts
    return module


def get_module_from_param_name(model, name: str):
    # Split the name into parts (e.g., 'layers', '0', 'self_attn', 'q_proj', 'weight')
    # The module path is all but the last part (the parameter's own name)
    path_parts = name.split(".")
    module_path = path_parts[:-1]
    # Replace with the fused model name
    packed_modules_mapping = model.packed_modules_mapping
    reversed_mapping = {
        original_name: fused_name
        for fused_name, original_names_list in packed_modules_mapping.items()
        for original_name in original_names_list
    }
    if module_path[-1] in reversed_mapping.keys():
        module_path[-1] = reversed_mapping[module_path[-1]]

    current_module = model
    try:
        # Traverse the model hierarchy
        for part in module_path:
            if _is_fused_moe_block(current_module):
                # Reached the fused-MoE block: the remaining name parts (expert
                # index, per-expert proj name, ...) are handled by vLLM's fused
                # weight loader, so return the module owning the expert weights.
                return _resolve_expert_weight_module(current_module)
            elif isinstance(current_module, torch.nn.ModuleList):
                current_module = current_module[int(part)]
            else:
                current_module = getattr(current_module, part)
    except (AttributeError, IndexError, ValueError) as e:
        print(f"Warning: Could not find module for parameter '{name}'. Error: {e}")
    return _resolve_expert_weight_module(current_module)


# Fast-path allowlist: leaf names that can possibly be fp8 weights.
# Dense linear and per-expert-layout weights end in "weight".
# Fused-MoE expert params (all experts in one tensor, no per-expert index)
# use projection names without a ".weight" suffix, e.g. "gate_up_proj" /
# "down_proj". Any other leaf (bias, embedding, norm, ...) is skipped before
# the more expensive module resolution.
_FP8_CANDIDATE_LEAVES: frozenset = frozenset({"weight", "gate_up_proj", "down_proj"})


def is_fp8_weight(name, model):
    if name not in fp8_state.seen_params:
        fp8_state.seen_params.add(name)
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _FP8_CANDIDATE_LEAVES:
            module = get_module_from_param_name(model, name)
            # We currently only quantize linear and fused-MoE expert layers.
            is_fp8_linear = isinstance(module, LinearBase) and module.weight.dtype == torch.float8_e4m3fn
            is_fp8_moe = (
                _is_expert_weight_module(module)
                and module.w13_weight.dtype == torch.float8_e4m3fn
                and module.w2_weight.dtype == torch.float8_e4m3fn
            )
            if is_fp8_linear or is_fp8_moe:
                fp8_state.fp8_param_names.add(name)
    return name in fp8_state.fp8_param_names


def is_mxfp8_vllm_ascend(quant_config):
    try:
        from vllm_ascend.quantization.modelslim_config import AscendModelSlimConfig

        if isinstance(quant_config, AscendModelSlimConfig):
            quant_method = quant_config.quant_description.get("quant_method")
            return quant_method in ["ascend"]
        return False
    except ImportError:
        # vllm_ascend not installed, so this can't be an Ascend MXFP8 config
        return False


def restore_mxfp8_weights_for_loading(model):
    for name, module in model.named_modules():
        if (
            hasattr(module, "_mxfp8_transformed")
            and hasattr(module, "quant_method")
            and hasattr(module.quant_method, "quant_method")
            and hasattr(module.quant_method.quant_method, "restore_weights_for_rl_loading")
        ):
            module.quant_method.quant_method.restore_weights_for_rl_loading(module)


def apply_mxfp8_transformation_after_loading(model):
    """Re-apply MXFP8 transformations after weight loading.

    This function iterates through all linear modules in the model and applies
    the MXFP8 transformations (transpose, reshape) that are required for NPU
    inference.

    Must be called AFTER model.load_weights() in RL training loops.
    """
    try:
        from vllm.model_executor.layers.linear import LinearBase
    except ImportError:
        logger.warning("Could not import LinearBase, skipping MXFP8 transformation")
        return

    for name, module in model.named_modules():
        if (isinstance(module, LinearBase) or _is_expert_weight_module(module)) and hasattr(
            module, "_mxfp8_original_shapes"
        ):
            if hasattr(module, "quant_method") and hasattr(module.quant_method, "process_weights_after_loading"):
                logger.debug(f"Applying MXFP8 transformation for module: {name}")
                module.quant_method.process_weights_after_loading(module)


def refresh_rocm_attention_weight_caches(model):
    """Rebuild the bf16 ``wo_a`` copy vLLM derives from the loaded weight.

    ``rocm_aiter_mla_sparse._get_cached_wo_a_bf16`` caches a dequantized ``wo_a``
    on the module, assuming the weight is static. A refit updates the weight but
    not the cache, so attention would keep using the previous step's copy.

    Dropping the cache and letting the lazy rebuild handle it is only correct in
    eager mode. ``_o_proj`` runs during graph capture, so a captured graph holds
    the buffer's address and replays the einsum without re-entering the builder:
    a fresh allocation would leave it reading freed memory. Rebuild into the
    original storage instead.

    Must run after the live FP8 parameters have been reinstated, otherwise the
    dequantization reads the staging buffers.

    Only ROCm DeepSeek-V4 builds this cache, hence the guard below.
    """
    if torch.version.hip is None or not is_deepseek_v4_model(model):
        return

    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _get_cached_wo_a_bf16

    # The cache was built inside the forward pass, so it is an inference tensor
    # and PyTorch refuses to mutate it outside InferenceMode.
    with torch.inference_mode():
        for module in model.modules():
            live = getattr(module, "_dsv4_wo_a_bf16", None)
            if live is None:
                continue
            n_local_groups, o_lora_rank, hidden_dim = live.shape
            del module._dsv4_wo_a_bf16
            rebuilt = _get_cached_wo_a_bf16(module, n_local_groups, o_lora_rank, hidden_dim)
            if rebuilt.data_ptr() != live.data_ptr():
                live.copy_(rebuilt)
            module._dsv4_wo_a_bf16 = live


_MODELOPT_INPUT_SCALES: dict[str, torch.Tensor] | None = None

# Calibrated activation scales from the Nemotron-3 Super FP8 export. Weight
# scales are recomputed from the live BF16 tensors; these are not.
_NEMOTRON_FP8_REFERENCE = (
    "/mnt/weka/cache/hub/models--nvidia--NVIDIA-Nemotron-3-Super-120B-A12B-FP8"
    "/snapshots/7d7e5797b8a3c7abbab54033b6004e93e8b6bc91"
)


def _modelopt_lookup_name(name: str) -> str:
    """vLLM modules live under ``model.``; the bridge still says ``backbone.``."""
    if name.startswith("backbone."):
        return "model." + name[len("backbone.") :]
    return name


def _load_modelopt_input_scales() -> dict[str, torch.Tensor]:
    global _MODELOPT_INPUT_SCALES
    if _MODELOPT_INPUT_SCALES is not None:
        return _MODELOPT_INPUT_SCALES

    import json
    import os

    from safetensors import safe_open

    snap = os.environ.get("NEMOTRON_FP8_REFERENCE", _NEMOTRON_FP8_REFERENCE)
    index_path = os.path.join(snap, "model.safetensors.index.json")
    weight_map = json.load(open(index_path))["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        if name.endswith("input_scale"):
            by_shard.setdefault(shard, []).append(name)

    scales: dict[str, torch.Tensor] = {}
    for shard, names in by_shard.items():
        with safe_open(os.path.join(snap, shard), framework="pt") as handle:
            for name in names:
                scales[name] = handle.get_tensor(name).reshape(()).float()
    logger.info("Loaded %d ModelOpt FP8 activation scales from %s", len(scales), snap)
    _MODELOPT_INPUT_SCALES = scales
    return scales


def _per_tensor_fp8(weight: torch.Tensor):
    """Match ModelOpt FP8: scale = amax / fp8_max, stored so bf16 ≈ fp8 * scale.

    The amax runs on GPU. Doing it on CPU for every routed expert (tens of
    thousands of tensors) pegs one core for many minutes on each weight sync.
    """
    values = weight.detach()
    if values.device.type != "cuda" and torch.cuda.is_available():
        values = values.to(device="cuda", dtype=torch.float32)
    else:
        values = values.float()
    amax = values.abs().amax().clamp(min=1e-12)
    scale = (amax / torch.finfo(torch.float8_e4m3fn).max).reshape(()).to(dtype=torch.float32)
    quantized = (values / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    if quantized.device != weight.device:
        quantized = quantized.to(device=weight.device)
        scale = scale.to(device=weight.device)
    return quantized, scale


def _expand_nemotron_packed_experts(weights):
    """Split packed NemotronH expert tensors into the per-expert keys vLLM loads.

    Megatron-Bridge exports ``mixer.experts.up_proj`` / ``down_proj`` as one
    ``[num_experts, ...]`` tensor. vLLM's non-gated loader ignores that fused
    name and only copies ``experts.{id}.up_proj.weight``. Leaving the packed
    tensor unmatched keeps the dummy expert init.
    """
    expanded = 0
    for name, tensor in weights:
        proj = None
        if tensor.dim() == 3 and ".mixer.experts." in name:
            for candidate in ("up_proj", "down_proj"):
                if name.endswith(f".mixer.experts.{candidate}") or name.endswith(f".mixer.experts.{candidate}.weight"):
                    proj = candidate
                    break
        if proj is None:
            yield name, tensor
            continue
        marker = f".mixer.experts.{proj}"
        base = name[: name.rfind(marker)]
        for expert_id in range(tensor.shape[0]):
            expanded += 1
            yield (
                f"{base}.mixer.experts.{expert_id}.{proj}.weight",
                tensor[expert_id].contiguous(),
            )
        del tensor
    if expanded:
        logger.warning("Split packed Nemotron experts into %d per-expert FP8 keys", expanded)


def _is_routed_expert_weight(name: str) -> bool:
    """Megatron-Bridge already emits one 2D tensor per expert.

    Those names are ``mixer.experts.{id}.up_proj.weight``. ``is_fp8_weight``
    only accepts a module it can walk to, and routed experts live inside one
    fused MoE parameter, so the walk misses them. They were forwarded as
    BF16, vLLM left the FP8 expert slots at dummy init, and the rollout
    entropy stayed high. Packed ``[num_experts, ...]`` tensors are a
    different export and are split before this check.
    """
    if ".mixer.experts." not in name or not name.endswith(".weight"):
        return False
    head, proj, leaf = name.rsplit(".", 2)
    if leaf != "weight" or proj not in ("up_proj", "down_proj"):
        return False
    expert_id = head.rsplit(".", 1)[-1]
    return expert_id.isdigit()


def _quant_modelopt_per_tensor(weights, model):
    scales = _load_modelopt_input_scales()
    quantized_count = 0
    routed_count = 0
    for name, tensor in weights:
        # Refit already ran this quantizer in ``quant_weights``. A second pass
        # from the wrapped ``load_weights`` must copy the fp8 bytes through.
        if tensor.dtype == torch.float8_e4m3fn:
            yield (name, tensor)
            continue
        lookup = _modelopt_lookup_name(name)
        routed_expert = _is_routed_expert_weight(name)
        if not routed_expert and not is_fp8_weight(lookup, model):
            yield (name, tensor)
            continue
        if not name.endswith("weight"):
            yield (name, tensor)
            continue
        if routed_expert:
            routed_count += 1

        quantized, weight_scale = _per_tensor_fp8(tensor)
        quantized_count += 1
        if quantized_count % 2000 == 0:
            logger.warning("ModelOpt FP8 quantize progress: %d weights", quantized_count)
        stem = name[: -len("weight")]
        input_name = stem + "input_scale"
        candidates = [input_name]
        if stem.startswith("model."):
            candidates.append("backbone." + stem[len("model.") :] + "input_scale")
        elif stem.startswith("backbone."):
            candidates.append("model." + stem[len("backbone.") :] + "input_scale")
        input_scale = next((scales[key] for key in candidates if key in scales), None)
        if input_scale is None:
            raise KeyError(
                f"No ModelOpt activation scale for {name}. "
                "The official FP8 checkpoint excludes this layer, or the export name does not match it."
            )
        yield (name, quantized)
        yield (stem + "weight_scale", weight_scale.to(device=tensor.device))
        yield (input_name, input_scale.to(device=tensor.device))
        del tensor, quantized
    if quantized_count:
        logger.warning(
            "ModelOpt FP8 quantize finished: %d weights (%d routed experts)",
            quantized_count,
            routed_count,
        )


def _install_nemotron_modelopt_load_quantizer():
    """Quantize the BF16 checkpoint inside vLLM's loader, before parameters are filled.

    ModelOpt FP8 treats the checkpoint as already serialized, so linear scales
    stay at ``finfo.min`` and MoE scales stay at the create-time default when
    the file is actually BF16. Step-1 generation uses this load. The actor sync
    quantizes later, which does not repair the weights already resident.
    Hooking ``DefaultModelLoader.load_weights`` covers the call the engine
    actually makes; patching the model class alone did not run on job 24371.
    """
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    current = DefaultModelLoader.load_weights
    if getattr(current, "_verl_modelopt_fp8", False):
        return

    def load_weights(self, model, model_config):
        quant = getattr(model, "quant_config", None)
        use_modelopt = _model_uses_modelopt_per_tensor_fp8(model)
        logger.warning(
            "vLLM weight load quant_config=%s method=%s modelopt_fp8=%s",
            type(quant).__name__ if quant is not None else None,
            getattr(quant, "quant_method", None),
            use_modelopt,
        )
        if use_modelopt:
            original_model_load = model.load_weights

            def model_load(weights):
                logger.warning("Quantizing BF16 checkpoint to ModelOpt per-tensor FP8 during vLLM load")
                return original_model_load(_quant_modelopt_per_tensor(weights, model))

            model.load_weights = model_load
        return current(self, model, model_config)

    load_weights._verl_modelopt_fp8 = True
    DefaultModelLoader.load_weights = load_weights


def _round_up(size: int, block: int) -> int:
    if block <= 1 or size % block == 0:
        return size
    return size + (block - size % block)


def _pad_end(tensor: torch.Tensor, dim: int, pad: int) -> torch.Tensor:
    if pad <= 0:
        return tensor
    spec: list[int] = []
    for axis in range(tensor.ndim - 1, -1, -1):
        spec.extend((0, pad if axis == dim else 0))
    return torch.nn.functional.pad(tensor, spec, value=0)


def _shard_pad_dim(tensor: torch.Tensor, dim: int, tp: int, padded_local: int) -> torch.Tensor:
    local = tensor.shape[dim] // tp
    if padded_local == local:
        return tensor
    extra = padded_local - local
    parts = tensor.split(local, dim=dim)
    return torch.cat([_pad_end(part, dim, extra) for part in parts], dim=dim)


def pad_block_tp_shards(tensor: torch.Tensor, tp: int, block: int = 128) -> torch.Tensor:
    """Pad every tensor-parallel shard so the stored dim is a multiple of ``block``.

    Padding the whole matrix and then slicing by the original shard size puts
    the pad on the last rank only, so block scales no longer line up with rank
    boundaries. Each shard is padded on its own, then concatenated. A dimension
    that is not split across ``tp`` is padded at the end.
    """
    if tensor.ndim != 2 or block <= 1:
        return tensor
    out = tensor
    for dim in range(2):
        full = out.shape[dim]
        # A TP-sharded dim is at least one block wide on each rank and still
        # misses the block boundary (672, 336). A short unsharded dim can also
        # be divisible by tp; padding that one per rank would inflate it.
        if tp > 1 and full % tp == 0:
            local = full // tp
            if local >= block and local % block != 0:
                padded_local = _round_up(local, block)
                parts = out.split(local, dim=dim)
                out = torch.cat([_pad_end(part, dim, padded_local - local) for part in parts], dim=dim)
                continue
        if full % block != 0:
            out = _pad_end(out, dim, _round_up(full, block) - full)
    return out


def pad_weight_for_block_param(
    name: str,
    tensor: torch.Tensor,
    model,
    tp: int,
    block: int = 128,
) -> torch.Tensor:
    """Pad a checkpoint tensor so it matches the padded parameter vLLM allocated.

    Only a dimension whose parameter is the block-padded TP shard is changed.
    Expert weights that stay at the full intermediate size (2688, already a
    multiple of 128) are left alone. Fused projections whose parameter width
    is not ``round_up(full / tp)`` are left alone too.
    """
    if tensor.ndim != 2 or tp <= 1:
        return tensor
    lookup = _modelopt_lookup_name(name)
    try:
        module = get_module_from_param_name(model, lookup)
    except Exception:
        return tensor
    if module is None:
        return tensor

    if _is_routed_expert_weight(name):
        moe = getattr(module, "moe_config", None)
        gated = bool(getattr(moe, "is_act_and_mul", False))
        if "down_proj" in name and hasattr(module, "w2_weight"):
            local = int(module.w2_weight.shape[-1])
            dim = 1
        elif hasattr(module, "w13_weight"):
            local = int(module.w13_weight.shape[1])
            if gated:
                local //= 2
            dim = 0
        else:
            return tensor
        full = tensor.shape[dim]
        if full % tp == 0 and local == _round_up(full // tp, block) and local != full // tp:
            return _shard_pad_dim(tensor, dim, tp, local)
        return tensor

    weight = getattr(module, "weight", None)
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return tensor
    out = tensor
    for dim in (0, 1):
        full = out.shape[dim]
        local_param = int(weight.shape[dim])
        if full % tp != 0:
            continue
        logical = full // tp
        if local_param == _round_up(logical, block) and local_param != logical:
            out = _shard_pad_dim(out, dim, tp, local_param)
    return out


def _rollout_tp_size() -> int:
    try:
        from vllm.distributed import get_tensor_model_parallel_world_size

        return max(int(get_tensor_model_parallel_world_size()), 1)
    except Exception:
        return 1


_blockwise_shape_patches_installed = False


def _install_blockwise_fp8_padding():
    """Allocate FP8 weights at the padded shard size and slice logical outputs.

    vLLM rejects a block-128 weight whose local output is not a multiple of
    128 (shared expert 672, routed expert 336). The pad stays in the parameter
    so the kernel's stored shape divides 128. The linear apply pads a short
    activation and drops the padded outputs before the next op.
    """
    global _blockwise_shape_patches_installed
    if _blockwise_shape_patches_installed or os.environ.get("VERL_FP8_BLOCKWISE", "0") != "1":
        return
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod, Fp8MoEMethod

    if not getattr(Fp8Config.from_config, "_verl_blockwise", False):
        original_from_config = Fp8Config.from_config.__func__

        def from_config(cls, config):
            inst = original_from_config(cls, config)
            if os.environ.get("VERL_FP8_BLOCKWISE", "0") == "1":
                inst.ignored_layers_match_mode = "substring"
            return inst

        from_config._verl_blockwise = True
        Fp8Config.from_config = classmethod(from_config)

    if not getattr(Fp8LinearMethod.create_weights, "_verl_blockwise", False):
        original_create = Fp8LinearMethod.create_weights
        original_apply = Fp8LinearMethod.apply

        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        ):
            if not self.block_quant or not self.weight_block_size:
                return original_create(
                    self,
                    layer,
                    input_size_per_partition,
                    output_partition_sizes,
                    input_size,
                    output_size,
                    params_dtype,
                    **extra_weight_attrs,
                )
            block_n, block_k = self.weight_block_size
            logical_out = list(output_partition_sizes)
            logical_in = input_size_per_partition
            padded_out = [_round_up(size, block_n) for size in logical_out]
            padded_in = _round_up(input_size_per_partition, block_k)
            layer._verl_fp8_logical_out = logical_out
            layer._verl_fp8_logical_in = logical_in
            original_create(
                self,
                layer,
                padded_in,
                padded_out,
                input_size,
                output_size,
                params_dtype,
                **extra_weight_attrs,
            )
            # The module's logical widths drive the next op. The parameter
            # itself stays at the padded size the kernel allocated.
            layer.logical_widths = logical_out
            layer.output_size_per_partition = sum(logical_out)
            layer.input_size_per_partition = logical_in

        def apply(self, layer, x, bias=None):
            if self.block_quant and getattr(layer, "_verl_fp8_logical_in", None) is not None:
                weight = layer.weight
                if weight.ndim == 2 and x.shape[-1] < weight.shape[1]:
                    x = _pad_end(x, x.ndim - 1, weight.shape[1] - x.shape[-1])
                output = original_apply(self, layer, x, bias)
                logical_parts = getattr(layer, "_verl_fp8_logical_out", None) or []
                logical_out = sum(logical_parts) if logical_parts else layer.output_size_per_partition
                if output.shape[-1] == logical_out:
                    return output
                if len(logical_parts) <= 1:
                    return output[..., :logical_out]
                block_n = self.weight_block_size[0]
                pieces = []
                cursor = 0
                for width in logical_parts:
                    pieces.append(output[..., cursor : cursor + width])
                    cursor += _round_up(width, block_n)
                return torch.cat(pieces, dim=-1)
            return original_apply(self, layer, x, bias)

        create_weights._verl_blockwise = True
        Fp8LinearMethod.create_weights = create_weights
        Fp8LinearMethod.apply = apply

    if not getattr(Fp8MoEMethod.create_weights, "_verl_blockwise", False):
        original_moe_create = Fp8MoEMethod.create_weights

        def create_moe_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        ):
            if self.block_quant and self.weight_block_size is not None:
                block_n, block_k = self.weight_block_size
                padded = _round_up(_round_up(intermediate_size_per_partition, block_n), block_k)
                if padded != intermediate_size_per_partition:
                    logger.warning(
                        "Padding MoE intermediate shard %d -> %d for block-%d FP8",
                        intermediate_size_per_partition,
                        padded,
                        block_n,
                    )
                    layer.intermediate_size_per_partition = padded
                    moe_config = getattr(layer, "moe_config", None)
                    if moe_config is not None:
                        moe_config.intermediate_size_per_partition = padded
                    intermediate_size_per_partition = padded
            return original_moe_create(
                self,
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )

        create_moe_weights._verl_blockwise = True
        Fp8MoEMethod.create_weights = create_moe_weights

    _blockwise_shape_patches_installed = True
    logger.warning("Installed block-128 FP8 shard padding")


def quant_weights(weights, model, quant_config, dtype=torch.bfloat16):
    """Quantize weights to FP8 format using a memory-efficient generator.


    Args:
        weights: Generator or iterable of (name, tensor) pairs
        model: The model to check for FP8 weight names
        quant_config: Quantization configuration with weight_block_size
        dtype: Data type for intermediate computation (default: bfloat16)

    Yields:
        Tuples of (name, tensor) for each weight and its scale
    """

    if is_deepseek_v4_model(model):
        yield from iter_deepseek_v4_weights(weights)
        return

    fp8_state.seen_params.clear()
    fp8_state.fp8_param_names.clear()
    if is_modelopt_per_tensor_fp8(quant_config):
        yield from _quant_modelopt_per_tensor(_expand_nemotron_packed_experts(weights), model)
        return
    blockwise = os.environ.get("VERL_FP8_BLOCKWISE", "0") == "1"
    if blockwise:
        weights = _expand_nemotron_packed_experts(weights)
    is_mxfp8_npu = is_mxfp8_vllm_ascend(quant_config)
    if is_mxfp8_npu:
        import torch_npu
    tp = _rollout_tp_size() if blockwise else 1
    block = list(getattr(quant_config, "weight_block_size", None) or [128, 128])
    padded_count = 0
    for k, v in weights:
        lookup = _modelopt_lookup_name(k) if blockwise else k
        routed = blockwise and _is_routed_expert_weight(k)
        if not routed and not is_fp8_weight(lookup, model):
            yield (k, v)
            continue

        # Cast the weight into fp8 and its scale factor
        if torch.distributed.get_rank() == 0:
            logger.debug(f"Quantizing to FP8 blockwise: {k}")
        if blockwise and v.ndim == 2:
            padded = pad_weight_for_block_param(k, v.to(dtype), model, tp, block[0])
            if padded.shape != v.shape:
                padded_count += 1
                if padded_count <= 8 and torch.distributed.get_rank() == 0:
                    logger.warning("Block FP8 padded %s %s -> %s (tp=%d)", k, tuple(v.shape), tuple(padded.shape), tp)
            v = padded
        if is_mxfp8_npu:
            param_lp, param_scale = torch_npu.npu_dynamic_mx_quant(
                v.to(dtype),
                axis=-1,
                dst_type=torch_npu.float8_e4m3fn,
            )
            param_scale = param_scale.flatten(-2, -1)
        else:
            param_lp, param_scale = scaled_fp8_blockwise(
                v.to(dtype),
                weight_block_size=quant_config.weight_block_size,
            )
        param_scale = param_scale.squeeze(-1)

        # Yield the quantized weight
        yield (k, param_lp)

        if is_mxfp8_npu:
            yield (k + "_scale", param_scale)
        else:
            yield (k + "_scale_inv", param_scale)

        # Explicitly delete original tensor reference to help GC
        del v, param_lp, param_scale
    if blockwise and padded_count and torch.distributed.get_rank() == 0:
        logger.warning("Block FP8 padded %d weights to a multiple of %d (tp=%d)", padded_count, block[0], tp)


def prepare_quanted_weights_for_loading(model):
    """Restore quantized params to the layout their ``weight_loader`` expects.

    Must run once before the first bucket, and pairs with
    ``process_quanted_weights_after_loading``, which re-applies the inference
    layout once the last bucket has landed. Each backend selects its own work
    by inspecting the model and returns an empty result when it finds nothing,
    so this is safe to call for any quantization scheme. The returned value is
    opaque reload state for the paired call.
    """
    restore_mxfp8_weights_for_loading(model)
    reload_state: dict[str, Any] = {
        "fp8_layers": stage_fp8_params_for_loading(model),
        "mxfp4_moe_modules": stage_mxfp4_moe_params_for_loading(model),
    }
    return reload_state


def process_quanted_weights_after_loading(model, reload_state):
    """Re-apply the inference layout undone by ``prepare_quanted_weights_for_loading``."""
    apply_mxfp8_transformation_after_loading(model)
    reload_state = reload_state or {}
    process_fp8_weights_after_loading(reload_state.get("fp8_layers") or [])
    process_mxfp4_moe_weights_after_loading(reload_state.get("mxfp4_moe_modules") or [])
    # Last: the rebuild reads ``wo_a``, which is only back in its inference
    # layout once the staged FP8 params above have been reinstated.
    refresh_rocm_attention_weight_caches(model)


def load_quanted_weights(weights, model_runner, is_drafter=False):
    if is_drafter:
        drafter = getattr(model_runner, "drafter", None)
        model = drafter.model if drafter is not None and hasattr(drafter, "model") else None
        assert model is not None, (
            "load_quanted_weights(is_drafter=True) requires model_runner.drafter.model "
            "to be present and non-None for FP8 weight loading."
        )
    else:
        model = model_runner.model
    quant_config = model_runner.vllm_config.quant_config
    vllm_dtype = model_runner.vllm_config.model_config.dtype

    weights = list(weights)
    weights_quantized = quant_weights(weights, model, quant_config, dtype=vllm_dtype)

    # Monkey patch the param class to their subclass, as certain models
    # will check the param type to call the proper weightloader
    for name, param in model.named_parameters():
        # Stable handle on the qualified name so the loaders below can name the
        # offending parameter when a shape check fails.
        param._verl_qualname = name
        if hasattr(param, "subclass_type"):
            param.orig_type = param.__class__
            param.__class__ = param.subclass_type
    # Finally load the weights into vllm.
    # MTP completeness check assumes a single full-checkpoint load; in RL refit
    # weights arrive bucketed, so disable it (like vLLM's own NCCL/IPC engines).
    # ``nullcontext`` covers older vLLM without the guard.
    try:
        from vllm.model_executor.model_loader.mtp_validation import disable_mtp_completeness_check
    except ImportError:
        disable_mtp_completeness_check = nullcontext
    try:
        with disable_mtp_completeness_check():
            loaded_params = model.load_weights(weights_quantized)
    finally:
        # Undo the type change above to the original type
        for name, param in model.named_parameters():
            if hasattr(param, "orig_type"):
                param.__class__ = param.orig_type
                del param.orig_type

    return loaded_params


_collective_autotune_installed = False


def _install_collective_flashinfer_autotune():
    """Keep FlashInfer autotune cache hits identical across the tune group.

    The on-disk autotune cache is written by rank 0 only. On the next launch
    that rank cache-hits ``trtllm::fused_moe::gemm1`` and skips profiling,
    while the other expert-parallel ranks miss and enter
    ``_profile_single_kernel``'s timing all-reduce. Rank 0 never arrives, so
    engine warmup sits forever after CUDA graph capture. A hit is honored
    only when every rank hits; otherwise every rank profiles the same tactics.
    """
    global _collective_autotune_installed
    if _collective_autotune_installed:
        return
    _collective_autotune_installed = True
    try:
        import flashinfer.autotuner.autotuner as autotuner_mod
        from flashinfer.autotuner.autotuner import AutoTuner
    except ImportError:
        logger.info("FlashInfer autotuner is not importable; collective cache agreement not installed")
        return

    original = AutoTuner.search_cache
    logged_demotion = False

    def search_cache_collective(self, *args, **kwargs):
        nonlocal logged_demotion
        result = original(self, *args, **kwargs)
        group = autotuner_mod._tune_process_group
        if group is None:
            return result
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            return result
        backend = str(dist.get_backend(group)).lower()
        device = "cuda" if backend == "nccl" else "cpu"
        flag = torch.tensor([1 if result[0] else 0], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        if int(flag.item()) == 0:
            if result[0] and not logged_demotion:
                logged_demotion = True
                logger.warning(
                    "FlashInfer autotune cache hit was not shared by every rank; "
                    "profiling together so the tactic all-reduce cannot deadlock"
                )
            return False, 0, -1, None
        return result

    AutoTuner.search_cache = search_cache_collective
    logger.warning("Installed collective FlashInfer autotune cache agreement")


def apply_vllm_quant_patches():
    """Install the vLLM patches the refit path depends on. Must run pre-engine.

    These have to be in place before the engine builds, because recording each
    layer's checkpoint layout happens inside the patched hook during the
    initial load. The mxfp4 path needs no startup patch -- it derives the
    checkpoint layout from the quant method and patches ``replace_parameter``
    only for the duration of its own post-processing call.
    """
    _install_collective_flashinfer_autotune()
    _install_blockwise_fp8_padding()
    if fp8_state.vllm_patches:
        logger.debug("vLLM quantization patches already applied")
        return

    _install_nemotron_modelopt_load_quantizer()
    for patcher in build_fp8_method_patchers(_get_vllm_version()):
        patcher.start()
        fp8_state.vllm_patches.append(patcher)
