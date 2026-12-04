# Copyright 2026 Edgerunner AI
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

import importlib.util
from pathlib import Path

import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "weight_update_utils_drop_vision", _REPO_ROOT / "verl/workers/rollout/vllm_rollout/weight_update_utils.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def _text_only():
    """Shape of vLLM's Qwen3_5ForCausalLM: model.layers.*, model.embed_tokens; no vision tower."""
    m = torch.nn.Module()
    m.model = torch.nn.Module()
    m.model.embed_tokens = torch.nn.Embedding(4, 2)
    m.model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    return m


def _with_vision():
    m = _text_only()
    m.visual = torch.nn.Module()
    m.visual.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
    return m


def test_qwen35_text_only_sync_names():
    """Names Qwen3.5's FSDP actor sends to a text-only vLLM model (job 27540), as _update_weights prepares them."""
    t = torch.ones(1)
    sent = [
        ("model.language_model.layers.0.linear_attn.in_proj_qkvz.weight", t),
        ("model.visual.blocks.0.attn.qkv.weight", t),
        ("visual.merger.mlp.0.weight", t),
        ("lm_head.weight", t),
    ]
    model = _text_only()
    weights = _mod.ensure_tied_embed_aliases(sent, include_language_model_alias=hasattr(model, "language_model"))
    out = _mod.drop_vision_weights_without_target(model, weights)
    assert [n for n, _ in out] == [
        "model.language_model.layers.0.linear_attn.in_proj_qkvz.weight",
        "lm_head.weight",
        "model.embed_tokens.weight",
    ]


def test_noop_when_model_has_vision_tower():
    t = torch.ones(1)
    sent = [("visual.blocks.0.weight", t), ("model.layers.0.weight", t)]
    assert _mod.drop_vision_weights_without_target(_with_vision(), sent) == sent


def test_noop_without_vision_tensors():
    t = torch.ones(1)
    sent = [("model.layers.0.weight", t), ("lm_head.weight", t)]
    assert _mod.drop_vision_weights_without_target(_text_only(), sent) is sent


def test_only_visual_path_components_match():
    t = torch.ones(1)
    sent = [("model.layers.0.mlp.nonvisual.weight", t), ("model.layers.0.visual_proj.weight", t)]
    assert _mod.drop_vision_weights_without_target(_text_only(), sent) is sent
