# Copyright 2026 Bytedance Ltd. and/or its affiliates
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


import torch

from verl.workers.engine.fsdp.utils import unfuse_moe_params


def _collect(weights, model_type):
    return [item for item in unfuse_moe_params(weights, model_type)]


def test_qwen_moe_packed_weights_are_expanded_per_expert():
    gate_up = torch.randn(2, 6, 8)
    down = torch.randn(2, 8, 3)

    converted = _collect(
        [
            ("model.layers.0.mlp.experts.gate_up_proj", gate_up),
            ("model.layers.0.mlp.experts.down_proj", down),
        ],
        "qwen3_moe",
    )

    assert [name for name, _ in converted] == [
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.1.gate_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.experts.1.down_proj.weight",
    ]
    assert [tensor.shape for _, tensor in converted] == [
        (3, 8),
        (3, 8),
        (3, 8),
        (3, 8),
        (8, 3),
        (8, 3),
    ]


def test_nemotron_h_packed_experts_are_expanded_per_expert():
    up = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    down = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    shared = torch.randn(4, 4)

    converted = _collect(
        [
            ("model.layers.3.mixer.experts.up_proj", up),
            ("model.layers.3.mixer.experts.down_proj", down),
            ("model.layers.3.mixer.shared_experts.up_proj.weight", shared),
            ("model.layers.3.mixer.A_log", torch.zeros(4)),
        ],
        "nemotron_h",
    )

    assert [name for name, _ in converted] == [
        "model.layers.3.mixer.experts.0.up_proj.weight",
        "model.layers.3.mixer.experts.1.up_proj.weight",
        "model.layers.3.mixer.experts.0.down_proj.weight",
        "model.layers.3.mixer.experts.1.down_proj.weight",
        "model.layers.3.mixer.shared_experts.up_proj.weight",
        "model.layers.3.mixer.A_log",
    ]
    assert torch.equal(converted[0][1], up[0])
    assert torch.equal(converted[1][1], up[1])
    assert torch.equal(converted[2][1], down[0])
    assert torch.equal(converted[3][1], down[1])
    assert converted[4][1] is shared


def test_gpt_oss_packed_weights_are_not_expanded():
    gate_up = torch.randn(2, 8, 6)
    down = torch.randn(2, 3, 8)
    weights = [
        ("model.layers.0.mlp.experts.gate_up_proj", gate_up),
        ("model.layers.0.mlp.experts.down_proj", down),
    ]

    converted = _collect(weights, "gpt_oss")

    assert [name for name, _ in converted] == [name for name, _ in weights]
    assert converted[0][1] is gate_up
    assert converted[1][1] is down
    assert converted[0][1].shape == (2, 8, 6)
    assert converted[1][1].shape == (2, 3, 8)
