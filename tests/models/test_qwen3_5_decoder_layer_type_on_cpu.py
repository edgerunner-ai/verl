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
"""The patched Qwen3.5 decoder layer must dispatch on ``layer_type`` (older transformers) and ``block_type`` (5.14+)."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
from verl.models.transformers.qwen3_5 import qwen3_5_decoder_layer_forward  # noqa: E402


def _layer(**type_attr):
    calls = []

    def linear_attn(hidden_states, **kwargs):
        calls.append("linear_attention")
        return torch.zeros_like(hidden_states)

    def self_attn(hidden_states, **kwargs):
        calls.append("full_attention")
        return torch.zeros_like(hidden_states), None

    layer = SimpleNamespace(
        input_layernorm=lambda x: x,
        post_attention_layernorm=lambda x: x,
        mlp=torch.zeros_like,
        linear_attn=linear_attn,
        self_attn=self_attn,
        **type_attr,
    )
    return layer, calls


@pytest.mark.parametrize("attr", ["layer_type", "block_type"])
@pytest.mark.parametrize("kind", ["linear_attention", "full_attention"])
def test_dispatch_on_either_attribute_name(attr, kind):
    layer, calls = _layer(**{attr: kind})
    x = torch.ones(1, 3, 4)
    out = qwen3_5_decoder_layer_forward(layer, x, position_embeddings=(None, None))
    assert calls == [kind]
    torch.testing.assert_close(out, x)
