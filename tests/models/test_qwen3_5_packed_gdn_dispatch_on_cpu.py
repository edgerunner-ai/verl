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
"""Packed (use_remove_padding) Qwen3.5 GDN dispatch must not leak state across rows.

transformers' torch fallback ``torch_chunk_gated_delta_rule`` takes ``**kwargs`` and ignores ``cu_seqlens``. It
must therefore take the per-row split path, and the packed output must equal running each row alone. A kernel that
declares ``cu_seqlens`` by name (as FLA's does) must receive it.
"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule  # noqa: E402

from verl.models.transformers.qwen3_5 import _call_accepts_kwarg, _packed_chunk_gated_delta_rule  # noqa: E402


def _inputs(lengths, heads=2, dk=8, dv=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    total = sum(lengths)
    q = torch.randn(1, total, heads, dk, generator=gen)
    k = torch.randn(1, total, heads, dk, generator=gen)
    v = torch.randn(1, total, heads, dv, generator=gen)
    g = -torch.rand(1, total, heads, generator=gen) * 0.1  # slow decay, so a leak would be large
    beta = torch.rand(1, total, heads, generator=gen)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.long)
    return q, k, v, g, beta, cu


def test_var_keyword_is_not_cu_seqlens_support():
    def named(q, k, v, cu_seqlens=None, **kwargs):
        return None

    def only_kwargs(q, k, v, **kwargs):
        return None

    assert _call_accepts_kwarg(named, "cu_seqlens")
    assert not _call_accepts_kwarg(only_kwargs, "cu_seqlens")
    assert not _call_accepts_kwarg(torch_chunk_gated_delta_rule, "cu_seqlens")


@pytest.mark.parametrize("lengths", [[3, 64, 130], [70, 1, 129, 64]])
def test_torch_fallback_packed_equals_per_row(lengths):
    q, k, v, g, beta, cu = _inputs(lengths)
    module = SimpleNamespace(chunk_gated_delta_rule=torch_chunk_gated_delta_rule)
    packed, _ = _packed_chunk_gated_delta_rule(module, q, k, v, g, beta, cu, cu.clone())

    rows = []
    for s, e in zip(cu[:-1].tolist(), cu[1:].tolist(), strict=True):
        out, _ = torch_chunk_gated_delta_rule(
            q[:, s:e],
            k[:, s:e],
            v[:, s:e],
            g=g[:, s:e],
            beta=beta[:, s:e],
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        rows.append(out)
    torch.testing.assert_close(packed, torch.cat(rows, dim=1), rtol=0, atol=1e-6)

    # Rewriting the first row must not change any later row.
    q2 = q.clone()
    q2[:, : lengths[0]] = torch.randn_like(q2[:, : lengths[0]])
    v2 = v.clone()
    v2[:, : lengths[0]] = torch.randn_like(v2[:, : lengths[0]])
    packed2, _ = _packed_chunk_gated_delta_rule(module, q2, k, v2, g, beta, cu, cu.clone())
    assert torch.equal(packed[:, lengths[0] :], packed2[:, lengths[0] :])


def test_named_cu_seqlens_kernel_receives_it():
    seen = {}

    def kernel(
        q,
        k,
        v,
        g=None,
        beta=None,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
    ):
        seen["cu_seqlens"], seen["cu_seqlens_cpu"] = cu_seqlens, cu_seqlens_cpu
        return torch.zeros_like(v), None

    q, k, v, g, beta, cu = _inputs([5, 7])
    _packed_chunk_gated_delta_rule(SimpleNamespace(chunk_gated_delta_rule=kernel), q, k, v, g, beta, cu, cu.clone())
    assert torch.equal(seen["cu_seqlens"], cu) and torch.equal(seen["cu_seqlens_cpu"], cu)
