"""LTX v made inside the head-group pipeline (CPU): the grouped to_v rows stay out of the state dict, a loaded state
dict ends the grouping, and the caller only enters produced() where it may run."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")
pytest.importorskip("ulysses_head_pipeline")

from ltx_core.model.transformer.attention import Attention  # noqa: E402
from ltx_core.multigpu.transformer import attention as multigpu  # noqa: E402

HEADS, DIM, WORLD, GROUPS = 8, 8, 2, 2  # 4 heads per rank in two groups of 2


def grouped_attention() -> tuple[Attention, dict[str, torch.Tensor]]:
    torch.manual_seed(0)
    attn = Attention(query_dim=HEADS * DIM, heads=HEADS, dim_head=DIM)
    original = {key: value.clone() for key, value in attn.state_dict().items()}
    multigpu._group_v_rows(attn, WORLD, GROUPS, HEADS // WORLD // GROUPS, DIM)
    return attn, original


def test_grouping_permutes_the_live_rows():
    # Given / When: to_v's rows are grouped for the pipeline
    attn, original = grouped_attention()
    # Then: the parameter itself is in head-group order, and _v_unpermuted still gives the original projection
    assert not torch.equal(attn.to_v.weight, original["to_v.weight"])
    x = torch.randn(1, 3, HEADS * DIM)
    reference = torch.nn.functional.linear(x, original["to_v.weight"], original["to_v.bias"])
    assert torch.equal(attn._v_unpermuted(x), reference)


def test_the_state_dict_keeps_checkpoint_order_while_grouped():
    # Given: grouped to_v rows
    attn, original = grouped_attention()
    # When: the module's state dict is taken
    saved = attn.state_dict()
    # Then: to_v's weight and bias are in checkpoint order, every other entry as before
    assert set(saved) == set(original)
    assert all(torch.equal(saved[key], original[key]) for key in original)


def test_loading_a_state_dict_ends_the_grouping_and_regrouping_works():
    # Given: grouped rows and a checkpoint-order state dict
    attn, original = grouped_attention()
    # When: the state dict is loaded
    attn.load_state_dict(original)
    # Then: rows and projection are in checkpoint order and no inverse is applied
    assert attn._v_group_key is None and attn._v_inverse is None
    assert torch.equal(attn.to_v.weight, original["to_v.weight"])
    # and the next grouping permutes the loaded rows again, still saving checkpoint order
    multigpu._group_v_rows(attn, WORLD, GROUPS, HEADS // WORLD // GROUPS, DIM)
    assert not torch.equal(attn.to_v.weight, original["to_v.weight"])
    assert torch.equal(attn.state_dict()["to_v.weight"], original["to_v.weight"])


@pytest.mark.parametrize("chunks,factory,expected", [(0, object(), False), (2, None, False), (2, object(), True)])
def test_produces_v_needs_chunks_and_a_transport(monkeypatch, chunks, factory, expected):
    # Given: the options and the manager's transport
    monkeypatch.setattr(multigpu, "OPTIONS", replace(multigpu.OPTIONS, produced_v_chunks=chunks))
    wrapper = object.__new__(multigpu.PipelinedAll2AllAttention)
    wrapper.manager = SimpleNamespace(pipeline_transport_factory=factory)
    # When / Then: the caller enters produced() only where it may run
    assert wrapper.produces_v is expected
