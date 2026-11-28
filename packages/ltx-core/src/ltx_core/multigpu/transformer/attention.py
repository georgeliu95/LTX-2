from ulysses_head_pipeline import collective_ops as rdma_ops
from dataclasses import dataclass

import torch
import torch.distributed as dist

from ltx_core.model.transformer.attention import AttentionCallable, MaskedAttentionCallable

# Mirrors the kernel's DEFAULT_BARRIER_TIMEOUT_SECONDS (configs.cuh), which All2All converts to
# cycles via the device peak SM clock. Stored so the timeout can be read back to reset after a raise.
_DEFAULT_ALL2ALL_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class PipelineOptions:
    """Ulysses exchange options, set by the embedding application (Sol-H3-Spark) on ``OPTIONS`` before the
    AttentionManager and its attention wrappers are built; the defaults are plain LTX-2.

    groups: head groups per rank of the pipelined self-attention exchanges (PipelinedAll2AllAttention when > 1).
    checks: compare the first N pipelined calls with the unpipelined exchange. async_qkv: experimental asynchronous
    q/k/v exchange. coalesce_audio_kv: one packed exchange for the audio cross-attention K and V (needs
    pack_in_graph). pack_in_graph: the head pack before each exchange is graph code (NCCLAll2All
    send_recv_heads_packed). graph_break_probe: diagnosis, the unpipelined fallback run outside the compiled graph."""
    groups: int = 1
    checks: int = 0
    async_qkv: bool = False
    coalesce_audio_kv: bool = False
    pack_in_graph: bool = False
    graph_break_probe: bool = False
    produced_v_chunks: int = 0  # self-attention v made inside a transport pipeline in this many chunks; 0: off


OPTIONS = PipelineOptions()


class AttentionManager:
    def __init__(
        self,
        max_tokens: int,
        num_heads: int,
        head_dim: int,
        tensor_dtype: torch.dtype,
        group: torch.distributed.ProcessGroup,
        copy_out_: bool = False,
    ) -> None:
        # Lazy: ltx_kernels is an optional GPU-only dep, and this constructor already
        # requires CUDA -- so importing it here (not at module scope) keeps the multigpu
        # modules importable without the kernels installed (e.g. CPU CI test collection).
        from ltx_kernels import All2All  # noqa: PLC0415

        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.max_tokens = max_tokens
        hidden_dim = num_heads * head_dim
        num_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self.copy_out = copy_out_
        options = OPTIONS
        self.async_qkv = options.async_qkv
        self.coalesce_audio_kv = options.coalesce_audio_kv
        if self.coalesce_audio_kv and self.async_qkv:
            raise ValueError("audio K/V coalescing requires synchronous pack_in_graph exchanges")
        buffer_seqlen = (max_tokens + self.world_size - 1) // self.world_size
        self.all2all_heads, self.all2all_q = (
            All2All(
                rank=self.rank,
                world_size=self.world_size,
                seqlen=buffer_seqlen,
                hidden_dim=hidden_dim,
                num_sms=num_sms,
                tensor_dtype=tensor_dtype,
                group=group,
            )
            for _ in range(2)
        )
        self.all2all_k, self.all2all_v = (
            All2All(
                rank=self.rank,
                world_size=self.world_size,
                seqlen=buffer_seqlen,
                hidden_dim=hidden_dim,
                num_sms=num_sms,
                tensor_dtype=tensor_dtype,
                group=group,
            )
            if not self.copy_out
            else self.all2all_q
            for _ in range(2)
        )
        self.group = group
        self._all2all_timeout_seconds = _DEFAULT_ALL2ALL_TIMEOUT_SECONDS
        # v4 head-group pipeline (PipelinedAll2AllAttention, ulysses_head_pipeline): its NCCL exchanges use their own
        # communicator with a high-priority internal stream, so that a group's NCCL
        # kernel gets SMs while the attention grid runs.
        # v4 pack_in_graph: the head pack before each exchange is graph code (NCCLAll2All send_recv_heads_packed), so
        # Inductor writes it from the producing kernel instead of a separate copy.
        self.pack_in_graph = (
            options.pack_in_graph
            and self.world_size > 1
            and hasattr(self.all2all_q, "send_recv_heads_packed")
        )
        if self.coalesce_audio_kv and not self.pack_in_graph:
            raise ValueError("audio K/V coalescing requires pack_in_graph and a packed transport")
        self.pipeline_groups = options.groups
        self.pipeline_group = None
        if self.pipeline_groups > 1 and self.world_size > 1:
            ranks = dist.get_process_group_ranks(group) if group is not None else list(range(self.world_size))
            self.pipeline_group = dist.new_group(ranks=ranks, backend="gloo")
        # Optional transport for the pipeline's exchanges instead of NCCL (2 ranks), set by the caller before the first
        # pipelined call: a ulysses_head_pipeline transport factory (group, nbytes, slots) -> transport, e.g.
        # ulysses_head_pipeline.spark_rdma.factory(...) (RDMA from host-pinned buffers on DGX Spark, which has no
        # GPUDirect RDMA). If creating it fails on either rank, both keep NCCL.
        self.pipeline_transport_factory = None
        self.pipeline = None  # ulysses_head_pipeline.HeadGroupPipeline, made at the first pipelined call

    def set_seqlen_all2all(self, seqlens: list[int]) -> None:
        # Route through the wrappers so the registered custom ops' fake-impl
        # shape info gets updated alongside the C++ runtime's rank_tokens.
        self.all2all_q.set_rank_tokens(seqlens)
        self.all2all_k.set_rank_tokens(seqlens)
        self.all2all_v.set_rank_tokens(seqlens)
        self.all2all_heads.set_rank_tokens(seqlens)

    @property
    def all2all_timeout_seconds(self) -> float:
        """The all2all barrier (deadlock-detection) timeout, in seconds, applied to every instance."""
        return self._all2all_timeout_seconds

    @all2all_timeout_seconds.setter
    def all2all_timeout_seconds(self, seconds: float) -> None:
        # Raise it for the first ``torch.compile`` forward -- where one rank's recompile can delay its
        # all2all kernel launch past the steady-state timeout, tripping the barrier -- then reset to
        # the prior value. ``all2all_k``/``all2all_v`` may alias ``all2all_q`` (copy-out path);
        # setting twice is idempotent. Fan out first (it validates) so a rejected value leaves the
        # stored steady-state value untouched.
        for a2a in (self.all2all_q, self.all2all_k, self.all2all_v, self.all2all_heads):
            a2a.set_timeout_seconds(seconds)
        self._all2all_timeout_seconds = seconds

    def send_recv_qkv(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.async_qkv:
            t_q, t_k, t_v = self.all2all_q.send_recv_async([q, k, v], copy_out=self.copy_out)
            return t_q, t_k, t_v
        if self.pack_in_graph:
            return (
                self.all2all_q.send_recv_heads_packed(q),
                self.all2all_k.send_recv_heads_packed(k),
                self.all2all_v.send_recv_heads_packed(v),
            )
        t_q = self.all2all_q.send_recv_heads(q, copy_out=self.copy_out)
        t_k = self.all2all_k.send_recv_heads(k, copy_out=self.copy_out)
        t_v = self.all2all_v.send_recv_heads(v, copy_out=self.copy_out)
        return t_q, t_k, t_v

    def gather_heads(self, heads_local: torch.Tensor) -> torch.Tensor:
        out = self.all2all_heads.gather_heads(heads_local, copy_out=self.copy_out)
        return out


class _All2AllRedistribute:
    """Shared redistribute/gather pipeline for self-attention SP wrappers.
    Folds the head dim view-and-shuffle so the masked and unmasked variants only
    have to choose how to invoke the inner attention (with or without the mask
    kwarg) -- the rest of the SP plumbing is identical.
    """

    def __init__(self, manager: AttentionManager) -> None:
        self.manager = manager

    def redistribute(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        if heads % self.manager.world_size != 0:
            raise ValueError(f"heads ({heads}) must be divisible by world_size ({self.manager.world_size})")

        head_dim = q.shape[-1] // heads
        q = q.view(q.shape[0], q.shape[1], heads, head_dim)
        k = k.view(k.shape[0], k.shape[1], heads, head_dim)
        v = v.view(v.shape[0], v.shape[1], heads, head_dim)

        t_q, t_k, t_v = self.manager.send_recv_qkv(q, k, v)
        local_heads = heads // self.manager.world_size

        # `flatten` / `unflatten` collapse only the head dims, avoiding a `-1` in the
        # seq position -- that would otherwise be ambiguous if the seq is 0 for a
        # zero-token modality.
        t_q = t_q.flatten(-2)
        t_k = t_k.flatten(-2)
        t_v = t_v.flatten(-2)
        return t_q, t_k, t_v, local_heads, head_dim

    def gather(self, hidden_states: torch.Tensor, local_heads: int, head_dim: int) -> torch.Tensor:
        hidden_states = hidden_states.unflatten(-1, (local_heads, head_dim))
        hidden_states = self.manager.gather_heads(hidden_states)
        return hidden_states.flatten(-2)


class All2AllAttention(AttentionCallable):
    def __init__(self, manager: AttentionManager, original_attention: AttentionCallable):
        self._sp = _All2AllRedistribute(manager)
        self.original_attention = original_attention

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
    ) -> torch.Tensor:
        t_q, t_k, t_v, local_heads, head_dim = self._sp.redistribute(q, k, v, heads)
        hidden_states = self.original_attention(q=t_q, k=t_k, v=t_v, heads=local_heads)
        return self._sp.gather(hidden_states, local_heads, head_dim)


class PipelinedAll2AllAttention(AttentionCallable):
    """Self-attention SP wrapper with the Ulysses exchanges pipelined over head groups (v4, PipelineOptions.groups).

    The schedule is ulysses_head_pipeline.HeadGroupPipeline (gitlab-master georgel/ulysses-head-pipeline; imported
    only when enabled): each rank's local heads (heads / world) split into G groups; after one pack of q, k, v, every
    group's exchange is queued at once on the pipeline's high-priority exchange stream (NCCL on the manager's own
    communicator, or the manager's transport), the attention of group g runs as soon as its data arrived, and each
    group's output goes back to its token owners as soon as its attention is done. Separate collectives do not overlap
    on GB10: the attention grid takes every SM before the next NCCL kernel can start (h3-unified-20261027
    bench/bench_overlap.py). The inner attention is called once per group; Sol-Attn routes per (query block, head) and
    the dense path is per head too, so the result equals the unpipelined one (PipelineOptions.checks = N compares the
    first N calls in the run). Falls back to the unpipelined exchange for B != 1, cross-attention shapes or head counts
    G does not divide.
    """

    def __init__(self, manager: AttentionManager, original_attention: AttentionCallable):
        self._sp = _All2AllRedistribute(manager)
        self.manager = manager
        self.original_attention = original_attention
        # Set by the Stage 2 Sol-Attn adapter when its callable counts one layer per group sequence (part, parts).
        self.original_attention_accepts_parts = False
        self._checks = OPTIONS.checks
        self._graph_break_probe = OPTIONS.graph_break_probe

    def _reference(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, **kwargs: bool) -> torch.Tensor:
        t_q, t_k, t_v, local_heads, head_dim = self._sp.redistribute(q, k, v, heads)
        hidden_states = self.original_attention(q=t_q, k=t_k, v=t_v, heads=local_heads, **kwargs)
        return self._sp.gather(hidden_states, local_heads, head_dim)

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
    ) -> torch.Tensor:
        groups, world = self.manager.pipeline_groups, self.manager.world_size
        if (
            self.manager.pipeline_group is None
            or heads % (world * groups)
            or q.shape[0] != 1
            or k.shape != q.shape
            or v.shape != q.shape
        ):
            if self._graph_break_probe and q.shape[0] == 1 and k.shape == q.shape and v.shape == q.shape:
                return self._reference_outside_graph(q, k, v, heads)
            return self._reference(q, k, v, heads)
        return self._pipelined(q, k, v, heads, groups)

    # graph_break_probe (diagnosis): the unpipelined exchange, same values, run outside the compiled graph
    # exactly where _pipelined is, to tell the graph break's cost from the pipeline's.
    @torch.compiler.disable
    def _reference_outside_graph(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int) -> torch.Tensor:
        return self._reference(q, k, v, heads)

    @property
    def produces_v(self) -> bool:
        """Whether produced() may run: v chunks configured and a transport pipeline. Read by the caller inside its
        compiled graph, so that the packed route keeps its graph where v is not produced."""
        return OPTIONS.produced_v_chunks > 0 and self.manager.pipeline_transport_factory is not None

    @torch.compiler.disable
    def produced(self, q: torch.Tensor, k: torch.Tensor, x: torch.Tensor, attn: torch.nn.Module,
                 heads: int) -> torch.Tensor | None:
        """The pipelined self-attention with v made inside the pipeline, OPTIONS.produced_v_chunks v
        projections each covering consecutive head groups (to_v rows permuted once into head-group order), so
        group 0 is packed and posted before the rest of v exists. Each v element is the same cuBLASLt BF16 GEMM
        (bias epilogue) on the same row; q and k are the caller's. None where _pipelined would not run or has no
        transport (an NCCL pipeline takes packed inputs only)."""
        groups, world, chunks = self.manager.pipeline_groups, self.manager.world_size, OPTIONS.produced_v_chunks
        if (self.manager.pipeline_group is None or self.manager.pipeline_transport_factory is None
                or heads % (world * groups) or q.shape[0] != 1
                or k.shape != q.shape or self._checks > 0 or chunks <= 0 or groups % min(chunks, groups)):
            return None
        from ulysses_head_pipeline.pipeline import Produced  # noqa: PLC0415 -- optional, only when pipelined

        manager = self.manager
        if manager.pipeline is None:
            from ulysses_head_pipeline import HeadGroupPipeline  # noqa: PLC0415 -- optional, only when pipelined

            manager.pipeline = HeadGroupPipeline(
                manager.pipeline_group, groups, manager.pipeline_transport_factory, priority=-1, name="v4 transport"
            )
        _, t, hidden = q.shape
        head_dim = hidden // heads
        local = heads // world
        width = local // groups  # heads per group per rank
        chunks = min(chunks, groups)
        per = groups // chunks
        _group_v_rows(attn, world, groups, width, head_dim)
        qv = q.view(t, world, local, head_dim)
        kv = k.view(t, world, local, head_dim)
        made: dict[int, torch.Tensor] = {}
        rows = per * world * width * head_dim

        def produce(group: int) -> list[torch.Tensor]:
            chunk = group // per
            if chunk not in made:
                first = chunk * rows
                weight, bias = attn.to_v.weight, attn.to_v.bias
                if hasattr(weight, "to_local"):
                    weight, bias = weight.to_local(), bias.to_local()
                v = torch.nn.functional.linear(x, weight[first:first + rows], bias[first:first + rows])
                made[chunk] = v.view(t, per, world, width, head_dim)
            sl = slice(group * width, (group + 1) * width)
            return [qv[:, :, sl], kv[:, :, sl], made[chunk][:, group - chunk * per]]  # each [t, world, width, d]

        def attention(xg: torch.Tensor, group: int) -> torch.Tensor:
            tokens, hg = xg.shape[1], xg.shape[2]
            q_g, k_g, v_g = (y.view(1, tokens, hg * head_dim) for y in xg)
            parts = {"part": group, "parts": groups} if self.original_attention_accepts_parts else {}
            return self.original_attention(q=q_g, k=k_g, v=v_g, heads=hg, **parts).reshape(tokens, hg, head_dim)

        inputs = Produced(produce, 3, torch.Size((t, heads, head_dim)), q.dtype, q.device)
        return manager.pipeline.run(inputs, attention).view(1, t, hidden)

    @torch.compiler.disable
    def _pipelined(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, groups: int) -> torch.Tensor:
        manager = self.manager
        if manager.pipeline is None:
            from ulysses_head_pipeline import HeadGroupPipeline  # noqa: PLC0415 -- optional, only when pipelined

            manager.pipeline = HeadGroupPipeline(
                manager.pipeline_group, groups, manager.pipeline_transport_factory, priority=-1, name="v4 transport"
            )
        _, t, hidden = q.shape
        head_dim = hidden // heads

        def attention(x: torch.Tensor, group: int) -> torch.Tensor:
            # x: (3, world * t, hg, d), group g's q, k, v over all tokens
            tokens, hg = x.shape[1], x.shape[2]
            q_g, k_g, v_g = (y.view(1, tokens, hg * head_dim) for y in x)
            parts = {"part": group, "parts": groups} if self.original_attention_accepts_parts else {}
            return self.original_attention(q=q_g, k=k_g, v=v_g, heads=hg, **parts).reshape(tokens, hg, head_dim)

        result = manager.pipeline.run([x.view(t, heads, head_dim) for x in (q, k, v)], attention)
        result = result.view(1, t, hidden)  # rank r's heads r*lh + g*hg + j, as gather_heads
        if self._checks > 0:
            self._checks -= 1
            extra = {"count": False} if self.original_attention_accepts_parts else {}
            same = bool(torch.equal(result, self._reference(q, k, v, heads, **extra)))
            label = "v4 pipeline" if manager.pipeline.describe() == "nccl" else "v4 transport"
            print(  # noqa: T201 -- the run's log, as the unpipelined path's checks
                f"[{label}] rank {manager.rank} groups {groups} heads {heads} tokens {t}: equal to the unpipelined "
                f"exchange {same}",
                flush=True,
            )
            if not same:
                raise RuntimeError("pipelined attention differs from the unpipelined exchange")
        return result


def _group_v_rows(attn: torch.nn.Module, world: int, groups: int, width: int, head_dim: int) -> None:
    """Permute attn.to_v's weight and bias rows in place into head-group order (once): group g holds, for every rank
    r, heads r*local + g*width .. +width. attn._v_inverse restores the original column order for every other use
    of to_v (Attention._v_unpermuted)."""
    key = (world, groups, width, head_dim)
    if getattr(attn, "_v_group_key", None) is not None:
        if attn._v_group_key != key:
            raise RuntimeError(f"to_v rows already grouped as {attn._v_group_key}, asked for {key}")
        return
    local = groups * width
    order = []
    for group in range(groups):
        for rank in range(world):
            first = (rank * local + group * width) * head_dim
            order.extend(range(first, first + width * head_dim))
    from torch.distributed.tensor import DTensor  # noqa: PLC0415

    weight, bias = attn.to_v.weight, attn.to_v.bias
    weight = weight.to_local() if isinstance(weight, DTensor) else weight
    bias = bias.to_local() if isinstance(bias, DTensor) else bias
    index = torch.tensor(order, dtype=torch.long, device=weight.device)
    if weight.shape[0] != len(order) or bias is None or bias.shape[0] != len(order):
        raise RuntimeError(f"unexpected to_v shape {tuple(weight.shape)} for {key}")
    with torch.no_grad():
        weight.data.copy_(weight.data.index_select(0, index))
        bias.data.copy_(bias.data.index_select(0, index))
    attn._v_inverse = torch.argsort(index)
    attn._v_group_key = key
    _keep_v_checkpoint_order(attn)


def _rows(tensor: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    from torch.distributed.tensor import DTensor  # noqa: PLC0415

    with torch.no_grad():
        if isinstance(tensor, DTensor):
            local = tensor.to_local()
            return DTensor.from_local(local.index_select(0, index.to(local.device)), tensor.device_mesh,
                                      tensor.placements)
        return tensor.index_select(0, index.to(tensor.device))


def _keep_v_checkpoint_order(attn: torch.nn.Module) -> None:
    """While to_v's rows are in head-group order, its state dict still holds them in checkpoint order; loading a
    state dict (checkpoint order) ends the grouping, and the next produced() groups the loaded rows again."""
    import weakref  # noqa: PLC0415

    if getattr(attn, "_v_order_hooks", False):
        return
    owner = weakref.ref(attn)

    def save(_module: torch.nn.Module, state_dict: dict, prefix: str, _metadata: object) -> None:
        grouped = owner()
        inverse = None if grouped is None else getattr(grouped, "_v_inverse", None)
        if inverse is None:
            return
        for name in ("weight", "bias"):
            if state_dict.get(prefix + name) is not None:
                state_dict[prefix + name] = _rows(state_dict[prefix + name], inverse)

    def load(*_args: object) -> None:
        grouped = owner()
        if grouped is not None:
            grouped._v_inverse = None
            grouped._v_group_key = None

    attn.to_v.register_state_dict_post_hook(save)
    attn.to_v.register_load_state_dict_pre_hook(load)
    attn._v_order_hooks = True


class MaskedAll2AllAttention(MaskedAttentionCallable):
    def __init__(self, manager: AttentionManager, original_attention: MaskedAttentionCallable):
        self._sp = _All2AllRedistribute(manager)
        self.original_attention = original_attention

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        t_q, t_k, t_v, local_heads, head_dim = self._sp.redistribute(q, k, v, heads)
        hidden_states = self.original_attention(q=t_q, k=t_k, v=t_v, heads=local_heads, mask=mask)
        return self._sp.gather(hidden_states, local_heads, head_dim)


class _AudioAll2AllRedistribute:
    """Shared redistribute/gather pipeline for audio cross-attention SP wrappers.
    Q is sliced locally per rank (no cross-rank shuffle on Q because the audio
    sequence length is small enough to replicate); K/V are redistributed across
    ranks via ``send_recv_heads``; outputs are gathered via
    ``all_gather_into_tensor`` along the head dimension. The masked and unmasked
    variants share this plumbing and only differ in how they invoke the inner
    attention.
    """

    def __init__(self, manager: AttentionManager) -> None:
        self.manager = manager

    def redistribute(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        if heads % self.manager.world_size != 0:
            raise ValueError(f"heads ({heads}) must be divisible by world_size ({self.manager.world_size})")

        head_dim = q.shape[-1] // heads
        heads_per_rank = heads // self.manager.world_size
        rank = self.manager.rank

        q = q.view(q.shape[0], q.shape[1], heads, head_dim)
        k = k.view(k.shape[0], k.shape[1], heads, head_dim)
        v = v.view(v.shape[0], v.shape[1], heads, head_dim)

        t_q = q[:, :, heads_per_rank * rank : heads_per_rank * (rank + 1), :].clone()
        if self.manager.async_qkv:
            t_k, t_v = self.manager.all2all_k.send_recv_async([k, v], copy_out=self.manager.copy_out)
        elif self.manager.pack_in_graph:
            if self.manager.coalesce_audio_kv:
                if k.shape != v.shape or k.dtype != v.dtype or k.device != v.device:
                    raise ValueError("coalesced audio K/V must share shape, dtype and device")
                # K batches precede V batches. The existing packed exchange preserves batch order
                # while gathering source-rank tokens; split its result without another copy.
                kv = torch.stack((k, v), dim=0).flatten(0, 1)
                received = self.manager.all2all_k.send_recv_heads_packed(kv)
                t_k, t_v = received.unflatten(0, (2, k.shape[0])).unbind(0)
            else:
                t_k = self.manager.all2all_k.send_recv_heads_packed(k)
                t_v = self.manager.all2all_v.send_recv_heads_packed(v)
        else:
            t_k = self.manager.all2all_k.send_recv_heads(k, copy_out=self.manager.copy_out)
            t_v = self.manager.all2all_v.send_recv_heads(v, copy_out=self.manager.copy_out)

        # `flatten` / `unflatten` collapse only the head dims, avoiding a `-1` in the
        # seq position -- that would otherwise be ambiguous if the seq is 0 for a
        # zero-token modality.
        t_q = t_q.flatten(-2)
        t_k = t_k.flatten(-2)
        t_v = t_v.flatten(-2)
        return t_q, t_k, t_v, heads_per_rank, head_dim

    def gather(self, hidden_states: torch.Tensor, heads_per_rank: int, head_dim: int) -> torch.Tensor:
        # (B, S, heads_per_rank, head_dim). Move head dim to dim 0 so all_gather_into_tensor
        # gathers along it; permute back after the collective.
        hidden_states = hidden_states.unflatten(-1, (heads_per_rank, head_dim)).permute(2, 0, 1, 3).contiguous()
        gathered = torch.empty(
            (heads_per_rank * self.manager.world_size, *hidden_states.shape[1:]),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        rdma_ops.all_gather_into_tensor(gathered, hidden_states, group=self.manager.group)
        # (heads, B, S, head_dim) -> (B, S, heads, head_dim) -> (B, S, heads * head_dim)
        return gathered.permute(1, 2, 0, 3).flatten(-2)


class AudioAll2AllAttention(AttentionCallable):
    """All2All attention for audio cross-attention (video_to_audio).
    Q is sliced locally per rank, K/V are redistributed via send_recv_heads,
    then outputs are gathered via all_gather across the head dimension.
    """

    def __init__(self, manager: AttentionManager, original_attention: AttentionCallable):
        self._sp = _AudioAll2AllRedistribute(manager)
        self.original_attention = original_attention

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
    ) -> torch.Tensor:
        t_q, t_k, t_v, heads_per_rank, head_dim = self._sp.redistribute(q, k, v, heads)
        hidden_states = self.original_attention(q=t_q, k=t_k, v=t_v, heads=heads_per_rank)
        return self._sp.gather(hidden_states, heads_per_rank, head_dim)


class MaskedAudioAll2AllAttention(MaskedAttentionCallable):
    """Masked counterpart to :class:`AudioAll2AllAttention`.
    No current caller invokes A2V / V2A cross-attention with a mask, so the SP
    mutator pre-installs an unmasked-only :class:`AudioAll2AllAttention` and the
    masked slot stays at the model default. Defined now so adding masked audio
    cross-attention later is just an SP-mutator change, not a missing-piece
    discovery.
    """

    def __init__(self, manager: AttentionManager, original_attention: MaskedAttentionCallable):
        self._sp = _AudioAll2AllRedistribute(manager)
        self.original_attention = original_attention

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        heads: int,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        t_q, t_k, t_v, heads_per_rank, head_dim = self._sp.redistribute(q, k, v, heads)
        hidden_states = self.original_attention(q=t_q, k=t_k, v=t_v, heads=heads_per_rank, mask=mask)
        return self._sp.gather(hidden_states, heads_per_rank, head_dim)
