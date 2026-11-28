"""The SDR writer's pinned host rings: each encode leases its own ring, consecutive encodes reuse one."""
from __future__ import annotations

import pytest

pytest.importorskip("av")
pytest.importorskip("torchaudio")
torch = pytest.importorskip("torch")

from ltx_pipelines.utils.media_io import encode  # noqa: E402


def test_consecutive_encodes_reuse_one_ring():
    # Given / When: two encodes one after the other
    with encode._leased_host_ring() as first:
        pass
    with encode._leased_host_ring() as second:
        # Then: the second leases the ring the first returned
        assert second is first


def test_concurrent_encodes_lease_distinct_rings():
    # Given: an encode holding its ring
    with encode._leased_host_ring() as outer:
        # When: another encode starts before it finished
        with encode._leased_host_ring() as inner:
            # Then: they never share buffers
            assert inner is not outer
    # and both rings are back in the pool
    with encode._leased_host_ring() as a, encode._leased_host_ring() as b:
        assert {id(a), id(b)} == {id(outer), id(inner)}


def test_cpu_chunks_bypass_the_ring():
    ring = encode._HostRing()
    chunk = torch.arange(6, dtype=torch.uint8).view(2, 3)
    assert (ring.host(chunk) == chunk.numpy()).all()
    assert ring.buffers == []
