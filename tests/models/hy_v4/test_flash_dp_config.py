# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for HY4-Flash DP/EP parallel config validation."""

from types import SimpleNamespace

import pytest

from vllm.config import EPLBConfig, ParallelConfig
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig


def _make_parallel(all2all_backend: str) -> SimpleNamespace:
    return SimpleNamespace(
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_eplb=False,
        enable_dbo=False,
        tensor_parallel_size=1,
        data_parallel_size=8,
        enable_expert_parallel=True,
        enable_elastic_ep=False,
        enable_fault_tolerance=False,
        use_ubatching=False,
        nnodes=1,
        expert_placement_strategy="linear",
        all2all_backend=all2all_backend,
    )


@pytest.mark.parametrize("backend", ["allgather_reducescatter", "passthrough"])
def test_flash_dp_allows_supported_all2all_backends(backend: str):
    config = HYV4FlashConfig(n_routed_experts=16)
    config.verify_parallel_config(_make_parallel(backend))


@pytest.mark.parametrize("backend", ["deepep_low_latency", "pplx"])
def test_flash_dp_rejects_unsupported_all2all_backends(backend: str):
    config = HYV4FlashConfig(n_routed_experts=16)
    with pytest.raises(
        ValueError, match="Flash DP requires allgather_reducescatter or passthrough"
    ):
        config.verify_parallel_config(_make_parallel(backend))


def test_flash_config_rejects_custom_initial_placement():
    parallel = ParallelConfig(
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(use_async=False, initial_placement="placement.npz"),
    )
    with pytest.raises(
        ValueError,
        match="HYV4 Flash EPLB requires default expert placement",
    ):
        HYV4FlashConfig().verify_parallel_config(parallel)


@pytest.mark.parametrize("num_redundant_experts", [None, 2])
def test_flash_elastic_ep_allows_replicas_to_fill_rank_slots(num_redundant_experts):
    eplb_config = (
        EPLBConfig(use_async=False)
        if num_redundant_experts is None
        else EPLBConfig(use_async=False, num_redundant_experts=num_redundant_experts)
    )
    parallel = ParallelConfig(
        data_parallel_size=3,
        distributed_executor_backend="mp",
        enable_expert_parallel=True,
        enable_eplb=True,
        enable_elastic_ep=True,
        eplb_config=eplb_config,
    )
    HYV4FlashConfig(n_routed_experts=4, num_experts_per_tok=2).verify_parallel_config(
        parallel
    )
