# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from copy import copy

import torch
from torch import nn

from vllm.config import ModelConfig
from vllm.config.utils import hash_config_cached
from vllm.distributed.eplb.eplb_state import EplbModelState, EplbState
from vllm.lora.layers.fused_moe import FusedMoEWithLoRA
from vllm.lora.lora_model import LoRAModel
from vllm.lora.lora_weights import LoRALayerWeights
from vllm.lora.model_manager import LRUCacheLoRAModelManager
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.utils.torch_utils import PIN_MEMORY


class EplbLoRAModelManager(LRUCacheLoRAModelManager):
    """Keep CPU adapters in logical order and migrate resident GPU factors."""

    _eplb_state: EplbState | None = None
    _eplb_model_state: EplbModelState | None = None
    _activating_adapter = False

    def _create_lora_modules(self) -> None:
        super()._create_lora_modules()
        for module in self.modules.values():
            if not isinstance(module, FusedMoEWithLoRA):
                continue
            if not isinstance(module._moe_kernel.fused_experts, TritonExperts):
                raise ValueError(
                    "EPLB with expert LoRA requires the Triton MoE backend"
                )
            shared = module.enable_moe_shared_loras
            for buffers, shared_factor in (
                (module.w13_lora_a_stacked, shared),
                (module.w13_lora_b_stacked, False),
                (module.w2_lora_a_stacked, False),
                (module.w2_lora_b_stacked, shared),
            ):
                if shared_factor:
                    continue
                for buffer in buffers:
                    module.base_layer.eplb_extra_weights.extend(
                        buffer[slot].view(module.local_num_experts, -1)
                        for slot in range(self.lora_slots)
                    )

    def _register_packed_modules(
        self, module_full_name: str, module: nn.Module
    ) -> None:
        super()._register_packed_modules(module_full_name, module)
        if module_full_name.endswith(".experts") and (
            names := self.packed_modules.get(module_full_name)
        ):
            # Redundant physical experts refer to the same logical checkpoint keys.
            self.packed_modules[module_full_name] = list(dict.fromkeys(names))

    def _get_moe_lora_expert_range(self, module: FusedMoEWithLoRA) -> range:
        return range(module.global_num_experts)

    def _build_moe_ep_load_spec(self) -> None:
        return None

    def bind_eplb_state(self, state: EplbState, model_config: ModelConfig) -> None:
        self._eplb_state = state
        self._eplb_model_state = state.model_states[hash_config_cached(model_config)]
        layers = {
            id(layer): index
            for index, layer in enumerate(self._eplb_model_state.model.moe_layers)
        }
        self._layer_indices = {
            name: layers[id(module.base_layer)]
            for name, module in self.modules.items()
            if isinstance(module, FusedMoEWithLoRA)
        }

    def prepare_update(self) -> None:
        if self._eplb_state is not None:
            # Discard uncommitted transfers before any rank changes adapter slots.
            self._eplb_state.drain_async()

    def activate_adapter(self, lora_id: int, slot_index: int | None = None) -> bool:
        if lora_id in self._active_adapters:
            return super().activate_adapter(lora_id, slot_index)
        if self._eplb_state is None:
            raise RuntimeError("EPLB must be initialized before activating LoRA")
        if self._eplb_state.parallel_config.data_parallel_size == 1:
            self.prepare_update()
        self._activating_adapter = True
        try:
            return super().activate_adapter(lora_id, slot_index)
        finally:
            self._activating_adapter = False

    def _get_lora_layer_weights(
        self, lora_model: LoRAModel, module_name: str
    ) -> LoRALayerWeights | None:
        weights = super()._get_lora_layer_weights(lora_model, module_name)
        module = self.modules.get(module_name)
        if (
            not self._activating_adapter
            or weights is None
            or not isinstance(module, FusedMoEWithLoRA)
        ):
            return weights
        assert self._eplb_model_state is not None
        layer = self._layer_indices[module_name]
        start = module.ep_rank * module.local_num_experts
        indices = self._eplb_model_state.physical_to_logical_map[
            layer, start : start + module.local_num_experts
        ].cpu()

        def select(tensor: torch.Tensor | None) -> torch.Tensor | None:
            if tensor is None or tensor.shape[0] != module.global_num_experts:
                return tensor
            selected = tensor.index_select(0, indices)
            return selected.pin_memory() if PIN_MEMORY else selected

        assert isinstance(weights.lora_a, list) and isinstance(weights.lora_b, list)
        local = copy(weights)
        local.lora_a = [select(tensor) for tensor in weights.lora_a]
        local.lora_b = [select(tensor) for tensor in weights.lora_b]
        return local
