# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from vllm import SamplingParams
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.models.hy_v4_flash.configs import (
    SLIDING_ATTENTION,
    SPARSE_ATTENTION,
    HYV4FlashConfig,
    HYV4FlashVLConfig,
)
from vllm.transformers_utils.processors.hy_v4 import HYV4VLImageProcessor
from vllm.v1.metrics.reader import Counter


def _load_experts(model):
    language_model = (
        model.get_language_model() if isinstance(model, SupportsMultiModal) else model
    )
    backbone = language_model.model
    experts = backbone.layers[0].mlp.experts.routed_experts
    weights = [
        (
            f"layers.0.mlp.experts.{expert}.{projection}.weight",
            torch.full((256, 256), 0.001 * (expert + 1), dtype=torch.bfloat16),
        )
        for expert in range(4)
        for projection in ("gate_proj", "up_proj", "down_proj")
    ]
    # Make the initially unreplicated experts hot.
    weights.append(
        ("layers.0.mlp.expert_bias", torch.tensor([-10.0, -10.0, 10.0, 10.0]))
    )
    backbone.load_weights(weights)
    expert_map = experts.expert_map_manager.expert_map.tolist()
    # Initial placement assigns logical expert 0 to physical slots 0 and 4.
    return [
        slot
        for slot in (0, 4)
        if (row := expert_map[slot]) >= 0
        and torch.all(experts.w13_weight[row] == weights[0][1][0, 0]).item()
        and torch.all(experts.w2_weight[row] == weights[0][1][0, 0]).item()
    ]


def _physical_to_logical(worker):
    (state,) = worker.model_runner.eplb.state.model_states.values()
    return state.physical_to_logical_map[0].tolist()


def _encode_without_experts(worker):
    runner = worker.model_runner
    (embedding,) = runner.model.embed_multimodal(
        pixel_values=torch.zeros(4, 3 * 16**2, device=worker.device),
        image_grid_thw=torch.tensor([[1, 2, 2]]),
    )
    return list(embedding.shape), len(runner.eplb.state.model_states)


def _save_vl_config(path, text_config):
    tokens = [
        "<pad>",
        "<s>",
        "</s>",
        "[UNK]",
        "<img>",
        "</img>",
        "<img_pad>",
        "<img_nl>",
        "<video>",
        "</video>",
        "<video_pad>",
    ]
    vocab = {token: index for index, token in enumerate(tokens)}
    TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        unk_token="[UNK]",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        additional_special_tokens=tokens[4:],
    ).save_pretrained(path)
    HYV4VLImageProcessor(
        size={"shortest_edge": 32**2, "longest_edge": 64**2}
    ).save_pretrained(path)
    HYV4FlashVLConfig(
        text_config=text_config,
        vision_config={
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "max_image_size": 64,
            "use_image_newline_token": False,
        },
        image_start_token_id=4,
        image_end_token_id=5,
        image_token_id=6,
        image_newline_token_id=7,
        video_start_token_id=8,
        video_end_token_id=9,
        video_token_id=10,
    ).save_pretrained(path)


@pytest.mark.parametrize("mode", ["target-only", "dfly", "vl", "encoder-only"])
def test_flash_eplb(vllm_runner, tmp_path, enable_pickle, mode):
    encoder_only = mode == "encoder-only"
    vl = mode in ("vl", "encoder-only")
    dfly = mode == "dfly"
    config = HYV4FlashConfig(
        vocab_size=1024,
        hidden_size=256,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=32,
        num_key_value_heads=32,
        q_lora_rank=128,
        qk_nope_head_dim=128,
        v_head_dim=128,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        mlp_layer_types=["sparse", "dense"],
        layer_types=[SLIDING_ATTENTION, SPARSE_ATTENTION],
        sliding_window=32,
        max_position_embeddings=512,
        num_nextn_predict_layers=0,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config.architectures = ["HYV4FlashForCausalLM"]
    if dfly:
        config.update(
            dict(
                dfly_num_hidden_layers=1,
                dfly_target_index_layer=[1],
                dfly_target_kv_layers=[1],
                dfly_block_size=4,
                dfly_mask_token_id=9,
            )
        )
    if vl:
        _save_vl_config(tmp_path, config)
    else:
        config.save_pretrained(tmp_path)
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=not vl,
        limit_mm_per_prompt={"image": 1, "video": 0} if vl else None,
        mm_encoder_only=encoder_only,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=True,
        speculative_config={"method": "dfly", "num_speculative_tokens": 3}
        if dfly
        else None,
        disable_log_stats=not dfly,
        eplb_config={
            "num_redundant_experts": 2,
            "step_interval": 2,
            "window_size": 2,
            "use_async": False,
        },
        kernel_config={"enable_flashinfer_autotune": False},
        enforce_eager=True,
        enable_chunked_prefill=True,
        block_size=64,
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        gpu_memory_utilization=0.1,
        kv_cache_memory_bytes=32 << 20,
    ) as runner:
        if encoder_only:
            assert (
                runner.llm.collective_rpc(_encode_without_experts)
                == [([1, config.hidden_size], 0)] * 2
            )
            return
        loaded = runner.apply_model(_load_experts)
        assert sorted(slot for rank in loaded for slot in rank) == [0, 4]

        prompt = (
            {
                "prompt_token_ids": [1, 4, 6, 5],
                "multi_modal_data": {"image": Image.new("RGB", (64, 64), "red")},
            }
            if vl
            else {"prompt_token_ids": [1, 2, 3]}
        )
        sampling = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        outputs = runner.llm.generate([prompt], sampling)
        assert len(outputs[0].outputs[0].token_ids) == 8
        if dfly:
            assert any(
                isinstance(metric, Counter)
                and metric.name == "vllm:spec_decode_num_verified_tokens"
                and metric.value > 0
                for metric in runner.llm.get_metrics()
            )
        for placement in runner.llm.collective_rpc(_physical_to_logical):
            assert sorted(placement) == [0, 1, 2, 2, 3, 3]
        if vl:
            assert outputs[0].prompt_token_ids.count(6) == 4
            prompt["multi_modal_data"] = {"image": Image.new("RGB", (32, 32), "blue")}
            (output,) = runner.llm.generate([prompt], sampling)
            assert output.prompt_token_ids.count(6) == 1
            assert len(output.outputs[0].token_ids) == 8
