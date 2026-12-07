# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from vllm.engine.arg_utils import EngineArgs
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.model_executor.models import ModelRegistry
from vllm.parser import ParserManager
from vllm.plugins import load_general_plugins
from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
from vllm.renderers.chat_utils import AsyncMultiModalItemTracker, MultiModalItemTracker
from vllm.renderers.params import ChatParams
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.registry import TokenizerRegistry
from vllm.transformers_utils.config import HFConfigParser

from vllm_ascend.models.qwen4_exp import parser
from vllm_ascend.models.qwen4_exp.renderer import Qwen4Renderer
from vllm_ascend.patch.platform.patch_qwen4_moe_config import _install_qwen4_config_compat

_FORMAL_ARCH = "Qwen4MoeForConditionalGeneration"
_PREVIEW_ARCH = "Qwen4ExpForConditionalGeneration"
_LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]
_VISION_CONFIG = {
    "depth": 2,
    "hidden_size": 128,
    "intermediate_size": 256,
    "num_heads": 4,
    "out_hidden_size": 2048,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}


@pytest.fixture
def config_dict():
    return {
        "architectures": [_FORMAL_ARCH],
        "model_type": "qwen4_moe",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "bos_token_id": 248044,
            "eos_token_id": 248044,
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 4,
            "layer_types": _LAYER_TYPES.copy(),
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 256,
            "max_position_embeddings": 8192,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "mamba_ssm_dtype": "float32",
            "ple_layer_ids": [2],
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 10_000_000,
            "make_ngram_vocab_size_divisible_by": 512,
            "split_ngram_parts": 128,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
            },
        },
        "vision_config": {"model_type": "qwen4_moe_vision", **_VISION_CONFIG},
    }


def test_config_resolves_through_engine_args(config_dict, tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_dict), encoding="utf-8")
    original = config_path.read_bytes()
    load_general_plugins()
    engine = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        tensor_parallel_size=4,
        enforce_eager=True,
        skip_tokenizer_init=True,
        enable_prefix_caching=False,
        kv_cache_dtype="bfloat16",
    ).create_engine_config()

    model_config = engine.model_config
    model_cls, architecture = ModelRegistry.resolve_model_cls(model_config.architecture, model_config)
    assert architecture == _PREVIEW_ARCH
    assert model_cls.__name__ == "AscendQwen4ExpForConditionalGeneration"
    assert model_config.hf_text_config.layer_types == [*_LAYER_TYPES[:3], "indexed_attention"]
    assert model_config.hf_text_config.ple_layer_ids == [2]
    assert model_config.hf_text_config.rope_parameters["mrope_section"] == [11, 11, 10]
    assert engine.parallel_config.tensor_parallel_size == 4
    assert config_path.read_bytes() == original


def test_scope_preview_file_and_invalid_nested_config(config_dict, tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config_dict), encoding="utf-8")
    raw, resolved = HFConfigParser().parse(config_path, trust_remote_code=False)
    assert raw["model_type"] == "qwen4_moe"
    assert raw["architectures"] == [_FORMAL_ARCH]
    assert resolved.model_type == "qwen4_exp"

    config_dict["text_config"]["model_type"] = "qwen4_exp_text"
    config_path.write_text(json.dumps(config_dict), encoding="utf-8")
    with pytest.raises(ValueError, match="text_config.model_type"):
        HFConfigParser().parse(config_path, trust_remote_code=False)

    config_dict["model_type"] = "qwen4_exp"
    config_dict["architectures"] = [_PREVIEW_ARCH]
    config_dict["vision_config"]["model_type"] = "qwen4_exp_vision"
    config_path.write_text(json.dumps(config_dict), encoding="utf-8")
    raw, resolved = HFConfigParser().parse(tmp_path, trust_remote_code=False)
    assert raw["model_type"] == resolved.model_type == "qwen4_exp"
    assert resolved.architectures == [_PREVIEW_ARCH]
    wrapped = HFConfigParser.parse
    _install_qwen4_config_compat()
    assert HFConfigParser.parse is wrapped


class _Tokenizer:
    _control = {
        "<think>": 248068,
        "</think>": 248069,
        "<tool_call>": 248058,
        "</tool_call>": 248059,
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
    }

    def __init__(self):
        self.vocab = dict(self._control)
        self.decoded = {token_id: text for text, token_id in self.vocab.items()}
        self.rendered = []
        self.all_special_tokens = list(self._control)
        self.all_special_ids = list(self._control.values())

    def get_vocab(self):
        return self.vocab

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        if isinstance(ids, int):
            ids = [ids]
        return "".join(self.decoded.get(i, "") for i in ids if not skip_special_tokens or i not in self.all_special_ids)

    def apply_chat_template(self, conversation, **kwargs):
        self.rendered.append((conversation, kwargs))
        return [248045, 1234, 248046]


def _make_renderer(tokenizer):
    model_config = SimpleNamespace(
        renderer_num_workers=1,
        is_multimodal_model=False,
        supports_multimodal_inputs=False,
        multimodal_config=None,
        hf_config=SimpleNamespace(model_type="qwen4_exp"),
        allowed_local_media_path="",
        allowed_media_domains=None,
        enable_prompt_embeds=False,
    )
    parallel_config = SimpleNamespace(_api_process_rank=0)
    return Qwen4Renderer(SimpleNamespace(model_config=model_config, parallel_config=parallel_config), tokenizer)


def test_renderer_links_native_ids_and_preserves_tool_parts():
    assert RENDERER_REGISTRY.load_renderer_cls("qwen4") is Qwen4Renderer
    assert TokenizerRegistry.load_tokenizer_cls("qwen4").__name__ == "CachedHfTokenizer"
    tokenizer = _Tokenizer()
    renderer = _make_renderer(tokenizer)
    tool_calls = [
        {"id": "one", "type": "function", "function": {"name": "f", "arguments": '{"x":1}'}},
        {"id": "two", "type": "function", "function": {"name": "f", "arguments": '{"x":2}'}},
    ]
    messages = [
        {"role": "assistant", "content": None, "tool_calls": tool_calls},
        {"role": "tool", "tool_call_id": "two", "content": " second "},
        {
            "role": "tool",
            "tool_call_id": "one",
            "content": [{"type": "text", "text": " first "}, {"type": "text", "text": " part "}],
        },
    ]
    params = ChatParams(chat_template_kwargs={"thinking": False, "enable_thinking": True, "reasoning_effort": "high"})
    sync = renderer.render_messages(messages, params)
    async_result = asyncio.run(renderer.render_messages_async(messages, params))
    assert sync == async_result
    assert sync[1] == {"prompt_token_ids": [248045, 1234, 248046]}
    conversation, kwargs = tokenizer.rendered[0]
    assert conversation[0]["tool_calls"][0]["function"]["arguments"] == '{"x":1}'
    assert [message["tool_call_id"] for message in conversation[1:]] == ["one", "two"]
    assert [part["text"] for part in conversation[1]["content"]] == [" first ", " part "]
    assert kwargs == {"tokenize": True, "return_dict": False, "enable_thinking": False, "reasoning_effort": "off"}
    assert messages[1]["tool_call_id"] == "two"
    with pytest.raises(ValueError, match="continue_final_message"):
        renderer.render_messages(
            [{"role": "user", "content": "test"}], ChatParams(chat_template_kwargs={"continue_final_message": True})
        )


def test_renderer_orders_media_with_tool_results(monkeypatch):
    seen = []

    def parse_image(url, uuid=None):
        seen.append((url, uuid))

    def make_parser(self, **kwargs):
        return SimpleNamespace(parse_image=parse_image)

    def resolve(self):
        return {"image": [url for url, _ in seen]}, {"image": [uuid for _, uuid in seen]}

    async def resolve_async(self):
        return resolve(self)

    for tracker in (MultiModalItemTracker, AsyncMultiModalItemTracker):
        monkeypatch.setattr(tracker, "create_parser", make_parser)
    monkeypatch.setattr(MultiModalItemTracker, "resolve_items", resolve)
    monkeypatch.setattr(AsyncMultiModalItemTracker, "resolve_items", resolve_async)

    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": "photo", "arguments": "{}"}}
                for call_id in ("one", "two")
            ],
        },
        *[
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"https://example.invalid/{call_id}.png"},
                        "uuid": call_id,
                    }
                ],
            }
            for call_id in ("two", "one")
        ],
    ]
    renderer = _make_renderer(_Tokenizer())
    sync = renderer.render_messages(messages, ChatParams())
    seen.clear()
    async_result = asyncio.run(renderer.render_messages_async(messages, ChatParams()))
    assert sync == async_result
    assert sync[1]["multi_modal_uuids"] == {"image": ["one", "two"]}
    assert [message["content"][0]["type"] for message in sync[0][1:]] == ["image", "image"]


def _request(**kwargs):
    return ChatCompletionRequest(
        model="Qwen4-35B-A3B",
        messages=[{"role": "user", "content": "Call the weather tool."}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        **kwargs,
    )


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        (None, (None, None)),
        ("low", (True, "low")),
        ("high", (True, "high")),
        ("xhigh", (True, "xhigh")),
        ("none", (False, "off")),
        ("minimal", None),
        ("medium", None),
        ("max", None),
    ],
)
def test_renderer_validates_openai_reasoning_effort(effort, expected):
    request = _request(reasoning_effort=effort)
    tokenizer = _Tokenizer()
    renderer = _make_renderer(tokenizer)
    params = request.build_chat_params(None, "auto")
    if expected is None:
        with pytest.raises(ValueError, match="Qwen4 reasoning_effort"):
            renderer.render_messages(request.messages, params)
        return

    renderer.render_messages(request.messages, params)
    options = tokenizer.rendered[0][1]
    assert (options["enable_thinking"], options["reasoning_effort"]) == expected


def test_plugin_keeps_token_ids_through_both_composed_parser_paths():
    plugin = Path(parser.__file__)
    ReasoningParserManager.import_reasoning_parser(str(plugin))
    wrapped = ParserManager._compose_parser.__func__
    ReasoningParserManager.import_reasoning_parser(str(plugin))
    assert ParserManager._compose_parser.__func__ is wrapped
    assert ParserManager.get_parser() is None

    tokenizer = _Tokenizer()
    literal = "Use <tool_call><function=weather></function></tool_call> in an example."
    inner = "<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>"
    tokenizer.decoded.update({31: "Planning", 32: literal, 33: inner})
    ids = [31, 248069, 32, 248058, 33, 248059]
    request = _request()
    parser_cls = ParserManager.get_parser("qwen4", "qwen4", True, tokenizer=tokenizer)
    instance = parser_cls(tokenizer, tools=request.tools)
    assert isinstance(instance, parser.Qwen4Parser)
    assert instance.adjust_request(request).skip_special_tokens is False
    assert request.spaces_between_special_tokens is False

    reasoning, content, calls = instance.parse(tokenizer.decode(ids), request, True, ids)
    assert reasoning == "Planning"
    assert content == literal
    assert [call.name for call in calls] == ["weather"]
    assert json.loads(calls[0].arguments) == {"city": "Paris"}

    instance = parser_cls(tokenizer, tools=request.tools)
    deltas = []
    for index, token_id in enumerate(ids):
        delta = instance.parse_delta(tokenizer.decode(token_id), [token_id], request, finished=index == len(ids) - 1)
        if delta is not None:
            deltas.append(delta)
    assert "".join(delta.reasoning or "" for delta in deltas) == reasoning
    assert "".join(delta.content or "" for delta in deltas) == literal
    tool_deltas = [call for delta in deltas for call in delta.tool_calls or []]
    assert [call.function.name for call in tool_deltas if call.function.name] == ["weather"]
    assert json.loads("".join(call.function.arguments or "" for call in tool_deltas)) == {"city": "Paris"}


def test_tool_control_id_ends_reasoning_implicitly():
    parser.register_qwen4_parsers()
    tokenizer = _Tokenizer()
    tokenizer.decoded.update({31: "Planning", 32: "<function=weather></function>"})
    request = _request()
    parser_cls = ParserManager.get_parser("qwen4", "qwen4", True, tokenizer=tokenizer)
    instance = parser_cls(tokenizer, tools=request.tools)
    ids = [31, 248058, 32, 248059]
    reasoning, content, calls = instance.parse(tokenizer.decode(ids), request, True, ids)
    assert reasoning == "Planning"
    assert content is None
    assert [call.name for call in calls] == ["weather"]


@pytest.mark.parametrize("options", [{"reasoning_effort": "none"}, {"reasoning_effort": "off"}, {"thinking": False}])
def test_thinking_off_and_explicit_spacing(options):
    parser.register_qwen4_parsers()
    tokenizer = _Tokenizer()
    literal = "<function=weather> and <tool_call> are plain text"
    tokenizer.decoded[30] = literal
    request = _request(spaces_between_special_tokens=True)
    parser_cls = ParserManager.get_parser("qwen4", "qwen4", True, tokenizer=tokenizer)
    instance = parser_cls(tokenizer, tools=request.tools, chat_template_kwargs=options)
    assert instance.adjust_request(request).spaces_between_special_tokens is True
    assert instance.parse(literal, request, True, [30]) == (None, literal, None)
