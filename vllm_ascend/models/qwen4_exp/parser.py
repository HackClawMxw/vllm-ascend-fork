# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import cache, wraps
from inspect import signature
from typing import TYPE_CHECKING, cast

from vllm.parser import ParserManager
from vllm.parser.abstract_parser import DelegatingParser
from vllm.parser.engine.adapters import ParserEngineReasoningAdapter, ParserEngineToolAdapter, make_adapters
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import ParserEngineConfig, ParserState
from vllm.parser.qwen3 import CHATML_TURN_BOUNDARIES, qwen3_config
from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager

from vllm_ascend.models.qwen4_exp.chat_options import qwen4_thinking_options

if TYPE_CHECKING:
    from vllm.entrypoints.generate.base.protocol import DeltaMessage, FunctionCall
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool


@cache
def _qwen4_config(thinking: bool) -> ParserEngineConfig:
    base = qwen3_config(thinking=thinking, name="qwen4", turn_boundary_tokens=CHATML_TURN_BOUNDARIES)
    # Scan control tokens by ID only. Their spellings also occur in ordinary
    # generated text, without being part of the model's tool protocol.
    return replace(
        base,
        terminals={name: text for name, text in base.terminals.items() if name not in base.token_id_terminals},
        transitions={
            edge: transition
            for edge, transition in base.transitions.items()
            if edge != (ParserState.CONTENT, "FUNC_PREFIX")
        },
        validate_tool_names=True,
    )


class Qwen4ParserEngine(ParserEngine):
    """Use the Qwen XML grammar with native Qwen4 control token boundaries."""

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None, **kwargs) -> None:
        thinking, effort = qwen4_thinking_options(kwargs.get("chat_template_kwargs") or {})
        config = _qwen4_config(thinking is not False and effort != "off")
        vocab = tokenizer.get_vocab()
        missing = [marker for marker in config.token_id_terminals.values() if marker not in vocab]
        if missing:
            raise ValueError(f"Qwen4 tokenizer is missing control tokens: {', '.join(missing)}")
        super().__init__(tokenizer, tools, parser_engine_config=config, **kwargs)

    @property
    def reasoning_start_str(self) -> str:
        return self.parser_engine_config.token_id_terminals["THINK_START"]

    @property
    def reasoning_end_str(self) -> str:
        return self.parser_engine_config.token_id_terminals["THINK_END"]

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        if (
            hasattr(request, "spaces_between_special_tokens")
            and "spaces_between_special_tokens" not in request.model_fields_set
        ):
            request.spaces_between_special_tokens = False
        return request


Qwen4ReasoningAdapter, Qwen4ToolAdapter = make_adapters(Qwen4ParserEngine)
Qwen4ToolAdapter.supports_required_and_named = False


class Qwen4Parser(DelegatingParser):
    """Parse both channels in one pass while preserving generated token IDs."""

    def _engine_for_request(self, request: ChatCompletionRequest | ResponsesRequest) -> Qwen4ParserEngine:
        if self._tool_parser is not None:
            engine = cast(ParserEngineToolAdapter, self._tool_parser)._parser_engine
        else:
            engine = cast(ParserEngineReasoningAdapter, self._reasoning_parser)._parser_engine
        engine.skip_tool_parsing = self._tool_parser is None or not request.tools
        return cast(Qwen4ParserEngine, engine)

    def parse(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
        enable_auto_tools: bool = False,
        model_output_token_ids: Sequence[int] = (),
    ) -> tuple[str | None, str | None, list[FunctionCall] | None]:
        return self._engine_for_request(request).parse(
            model_output, request, enable_auto_tools, model_output_token_ids
        )

    def parse_delta(
        self,
        delta_text: str,
        delta_token_ids: list[int],
        request: ChatCompletionRequest | ResponsesRequest,
        prompt_token_ids: list[int] | None = None,
        *,
        finished: bool,
    ) -> DeltaMessage | None:
        return self._engine_for_request(request).parse_delta(
            delta_text, delta_token_ids, request, prompt_token_ids, finished=finished
        )

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        adapter = cast(
            ParserEngineToolAdapter | ParserEngineReasoningAdapter,
            self._tool_parser or self._reasoning_parser,
        )
        return adapter._parser_engine.count_reasoning_tokens(token_ids)


def register_qwen4_parsers() -> None:
    """Install the Qwen4 adapters and keep the original composition for other parsers."""
    upstream_compose = ParserManager._compose_parser
    if getattr(upstream_compose, "_ascend_qwen4_parser", False):
        return
    if tuple(signature(upstream_compose).parameters) != (
        "tool_parser_name",
        "reasoning_parser_name",
        "enable_auto_tools",
        "model_name",
        "is_harmony",
        "tool_strict_level",
        "tokenizer",
    ):
        raise RuntimeError("Qwen4 parser plugin requires vLLM 0.32 parser composition.")

    ToolParserManager.register_module("qwen4", module=Qwen4ToolAdapter)
    ReasoningParserManager.register_module("qwen4", module=Qwen4ReasoningAdapter)

    @wraps(upstream_compose.__func__)
    def compose(
        cls: type[ParserManager],
        tool_parser_name: str | None,
        reasoning_parser_name: str | None,
        enable_auto_tools: bool,
        model_name: str | None,
        is_harmony: bool,
        tool_strict_level: str,
        tokenizer: TokenizerLike | None,
    ):
        composed = upstream_compose(
            tool_parser_name,
            reasoning_parser_name,
            enable_auto_tools,
            model_name,
            is_harmony,
            tool_strict_level,
            tokenizer,
        )
        if composed is None or "qwen4" not in (tool_parser_name, reasoning_parser_name):
            return composed
        if is_harmony or any(name and name != "qwen4" for name in (tool_parser_name, reasoning_parser_name)):
            raise ValueError("Qwen4 requires its matching reasoning and tool parsers.")

        class ConfiguredQwen4Parser(Qwen4Parser):
            reasoning_parser_cls = composed.reasoning_parser_cls
            tool_parser_cls = composed.tool_parser_cls
            tool_strict_level = composed.tool_strict_level

        return ConfiguredQwen4Parser

    compose._ascend_qwen4_parser = True
    ParserManager._compose_parser = classmethod(compose)


# The CLI imports this file by path. Register package classes so repeated
# plugin loading in API workers retains exactly one composition wrapper.
if not __package__:
    from vllm_ascend.models.qwen4_exp.parser import register_qwen4_parsers as _register

    _register()
