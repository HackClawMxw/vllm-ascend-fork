# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator
from copy import deepcopy
from itertools import groupby
from typing import Any

from vllm.config import VllmConfig
from vllm.inputs import MultiModalDataDict, MultiModalUUIDDict
from vllm.renderers.base import BaseRenderer
from vllm.renderers.chat_utils import (
    AsyncMultiModalItemTracker,
    BaseMultiModalItemTracker,
    ChatCompletionMessageParam,
    ConversationMessage,
    MultiModalItemTracker,
    _parse_chat_message_content,
    _parse_chat_message_content_parts,
)
from vllm.renderers.inputs import DictPrompt
from vllm.renderers.inputs.preprocess import parse_dec_only_prompt
from vllm.renderers.params import ChatParams
from vllm.tokenizers.hf import HfTokenizer
from vllm.utils.async_utils import make_async

from vllm_ascend.models.qwen4_exp.chat_options import qwen4_thinking_options

_TEMPLATE_OPTIONS = ("add_generation_prompt", "tools", "preserve_thinking")


def _messages_in_tool_call_order(
    messages: list[ChatCompletionMessageParam],
) -> Iterator[ChatCompletionMessageParam]:
    preceding_message: ChatCompletionMessageParam | None = None
    for is_tool, group in groupby(messages, key=lambda message: message["role"] == "tool"):
        if not is_tool:
            for preceding_message in group:
                yield preceding_message
            continue

        results = list(group)
        calls = (
            preceding_message.get("tool_calls")
            if preceding_message is not None and preceding_message["role"] == "assistant"
            else None
        )
        if calls:
            order = {call["id"]: i for i, call in enumerate(calls) if "id" in call}
            if all(result.get("tool_call_id") in order for result in results):
                results.sort(key=lambda result: order[result["tool_call_id"]])
        yield from results
        preceding_message = None


def _parse_qwen4_messages(
    messages: list[ChatCompletionMessageParam],
    tracker: BaseMultiModalItemTracker,
    mm_processor_kwargs: dict[str, Any] | None,
) -> list[ConversationMessage]:
    conversation = []
    for message in _messages_in_tool_call_order(messages):
        if message["role"] != "tool":
            conversation.extend(
                _parse_chat_message_content(
                    message,
                    tracker,
                    "openai",
                    interleave_strings=False,
                    mm_processor_kwargs=mm_processor_kwargs,
                )
            )
            continue

        content = message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        # Qwen4 encodes each tool result part. Keep the parts and the original
        # assistant tool arguments for its programmatic tokenizer.
        tool_messages = _parse_chat_message_content_parts(
            "tool",
            content or [],
            tracker,
            wrap_dicts=True,
            interleave_strings=False,
            mm_processor_kwargs=mm_processor_kwargs,
        )
        for tool_message in tool_messages:
            if "tool_call_id" in message:
                tool_message["tool_call_id"] = message["tool_call_id"]
            if isinstance(name := message.get("name"), str):
                tool_message["name"] = name
        conversation.extend(tool_messages)
    return conversation


class Qwen4Renderer(BaseRenderer[HfTokenizer]):
    """Render chat with the Qwen4 tokenizer supplied by the checkpoint."""

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        self._render_async = make_async(self._render, executor=self._executor)

    def _render(self, conversation: list[ConversationMessage], params: ChatParams) -> list[int]:
        kwargs = params.chat_template_kwargs
        if params.chat_template is not None or kwargs.get("chat_template") is not None:
            raise ValueError("Qwen4 requires the checkpoint's programmatic chat template.")
        if kwargs.get("continue_final_message"):
            raise ValueError("Qwen4 does not support continue_final_message.")

        tokenizer = self.get_tokenizer()
        if not callable(getattr(tokenizer, "apply_chat_template", None)):
            raise ValueError("Qwen4 tokenizer does not expose apply_chat_template.")
        thinking, effort = qwen4_thinking_options(kwargs)
        template_options = {option: kwargs[option] for option in _TEMPLATE_OPTIONS if option in kwargs}
        try:
            token_ids = tokenizer.apply_chat_template(
                deepcopy(conversation),
                tokenize=True,
                return_dict=False,
                enable_thinking=thinking,
                reasoning_effort=effort,
                **template_options,
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid Qwen4 chat input: {error}") from error
        if not isinstance(token_ids, list) or any(type(token_id) is not int for token_id in token_ids):
            raise ValueError("The Qwen4 tokenizer must return a flat list of token IDs.")
        return token_ids

    @staticmethod
    def _prompt(
        token_ids: list[int],
        mm_data: MultiModalDataDict | None,
        mm_uuids: MultiModalUUIDDict | None,
    ) -> DictPrompt:
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return prompt

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tracker = MultiModalItemTracker(self.model_config, media_io_kwargs=params.media_io_kwargs)
        conversation = _parse_qwen4_messages(messages, tracker, params.mm_processor_kwargs)
        mm_data, mm_uuids = tracker.resolve_items()
        return conversation, self._prompt(self._render(conversation, params), mm_data, mm_uuids)

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tracker = AsyncMultiModalItemTracker(self.model_config, media_io_kwargs=params.media_io_kwargs)
        conversation = _parse_qwen4_messages(messages, tracker, params.mm_processor_kwargs)
        mm_data, mm_uuids = await tracker.resolve_items()
        return conversation, self._prompt(await self._render_async(conversation, params), mm_data, mm_uuids)
