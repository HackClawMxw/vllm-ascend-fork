# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy
from functools import wraps
from inspect import Parameter, signature
from pathlib import Path

from transformers import PreTrainedConfig
from vllm.logger import init_logger
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.registry import TokenizerRegistry
from vllm.transformers_utils.config import (
    HFConfigParser,
    _maybe_remap_hf_config_attrs,
    without_trust_remote_code,
)

logger = init_logger(__name__)

_FORMAL_ARCH = "Qwen4MoeForConditionalGeneration"
_CANONICAL_ARCH = "Qwen4ExpForConditionalGeneration"
_FORMAL_MODEL_TYPE = "qwen4_moe"
_CANONICAL_MODEL_TYPE = "qwen4_exp"


def _is_formal_qwen4(raw: object) -> bool:
    if not isinstance(raw, dict) or raw.get("model_type") != _FORMAL_MODEL_TYPE:
        return False
    architectures = raw.get("architectures")
    return isinstance(architectures, list) and bool(architectures) and architectures[0] == _FORMAL_ARCH


def _is_local_qwen4(model: str | Path, subfolder: str) -> bool:
    path = Path(model)
    try:
        if path.is_dir():
            path = path / subfolder / "config.json"
        if path.suffix != ".json":
            return False
        with path.open(encoding="utf-8") as config_file:
            return _is_formal_qwen4(json.load(config_file))
    except (OSError, ValueError):
        # Preserve upstream errors for missing files and non-Qwen4 checkpoints.
        return False


def _canonical_config(raw: dict) -> dict:
    config = deepcopy(raw)
    config["model_type"] = _CANONICAL_MODEL_TYPE
    config["architectures"] = [_CANONICAL_ARCH, *raw["architectures"][1:]]
    for section, suffix in (("text_config", "text"), ("vision_config", "vision")):
        nested = config.get(section)
        expected_type = f"{_FORMAL_MODEL_TYPE}_{suffix}"
        if not isinstance(nested, dict) or nested.get("model_type") != expected_type:
            raise ValueError(f"Qwen4 requires {section}.model_type={expected_type!r}.")
        nested["model_type"] = f"{_CANONICAL_MODEL_TYPE}_{suffix}"
    return config


def _install_qwen4_config_compat() -> None:
    upstream_parse = HFConfigParser.parse
    if getattr(upstream_parse, "_ascend_qwen4_moe_compat", False):
        return

    params = signature(upstream_parse).parameters
    if tuple(params) != ("self", "model", "trust_remote_code", "revision", "code_revision", "kwargs") or (
        params["kwargs"].kind != Parameter.VAR_KEYWORD
    ):
        logger.warning("Skipping Qwen4 config compatibility for an unsupported HFConfigParser.parse signature.")
        return

    @wraps(upstream_parse)
    def parse(
        self: HFConfigParser,
        model: str | Path,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs,
    ) -> tuple[dict, PreTrainedConfig]:
        overrides = kwargs.get("hf_overrides")
        model_type_override = overrides.get("model_type") if isinstance(overrides, dict) else None
        if model_type_override not in (None, _FORMAL_MODEL_TYPE, _CANONICAL_MODEL_TYPE) or not _is_local_qwen4(
            model, kwargs.get("subfolder") or ""
        ):
            return upstream_parse(self, model, trust_remote_code, revision, code_revision, **kwargs)

        # Import the compatibility class only for the formal checkpoint.
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig

        config_kwargs = without_trust_remote_code(kwargs)
        config_kwargs.pop("hf_overrides", None)
        config_kwargs["local_files_only"] = True
        raw, _ = PreTrainedConfig.get_config_dict(
            model,
            revision=revision,
            code_revision=code_revision,
            **config_kwargs,
        )
        if not _is_formal_qwen4(raw):
            return upstream_parse(self, model, trust_remote_code, revision, code_revision, **kwargs)

        config_kwargs.setdefault("name_or_path", str(model))
        config = Qwen4ExpConfig.from_dict(_canonical_config(raw), **config_kwargs)
        logger.info_once("Resolved local %s with Ascend runtime architecture %s.", _FORMAL_ARCH, _CANONICAL_ARCH)
        return raw, _maybe_remap_hf_config_attrs(config)

    parse._ascend_qwen4_moe_compat = True
    HFConfigParser.parse = parse


def _register_qwen4_renderer() -> None:
    tokenizer = ("vllm.tokenizers.hf", "CachedHfTokenizer")
    renderer = ("vllm_ascend.models.qwen4_exp.renderer", "Qwen4Renderer")
    if TokenizerRegistry.tokenizers.get("qwen4") != tokenizer:
        TokenizerRegistry.register("qwen4", *tokenizer)
    if RENDERER_REGISTRY.renderers.get("qwen4") != renderer:
        RENDERER_REGISTRY.register("qwen4", *renderer)


_install_qwen4_config_compat()
_register_qwen4_renderer()
