# Qwen4-35B-A3B

Qwen4-35B-A3B is a multimodal mixture-of-experts model. On vLLM 0.32, the Ascend
adapter uses the existing QSA, GDN, PLE, and vision implementation with the formal
Qwen4 checkpoint's configuration and native chat tokenizer.

## A3 colocated serving

Use vLLM 0.32.0 and the vLLM Ascend 0.32.0rc1 source tree containing the Qwen4
adapter. The following eager BF16 configuration uses four A3 devices. Set the
visible device IDs for your environment and supply the local model directory.
Keep the checkpoint's tokenizer and processor files in that directory.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_RUST_FRONTEND=0
export HF_HUB_OFFLINE=1
model=/path/to/Qwen4-35B-A3B
qwen4_plugin="$(python -c 'from pathlib import Path; import vllm_ascend; print(Path(vllm_ascend.__file__).parent / "models/qwen4_exp/parser.py")')"

vllm serve "$model" \
  --host 127.0.0.1 --port 8000 \
  --served-model-name Qwen4-35B-A3B \
  --tensor-parallel-size 4 --dtype bfloat16 --kv-cache-dtype bfloat16 \
  --enforce-eager --no-enable-prefix-caching --gpu-memory-utilization 0.8 \
  --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs 4 \
  --trust-remote-code --tokenizer-mode qwen4 \
  --reasoning-parser qwen4 --tool-call-parser qwen4 \
  --reasoning-parser-plugin "$qwen4_plugin" --enable-auto-tool-choice
```

This configuration keeps the multimodal model and its MRoPE path enabled for
text and image requests. The reasoning and tool parsers use the Qwen4 control
tokens. The supported reasoning settings are `low`, `high`, `xhigh`, and disabled
thinking. Disable thinking with `chat_template_kwargs.thinking=false` or
`reasoning_effort=none`.

## Test a chat request

```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"What is 7 plus 8?"}],"max_tokens":128,"temperature":0,"chat_template_kwargs":{"thinking":false}}'
```

For a single-image request, pass an OpenAI `image_url` content part alongside
the question. For the Ascend E2E runner, use
`tests/e2e/cases/models/configs/Qwen/Qwen4-35B-A3B-BF16-TP4-A3.yaml` and set its
`model` field to the path of your local checkpoint.
