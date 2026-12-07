# OpenAI SDK acceptance

Both clients list and retrieve the Inkling model by its Hugging Face ID, collect
two indexed tool calls from a stream, replay the SDK's assistant message with
results in reverse call order, and parse the final structured answer. The
streaming and non-streaming responses must both supply token usage.

The reference checkpoint is ggml-org/Inkling-2-Mini-GGUF at revision
`e8a2cecf0e78914f07cc27b9be711a9b2c7561d9`. Start the server with the
checkpoint in the Hugging Face cache.

```sh
hf download ggml-org/Inkling-2-Mini-GGUF --revision e8a2cecf0e78914f07cc27b9be711a9b2c7561d9 Inkling-2-Mini-IQ4_NL.gguf mmproj-Inkling-2-Mini-Q8_0.gguf
oi-kit-inference serve --model ggml-org/Inkling-2-Mini-GGUF --listen 127.0.0.1:8000
```

From this directory, install the pinned SDKs into a temporary directory and
run the clients. Set `OPENAI_BASE_URL` to select another server and
`OPENAI_MODEL` to select its published model ID.

```sh
sdk_dir=$(mktemp -d)
python3 -m venv "$sdk_dir/venv"
"$sdk_dir/venv/bin/pip" install openai==3.65.0 pydantic==2.14.4
"$sdk_dir/venv/bin/python" python_sdk.py
npm install --prefix "$sdk_dir" openai@7.71.0 zod@4.6.7
cp javascript_sdk.mjs weather.json "$sdk_dir/"
node "$sdk_dir/javascript_sdk.mjs"
```

With prefix caching enabled, run `"$sdk_dir/venv/bin/python" prompt_cache.py`
to check the second turn in JSON and streaming usage. To exercise speculative
reuse with Inkling, cache the SafeTensors checkpoint before starting the GGUF
server. DSpark uses its assistant weights and the target readout from the same
revision. Confirm that the automatic plan selects the discovered assistant.

```sh
hf download thinkingmachines/Inkling-2-Mini --revision ed40e7da625f594fc9c4990f5f66be24873c22d7
```
