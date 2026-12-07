"""Verify follow-up prefix reuse with the official OpenAI client."""

import os
from uuid import uuid4

from openai import OpenAI


client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"), api_key="local")
model = os.getenv("OPENAI_MODEL", "ggml-org/Inkling-2-Mini-GGUF")
for streaming in (False, True):
    # A unique first message keeps previous test runs from priming this conversation.
    system = f"Session {uuid4()}. " + "Use tools when needed and answer the question clearly. " * 192
    messages = [{"role": "system", "content": system}, {"role": "user", "content": "hello"}]
    options = dict(model=model, temperature=0, seed=1, max_completion_tokens=16)
    first = client.chat.completions.create(messages=messages, **options)
    assert first.usage.prompt_tokens_details.cached_tokens == 0
    messages.extend([first.choices[0].message, {"role": "user", "content": "what is goose?"}])
    usage = None
    if streaming:
        with client.chat.completions.create(messages=messages, stream=True, stream_options={"include_usage": True}, **options) as stream:
            for chunk in stream:
                if chunk.usage is not None:
                    assert not chunk.choices
                    usage = chunk.usage
    else:
        usage = client.chat.completions.create(messages=messages, **options).usage
    assert usage is not None
    cached = usage.prompt_tokens_details.cached_tokens
    assert first.usage.prompt_tokens - 64 <= cached <= first.usage.prompt_tokens
    assert cached < usage.prompt_tokens
    print(f"stream={streaming}: {cached} of {usage.prompt_tokens} follow-up tokens cached")
