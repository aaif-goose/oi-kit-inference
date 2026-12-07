"""Exercise the local server with the official Python SDK."""

import json
import os
from pathlib import Path
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel


class Report(BaseModel):
    status: Literal["sunny"]


client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"), api_key="local")
model = os.getenv("OPENAI_MODEL", "ggml-org/Inkling-2-Mini-GGUF")
listed = next(item for item in client.models.list() if item.id == model)
assert client.models.retrieve(model) == listed
request = json.loads(Path(__file__).with_name("weather.json").read_text())
indexes = set()
with client.chat.completions.stream(model=model, **request, stream_options={"include_usage": True}) as stream:
    for event in stream:
        if event.type == "chunk":
            for choice in event.chunk.choices:
                for delta in choice.delta.tool_calls or []:
                    if delta.function and delta.function.arguments:
                        indexes.add(delta.index)
    completion = stream.get_final_completion()

assert completion.usage.completion_tokens > 0
assert completion.choices[0].finish_reason == "tool_calls" and indexes == {0, 1}
message = completion.choices[0].message
calls = message.tool_calls
assert len({call.id for call in calls}) == len(calls) == 2
assert all(call.function.name == "get_weather" for call in calls)
assert sorted(json.loads(call.function.arguments)["city"] for call in calls) == ["Madrid", "Paris"]
request["messages"].append(message)
for call in reversed(calls):
    request["messages"].append({"role": "tool", "tool_call_id": call.id, "content": "sunny"})
request["messages"].append({"role": "user", "content": "Both weather results are available. Answer directly with a JSON object whose status field gives the weather. No further tool calls are needed."})
answer = client.chat.completions.parse(model=model, **request, response_format=Report)
assert answer.choices[0].finish_reason == "stop" and answer.choices[0].message.parsed == Report(status="sunny")
assert answer.usage.completion_tokens > 0 and answer.usage.prompt_tokens_details.cached_tokens >= 0
print("Python SDK agent round trip passed")
