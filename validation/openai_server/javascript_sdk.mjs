import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import OpenAI from 'openai';
import { zodResponseFormat } from 'openai/helpers/zod';
import { z } from 'zod';

const client = new OpenAI({ baseURL: process.env.OPENAI_BASE_URL ?? 'http://127.0.0.1:8000/v1', apiKey: 'local' });
const model = process.env.OPENAI_MODEL ?? 'ggml-org/Inkling-2-Mini-GGUF';
const listed = (await client.models.list()).data.find(item => item.id === model);
assert.deepEqual(await client.models.retrieve(model), listed);
const request = JSON.parse(await readFile(new URL('weather.json', import.meta.url), 'utf8'));
const indexes = new Set();
const stream = client.chat.completions.stream({ model, ...request, stream_options: { include_usage: true } });
stream.on('chunk', chunk => {
  for (const choice of chunk.choices) {
    for (const delta of choice.delta.tool_calls ?? []) {
      if (delta.function?.arguments) indexes.add(delta.index);
    }
  }
});
const completion = await stream.finalChatCompletion();
assert.ok(completion.usage.completion_tokens > 0);
assert.equal(completion.choices[0].finish_reason, 'tool_calls');
assert.deepEqual(indexes, new Set([0, 1]));
const message = completion.choices[0].message;
const calls = message.tool_calls;
assert.equal(calls.length, 2);
assert.equal(new Set(calls.map(call => call.id)).size, 2);
assert.ok(calls.every(call => call.function.name === 'get_weather'));
assert.deepEqual(calls.map(call => JSON.parse(call.function.arguments).city).sort(), ['Madrid', 'Paris']);
request.messages.push(message);
for (const call of [...calls].reverse()) {
  request.messages.push({ role: 'tool', tool_call_id: call.id, content: 'sunny' });
}
request.messages.push({ role: 'user', content: 'Both weather results are available. Answer directly with a JSON object whose status field gives the weather. No further tool calls are needed.' });
const answer = await client.chat.completions.parse({
  model, ...request, response_format: zodResponseFormat(z.object({ status: z.literal('sunny') }), 'report'),
});
assert.equal(answer.choices[0].finish_reason, 'stop');
assert.deepEqual(answer.choices[0].message.parsed, { status: 'sunny' });
assert.ok(answer.usage.completion_tokens > 0 && answer.usage.prompt_tokens_details.cached_tokens >= 0);
console.log('JavaScript SDK agent round trip passed');
