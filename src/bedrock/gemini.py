import asyncio
import base64
import json
from dataclasses import dataclass
from typing import Optional
from .connections import connection_pool, httpx
from .converse import Converse, ConverseAgent, StructuredConverse, MessageContent, ReasoningContent, TokenUsage
from .mantle import _MantleTransport, new_tool_use_id

STOP_REASONS = {'MAX_TOKENS': 'max_tokens'}
RETRYABLE_STATUSES = {429, 500, 502, 503, 504}
UNSIGNED = 'skip_thought_signature_validator'
CONTINUE = 'Continue.'
INTERRUPTED = 'This tool call was interrupted before a result was recorded.'
OFFICE = 'application/vnd.openxmlformats-officedocument'
DOCUMENT_MIME_TYPES = {'pdf': 'application/pdf', 'csv': 'text/csv', 'html': 'text/html', 'txt': 'text/plain', 'md': 'text/markdown', 'doc': 'application/msword',
                       'docx': f'{OFFICE}.wordprocessingml.document', 'xls': 'application/vnd.ms-excel', 'xlsx': f'{OFFICE}.spreadsheetml.sheet'}


def trailing_user_parts(parts):
    if calls := [part['functionCall'] for part in parts if 'functionCall' in part]:
        return [{'functionResponse': {'id': call['id'], 'name': call['name'], 'response': {'error': INTERRUPTED}}} for call in calls]
    return [{'text': CONTINUE}]


class GeminiError(RuntimeError):
    def __init__(self, response):
        self.status_code = response.status_code
        super().__init__(f'Gemini answered {response.status_code}: {response.read().decode()}')


class GeminiStream:
    def __init__(self, client, url, **request):
        self.opened = client.stream('POST', url, **request)
        self.response = self.opened.__enter__()
        if self.response.is_error:
            error = GeminiError(self.response)
            self.opened.__exit__(None, None, None)
            raise error

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return self.opened.__exit__(*error)

    def __iter__(self):
        return (json.loads(line[6:]) for line in self.response.iter_lines() if line.startswith('data: '))


class _GeminiTransport(_MantleTransport):
    @property
    def url(self):
        return f'{self.base_url}/publishers/google/models/{self.model_id}:streamGenerateContent?alt=sse'

    @property
    def tool_params(self):
        declarations = [{'name': t.tool_spec.name, 'description': t.tool_spec.description, 'parametersJsonSchema': t.tool_spec.input_schema.get('json', {})}
                        for t in (self.tool_config.tools if self.tool_config else []) if t.tool_spec]
        if not declarations:
            return {}
        return {'tools': [{'functionDeclarations': declarations}], 'toolConfig': {'functionCallingConfig': self.calling_config}}

    @property
    def calling_config(self):
        choice = self.tool_config.tool_choice
        if choice and choice.tool:
            return {'mode': 'ANY', 'allowedFunctionNames': [choice.tool.name]}
        return {'mode': 'ANY' if choice and choice.any else 'AUTO'}

    @property
    def generation_config(self):
        ic = self.inference_config
        config = {'maxOutputTokens': ic.max_tokens, 'temperature': ic.temperature, 'topP': ic.top_p, 'stopSequences': ic.stop_sequences or None} if ic else {}
        thinking = {'includeThoughts': True, **({'thinkingLevel': effort.upper()} if (effort := self.reasoning_effort) else {})}
        return {**{key: value for key, value in config.items() if value is not None}, 'thinkingConfig': thinking}

    def _build_params(self, messages=None):
        payload = self.build_payload(messages)
        system = {'systemInstruction': {'parts': [{'text': text}]}} if (text := self.payload_system_text(payload)) else {}
        return {**system, 'contents': self.contents(self.payload_messages(payload)), 'generationConfig': self.generation_config, **self.tool_params, **(self.extra_params or {})}

    def contents(self, messages):
        names = {c.tool_use.tool_use_id: c.tool_use.name for message in messages for c in message.content if c.tool_use}
        turns = []
        for message in messages:
            role, parts = ('model', self.model_parts(message.content)) if message.role == 'assistant' else ('user', self.user_parts(message.content, names))
            if not parts:
                continue
            if turns and turns[-1]['role'] == role:
                turns[-1]['parts'].extend(parts)
            else:
                turns.append({'role': role, 'parts': parts})
        if turns and turns[-1]['role'] == 'model':
            turns.append({'role': 'user', 'parts': trailing_user_parts(turns[-1]['parts'])})
        return turns

    def model_parts(self, content):
        parts, signature = [], None
        for c in content:
            if c.reasoning_content:
                signature = c.reasoning_content.thought_signature or signature
            elif part := self.model_part(c):
                parts.append({**part, **({'thoughtSignature': signature} if signature else {})})
                signature = None
        if signature:
            parts.append({'text': '', 'thoughtSignature': signature})
        calls = [part for part in parts if 'functionCall' in part]
        if calls and not any('thoughtSignature' in part for part in parts):
            calls[0]['thoughtSignature'] = UNSIGNED
        return parts

    def model_part(self, c):
        if c.tool_use:
            return {'functionCall': {'id': c.tool_use.tool_use_id, 'name': c.tool_use.name, 'args': c.tool_use.input}}
        return {'text': c.text} if c.text else None

    def user_parts(self, content, names):
        results = [c.tool_result for c in content if c.tool_result]
        answers = [{'functionResponse': {'id': result.tool_use_id, 'name': names[result.tool_use_id], 'response': {'error' if result.status == 'error' else 'output': self._tool_result_text(result)}}} for result in results]
        shown = [item for result in results for item in result.content]
        return answers + [part for c in [*shown, *content] if (part := self.user_part(c))]

    def user_part(self, c):
        if c.image:
            return self.inline(c.image.mime_type, c.image.source.bytes)
        if c.document:
            return self.inline(DOCUMENT_MIME_TYPES[c.document.format], c.document.source.bytes)
        if c.video:
            return {'fileData': {'mimeType': c.video.mime_type, 'fileUri': c.video.source.url}} if c.video.source.url else self.inline(c.video.mime_type, c.video.source.bytes)
        return {'text': c.text} if isinstance(c, MessageContent) and c.text else None

    def inline(self, mime_type, data):
        return {'inlineData': {'mimeType': mime_type, 'data': base64.b64encode(data).decode()}}

    def _openai_stream(self, messages):
        return GeminiStream(connection_pool(self.base_url), self.url, headers={'x-goog-api-key': self.api_key}, json=self._build_params(messages), timeout=self.client_timeout)

    def _start_stream(self):
        super()._start_stream()
        self.streamed_kind = None
        self.streamed_blocks = 0

    def block_key(self, kind):
        self.streamed_blocks += self.streamed_kind != kind
        self.streamed_kind = kind
        return f'{kind}:{self.streamed_blocks}'

    def _chat_chunk(self, chunk):
        self._stream_usage = chunk.get('usageMetadata') or self._stream_usage
        candidate = (chunk.get('candidates') or [{}])[0]
        for part in candidate.get('content', {}).get('parts', []):
            yield from self.part_events(part)
        if finish := candidate.get('finishReason'):
            self._stream_finish_reason = self._stream_finish_reason or STOP_REASONS.get(finish, 'end_turn')

    def part_events(self, part):
        if call := part.get('functionCall'):
            return self.call_events(call, part.get('thoughtSignature'))
        if part.get('thought'):
            return self._emit_reasoning(self.block_key('reasoning'), part['text'])
        return self.text_events(part.get('text', ''), part.get('thoughtSignature'))

    def call_events(self, call, signature):
        key, arguments = self.block_key(f'tool{len(self._stream_output)}'), json.dumps(call.get('args') or {})
        item = self._stream_item(key, 'tool', id=call.get('id') or new_tool_use_id(), name=call['name'], arguments=arguments, signature=signature)
        index = self._stream_block_indexes[key]
        self._stream_finish_reason = 'tool_use'
        yield from self._start_content_block(index, 'tool_use', tool_use_id=item['id'], name=item['name'])
        yield {'type': 'tool_use_input_delta', 'index': index, 'partial_json': arguments}

    def text_events(self, text, signature):
        key = self.block_key('text')
        item = self._stream_item(key, 'text', parts=[])
        item['signature'] = signature or item.get('signature')
        if text:
            yield from self._emit_text(key, text)

    def _stream_content_blocks(self, item):
        signed = [MessageContent(reasoning_content=ReasoningContent(thought_signature=item['signature']))] if item.get('signature') else []
        return signed + super()._stream_content_blocks(item)

    def _stream_usage_obj(self):
        usage = self._stream_usage or {}
        cached = usage.get('cachedContentTokenCount', 0)
        return TokenUsage(input_tokens=usage.get('promptTokenCount', 0) - cached, output_tokens=usage.get('candidatesTokenCount', 0) + usage.get('thoughtsTokenCount', 0),
                          total_tokens=usage.get('totalTokenCount', 0), cache_read_input_tokens=cached)

    def retryable(self, error):
        return super().retryable(error) or isinstance(error, httpx.TransportError) or getattr(error, 'status_code', None) in RETRYABLE_STATUSES

    async def _aget_response(self, messages=None):
        return await asyncio.to_thread(self._get_response, messages)


@dataclass
class Gemini(_GeminiTransport, Converse):
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    api_mode: str = 'chat_completions'
    extra_params: Optional[dict] = None
    session_affinity_header: Optional[str] = None

    @property
    def structured_output_class(self):
        return StructuredGemini

    def with_structured_output(self, output_model, force_choice=True, skip_add_tool=False, first_tool_only=True):
        structured = super().with_structured_output(output_model, force_choice, skip_add_tool, first_tool_only)
        structured.api_key, structured.base_url, structured.extra_params = self.api_key, self.base_url, self.extra_params
        return structured


@dataclass
class GeminiAgent(_GeminiTransport, ConverseAgent):
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    api_mode: str = 'chat_completions'
    extra_params: Optional[dict] = None
    session_affinity_header: Optional[str] = None

    def prune_dangling_reasoning(self):
        pass


@dataclass
class StructuredGemini(_GeminiTransport, StructuredConverse):
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    api_mode: str = 'chat_completions'
    extra_params: Optional[dict] = None
    session_affinity_header: Optional[str] = None

    @property
    def supports_forced_tool_choice(self):
        return True
