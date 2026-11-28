"""Shape a request for the upstream API, reassemble its streamed reply, and pace request starts."""

from typing import Any, Dict, List, Optional

import copy
import json
import threading
import time


def payload_for_api(
    body: Dict[str, Any],
    model: str,
    force_effort: Optional[str] = None,
    service_tier: Optional[str] = None,
    image_detail: Optional[str] = None,
) -> Dict[str, Any]:
    payload = copy.deepcopy(body)
    template = payload.pop('chat_template_kwargs', {})
    payload['model'] = model
    if image_detail is not None:
        if image_detail not in ('auto', 'low', 'high'):
            raise ValueError('Invalid default image detail')
        for message in payload.get('messages', []):
            content = message.get('content')
            for part in content if isinstance(content, list) else []:
                if part.get('type') == 'image_url' and isinstance(part.get('image_url'), dict):
                    part['image_url'].setdefault('detail', image_detail)
    if service_tier is not None:
        if service_tier not in ('auto', 'default', 'flex', 'priority'):
            raise ValueError('Invalid API service tier')
        payload['service_tier'] = service_tier
    if 'enable_thinking' in template:
        payload.setdefault('thinking', {'type': 'enabled' if template['enable_thinking'] else 'disabled'})
    else:
        payload.setdefault('thinking', {'type': 'enabled'})
    if template.get('reasoning_effort') is not None:
        payload.setdefault('reasoning_effort', template['reasoning_effort'])
    if template.get('pin_reasoning_effort'):
        # A stage pinned its own effort (see arrow_budget); the run-wide force does not replace it.
        if template.get('reasoning_effort') not in ('low', 'medium', 'high'):
            raise ValueError('Invalid pinned reasoning effort')
        payload['reasoning_effort'] = template['reasoning_effort']
        payload['thinking'] = {'type': 'enabled'}
    elif force_effort is not None:
        if force_effort not in ('low', 'medium', 'high'):
            raise ValueError('Invalid forced reasoning effort')
        payload['reasoning_effort'] = force_effort
        payload['thinking'] = {'type': 'enabled'}
    if model.rsplit('/', 1)[-1].startswith('gpt-'):
        # OpenAI reasoning routes do not use GLM template/sampling controls.
        for name in ('thinking', 'temperature', 'seed', 'top_p'):
            payload.pop(name, None)
    payload.update(stream=True, stream_options={'include_usage': True})
    return payload


class IncompleteStream(RuntimeError):
    pass


def assemble(events: List[Any]) -> Dict[str, Any]:
    content, reasoning, metadata = [], [], {}
    usage, finish, done = None, None, False
    for raw in events:
        if raw == '[DONE]':
            done = True
            break
        event = json.loads(raw)
        if event.get('error'):
            raise IncompleteStream('API returned a stream error')
        for key in ('id', 'model', 'created', 'system_fingerprint', 'service_tier'):
            if key in event:
                metadata[key] = event[key]
        usage = event.get('usage') or usage
        for choice in event.get('choices', []):
            if choice.get('index', 0) != 0:
                raise IncompleteStream('Only a single completion is supported')
            finish = choice.get('finish_reason') or finish
            delta = choice.get('delta') or {}
            text = delta.get('content') or ''
            think = delta.get('reasoning_content') or delta.get('reasoning') or ''
            if not isinstance(text, str) or not isinstance(think, str):
                raise IncompleteStream('Non-text API delta')
            content.append(text)
            reasoning.append(think)
    if not done or finish is None:
        raise IncompleteStream('Incomplete API stream; partial output discarded')
    if finish not in ('stop', 'length', 'content_filter'):
        raise IncompleteStream('Unsuccessful API stream finish; partial output discarded')
    return {
        **metadata,
        'object': 'chat.completion',
        'usage': usage,
        'choices': [
            {
                'index': 0,
                'finish_reason': finish,
                'message': {'role': 'assistant', 'content': ''.join(content), 'reasoning_content': ''.join(reasoning)},
            }
        ],
    }


class RequestPacer:
    """One start schedule and rate-limit cooldown shared by all relay threads."""

    def __init__(self, interval: float = 0.0, cooldown: float = 0.0) -> None:
        self.interval, self.cooldown = max(0.0, float(interval)), max(0.0, float(cooldown))
        self.next_start = self.cooldown_until = 0.0
        self.lock = threading.Lock()

    def wait(self, deadline, cancelled):
        while True:
            if cancelled.is_set():
                raise IncompleteStream('API consumer disconnected')
            with self.lock:
                now = time.monotonic()
                if now >= deadline:
                    raise IncompleteStream('API rate-limit queue deadline exceeded')
                delay = max(self.next_start, self.cooldown_until) - now
                if delay <= 0:
                    self.next_start = now + self.interval
                    return
            cancelled.wait(min(delay, 1.0, max(0.0, deadline - now)))

    def limited(self, retry_after: Optional[float] = None) -> None:
        try:
            delay = max(self.cooldown, float(retry_after or 0))
        except (TypeError, ValueError):
            delay = self.cooldown
        with self.lock:
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + delay)
