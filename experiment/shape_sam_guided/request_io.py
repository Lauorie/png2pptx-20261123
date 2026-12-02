"""Bounded transport retries, separate from geometry/schema revision budgets."""

import http.client
import json
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, TypeVar

from core import save

T = TypeVar('T')


class ModelTransportError(RuntimeError):
    """No usable service response; never feed this failure to the model as geometry feedback."""


class ModelRefusedError(ModelTransportError):
    """The provider rejected this very request (HTTP 422); the same request cannot succeed later."""


class ServiceFinishedError(ModelTransportError):
    """The service answered that this request failed and that it stopped writing to ``output``."""

    def __init__(self, message: str, output: str) -> None:
        super().__init__(message)
        self.output = output


def retry_finished(
    send: Callable[[], T], output: Path, *, attempts: int = 4, sleep: Callable[[float], None] = time.sleep
) -> T:
    """Send a request again while the service reports it as failed and finished.

    Several SAM instances on one card can run out of GPU memory for a moment.
    The service then answers HTTP 500 after it has released the request, so the
    partial ``output`` has no writer and can be cleared for the next attempt.

    Args:
        send: Sends the request once and returns its result.
        output: Directory the request asked the service to write.
        attempts: Total number of times to send.
        sleep: Waits the given seconds between attempts.

    Returns:
        The result of the first attempt that succeeds.

    Raises:
        ServiceFinishedError: When the last attempt failed too, or the service
            named a different directory than ``output``.
    """
    for attempt in range(attempts):
        try:
            return send()
        except ServiceFinishedError as error:
            if attempt + 1 >= attempts or Path(error.output) != Path(output):
                raise
            shutil.rmtree(output, ignore_errors=True)
            sleep(min(30.0, 5.0 * 2**attempt))
    raise ValueError('Positive attempt count required')


def request_json(opener, url, body, *, trace_path=None, timeout=1200.0, attempts=3, headers=None, busy_only=False):
    if timeout <= 0 or attempts < 1:
        raise ValueError('Positive transport timeout and attempt count required')
    # Headers are deliberately absent from request/transport traces.
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {'Content-Type': 'application/json', **(headers or {})}
    )
    started = time.monotonic()
    history = []
    finished_output = None
    for attempt in range(attempts):
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            break
        entry = {'attempt': attempt, 'started_at': time.time()}
        finished_output = None
        delay = min(8.0, 2.0**attempt)
        try:
            with opener.open(request, timeout=remaining) as response:
                result = json.load(response)
            entry.update(status='received', seconds=time.monotonic() - started)
            history.append(entry)
            if trace_path:
                save(trace_path, {'attempts': history, 'status': 'received'})
            return result
        except urllib.error.HTTPError as exc:
            retryable = exc.code in {408, 429, 500, 502, 503, 504}
            if busy_only:
                # This exact service response precedes acquiring its inference
                # lock. The request was NOT accepted, so retry cannot create a
                # second writer. Timeouts and all other errors remain terminal.
                try:
                    detail = json.loads(exc.read(4096))
                except (ValueError, UnicodeError):
                    detail = {}
                if not isinstance(detail, dict):
                    detail = {}
                retryable = exc.code == 503 and detail.get('error') == 'SAM is busy; retry after this request finishes'
                if exc.code == 500 and isinstance(detail.get('output'), str):
                    # Sent after the service released the request: nobody writes there any more.
                    finished_output = detail['output']
            entry.update(error_type=type(exc).__name__, http_status=exc.code, retryable=retryable)
            retry_after = exc.headers.get('Retry-After') if exc.headers else None
            try:
                if retry_after is not None:
                    delay = min(30.0, max(delay, float(retry_after)))
            except ValueError:
                pass
            exc.close()
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as exc:
            retryable = not busy_only
            entry.update(error_type=type(exc).__name__, retryable=retryable)
        except (ValueError, UnicodeError) as exc:
            retryable = False
            entry.update(error_type=type(exc).__name__, retryable=False)
        entry.update(status='failed', seconds=time.monotonic() - started)
        history.append(entry)
        if trace_path:
            save(trace_path, {'attempts': history, 'status': 'failed'})
        remaining = timeout - (time.monotonic() - started)
        if not retryable or attempt + 1 >= attempts or remaining <= delay:
            break
        time.sleep(delay)
    last = history[-1] if history else {'error_type': 'DeadlineExceeded'}
    if last.get('http_status') == 422:
        raise ModelRefusedError('Model service refused the request (HTTP 422); output unavailable')
    message = (
        'Model transport failed after '
        + str(len(history))
        + ' attempt(s): '
        + last['error_type']
        + (' HTTP ' + str(last['http_status']) if 'http_status' in last else '')
    )
    if finished_output is not None:
        raise ServiceFinishedError(message, finished_output)
    raise ModelTransportError(message)
