"""A SAM request the service itself reports as failed and finished is asked again.

With several workers on one card a SAM instance ran out of GPU memory for a
moment and answered HTTP 500.  The client treated every 500 as final, so one
such answer among 2,500 requests failed the whole image.  The service's own
500 names the output directory and is sent after it stopped writing there, so
unlike a timeout it is safe to clear that directory and ask again.
"""

import io
import json
import sys
import urllib.error
from pathlib import Path
from typing import Any, Callable, List
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiment/shape_sam_guided'))
from request_io import ModelTransportError, ServiceFinishedError, request_json, retry_finished  # noqa: E402


def http_500(body: Any) -> urllib.error.HTTPError:
    return urllib.error.HTTPError('http://sam/', 500, 'failed', {}, io.BytesIO(json.dumps(body).encode()))


def failing_then_ok(failures: int, output: Path, calls: List[int]) -> Callable[[], dict]:
    def send() -> dict:
        calls.append(1)
        if len(calls) <= failures:
            output.mkdir()
            (output / 'request.json').write_text('{}')
            raise ServiceFinishedError('HTTP 500', str(output))
        output.mkdir()
        return {'ok': True}

    return send


def test_a_500_that_names_its_output_is_reported_as_finished():
    opener = Mock()
    opener.open.side_effect = http_500({'error': 'CUDA out of memory', 'output': '/job/masks/service_output'})
    with pytest.raises(ServiceFinishedError) as caught:
        request_json(opener, 'http://sam/', {}, busy_only=True)
    assert caught.value.output == '/job/masks/service_output'
    assert opener.open.call_count == 1


@pytest.mark.parametrize('body', [{'error': 'bad gateway'}, ['not', 'an', 'object'], {'output': 7}])
def test_any_other_500_stays_an_unknown_state(body):
    opener = Mock()
    opener.open.side_effect = http_500(body)
    with pytest.raises(ModelTransportError) as caught:
        request_json(opener, 'http://sam/', {}, busy_only=True)
    assert not isinstance(caught.value, ServiceFinishedError)


def test_the_abandoned_directory_is_cleared_and_the_request_sent_again(tmp_path):
    output, calls, waits = tmp_path / 'service_output', [], []
    assert retry_finished(failing_then_ok(2, output, calls), output, sleep=waits.append) == {'ok': True}
    assert len(calls) == 3 and waits == [5.0, 10.0]
    assert not (output / 'request.json').exists()


def test_it_gives_up_after_the_attempts_and_keeps_the_last_evidence(tmp_path):
    output, calls = tmp_path / 'service_output', []
    with pytest.raises(ServiceFinishedError):
        retry_finished(failing_then_ok(9, output, calls), output, attempts=2, sleep=lambda _: None)
    assert len(calls) == 2 and (output / 'request.json').exists()


def test_a_directory_the_service_did_not_name_is_never_removed(tmp_path):
    output, other = tmp_path / 'service_output', tmp_path / 'elsewhere'
    output.mkdir()

    def send() -> dict:
        raise ServiceFinishedError('HTTP 500', str(other))

    with pytest.raises(ServiceFinishedError):
        retry_finished(send, output, sleep=lambda _: None)
    assert output.is_dir()
