"""Reliability of the SAM evidence transport (split from test_forward)."""

import io
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch, Mock
from pathlib import Path
from core import read, save


class ReliabilityTests(unittest.TestCase):
    def test_transient_http_error_retries_identical_request(self):
        from request_io import request_json

        opener = Mock()
        opener.open.side_effect = [
            urllib.error.HTTPError('http://local', 503, 'busy', {}, None),
            io.BytesIO(b'{"ok":true}'),
        ]
        with tempfile.TemporaryDirectory() as d, patch('request_io.time.sleep') as sleep:
            trace = Path(d) / 'trace.json'
            self.assertEqual(request_json(opener, 'http://local', {'unchanged': True}, trace_path=trace), {'ok': True})
            self.assertEqual(opener.open.call_count, 2)
            self.assertIs(opener.open.call_args_list[0].args[0], opener.open.call_args_list[1].args[0])
            self.assertEqual(read(trace)['attempts'][0]['http_status'], 503)
            sleep.assert_called_once()

    def test_permanent_http_error_and_retry_exhaustion_are_bounded(self):
        from request_io import request_json, ModelTransportError

        with patch('request_io.time.sleep'):
            for failure, expected in [
                (urllib.error.HTTPError('http://local', 400, 'invalid', {}, None), 1),
                (urllib.error.URLError('disconnected'), 3),
            ]:
                opener = Mock()
                opener.open.side_effect = failure
                with self.assertRaises(ModelTransportError):
                    request_json(opener, 'http://local', {})
                self.assertEqual(opener.open.call_count, expected)

    def test_transport_error_does_not_poison_forward_schema_cache(self):
        from request_io import ModelTransportError
        from runtime import ForwardRuntime

        model = Mock()
        model.config = {'glm_max_tokens': 100, 'seed': 42, 'glm_url': 'http://local'}
        model.slots = __import__('threading').BoundedSemaphore(1)
        model.post.side_effect = [
            ModelTransportError('temporary failure'),
            {'choices': [{'finish_reason': 'stop', 'message': {'content': '{"ok": true}'}}]},
        ]
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            runtime = ForwardRuntime(model, {'shape_schema_retries': 1}, folder)
            args = (folder, 'observe', 'system', {'task': 'unchanged'}, [], lambda x: x, 100)
            with self.assertRaises(ModelTransportError):
                runtime.call(*args)
            self.assertFalse((folder / 'observe_00/error_0.json').exists())
            self.assertEqual(runtime.call(*args), {'ok': True})
            self.assertEqual(model.post.call_args_list[0].args, model.post.call_args_list[1].args)
            self.assertFalse((folder / 'observe_01').exists())

    def test_transport_timeout_budget_prevents_another_attempt(self):
        from request_io import request_json, ModelTransportError

        opener = Mock()
        opener.open.side_effect = urllib.error.URLError('slow disconnect')
        with (
            patch('request_io.time.monotonic', side_effect=[0.0, 0.0, 1199.5, 1199.5]),
            patch('request_io.time.sleep') as sleep,
        ):
            with self.assertRaises(ModelTransportError):
                request_json(opener, 'http://local', {})
        self.assertEqual(opener.open.call_count, 1)
        sleep.assert_not_called()

    def test_evaluation_failure_keeps_other_progress_and_records_error(self):
        import report

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = root / 'config.json'
            save(config, {'glm_concurrency': 2})
            save(root / 'manifest.json', {'images': [{'id': x} for x in ['a', 'b', 'c']]})

            def evaluate(root, item, *unused):
                if item['id'] == 'b':
                    raise RuntimeError('fixture failure')
                return {'id': item['id']}

            with (
                patch.object(sys, 'argv', ['report', '--run-dir', str(root), '--config', str(config)]),
                patch.object(report, 'Models'),
                patch.object(report, 'case_report', side_effect=evaluate),
            ):
                with self.assertRaisesRegex(RuntimeError, '1 evaluations failed'):
                    report.main()
            self.assertEqual(read(root / 'evaluation_progress.json')['completed'], 2)
            self.assertEqual(read(root / 'evaluation_progress.json')['failed'], 1)
            self.assertEqual(read(root / 'evaluation_errors.json')[0]['id'], 'b')
            self.assertFalse((root / 'aggregate.json').exists())

    def test_worker_detects_service_death_during_evaluation(self):
        from worker import wait_workload

        child = Mock()
        child.poll.return_value = None
        service = Mock()
        service.poll.side_effect = [None, 1]
        with tempfile.TemporaryDirectory() as d, patch('worker.time.sleep'):
            root = Path(d)
            with self.assertRaisesRegex(RuntimeError, 'paired_evaluation'):
                wait_workload(child, [service], root, {'phase': 'paired_evaluation', 'active_code': 'fixture'})
            self.assertIn('heartbeat_at', read(root / 'status.json'))

    def test_resume_progress_counts_existing_receipts_and_partial_pairs(self):
        from worker import completion_counts

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            save(root / 'manifest.json', {'images': [{'id': x} for x in ['a', 'b', 'c']]})
            for arm, ident in [('glm_control', 'a'), ('sam_forward', 'a'), ('sam_forward', 'b')]:
                save(root / arm / 'cases' / ident / 'forward_complete.json', {})
            self.assertEqual(
                completion_counts(root),
                {'forward_pairs_complete': 1, 'forward_arms_complete': 3, 'forward_pairs_expected': 3},
            )


if __name__ == '__main__':
    unittest.main()
