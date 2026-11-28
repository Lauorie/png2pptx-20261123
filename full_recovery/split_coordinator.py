"""Lightweight cluster submission supervisor; all generation runs in rjobs.

Wait for currently occupied case slots, without interrupting their owners.
Holding each released slot prevents that capacity from taking further cases.
Only after every slot is owned here is the old controller stopped. New case
views then have disjoint writers and retain canonical checkpoint locations.
"""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from .atomic_json import save
from .json_files import read, sha
from .partition_resume import validate_partition, prepare_partition, all_shape_products, merge_collection
from .split_phases import (
    acquire_released_slots,
    advance_phases,
    cluster_command,
    cluster_state,
    prepare_merge,
    submit_worker,
    validate_running,
)  # noqa: F401  older modules import them from here


def main() -> None:
    try:
        Path('/proc/self/oom_score_adj').write_text('0')
    except OSError:
        pass  # container forbids lowering the OOM score
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    report = Path(plan['report'])
    preflight = read(report / 'probe_v2/preflight_status.json')
    if preflight.get('state') != 'completed' or preflight.get('model') != plan['discovery_model']:
        raise ValueError('Require the successful cluster vision/provider preflight before submission')
    for relative, digest in plan.get('coordinator_code_sha256', {}).items():
        if sha(Path(plan['project']) / relative) != digest:
            raise ValueError('Coordinator implementation changed: ' + relative)
    cancel = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: cancel.set())
    signal.signal(signal.SIGINT, lambda *_: cancel.set())
    owner = (report / 'coordinator.lock').open('a')
    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = report / 'coordinator_state.json'
    state = read(state_path) if state_path.exists() else {'phase': 'draining_active_cases'}
    state.pop('error', None)
    state_mutex = threading.RLock()

    def stamp(phase, **kwargs):
        with state_mutex:
            state.update(
                {'phase': phase, 'at': time.time(), 'pid': os.getpid(), 'supervisor_status': 'running', **kwargs}
            )
            if phase == 'completed':
                state['supervisor_status'] = 'completed'
            save(state_path, state)
            save(
                Path(plan['project']) / 'runs/LATEST_TERRA59_SCHEDULE.json',
                {
                    'at': state['at'],
                    'phase': phase,
                    'supervisor_status': state['supervisor_status'],
                    'state_file': str(state_path),
                    'plan': str(args.plan.resolve()),
                    'previous_run': plan['previous_run'],
                    'shape_runs': {role: plan[role + '_run'] for role in ('cpa', 'discovery')},
                    'shape_jobs': state.get('jobs', {}),
                    'merge_run': plan['merge_run'],
                    'merge_job': state.get('merge_job'),
                    'merge_expected': plan['merge_expected'],
                },
            )

    validate_partition(
        plan['cpa_ids'] + plan['discovery_ids'], [plan['cpa_ids'], plan['discovery_ids']], plan['protected_active_ids']
    )
    previous = Path(plan['previous_run'])
    source = Path(plan['source_run'])
    handles = []
    advance_phases(
        cancel=cancel,
        handles=handles,
        plan=plan,
        previous=previous,
        report=report,
        source=source,
        stamp=stamp,
        state=state,
    )


if __name__ == '__main__':
    main()
