"""Each worker binds a model relay on this machine; its port must be choosable.

Two workers that share a network namespace (one host, or two containers of one
pod) both asked for port 18188 and the second failed with "Address already in
use" before doing any work.
"""

import pytest

from full_recovery import api_relay_ports


def test_default_ports_are_the_ones_every_earlier_run_used():
    ports = api_relay_ports.from_environ({})
    assert (ports.shape, ports.arrow, ports.text) == (18188, 18189, 18190)
    assert ports.base_url == 'http://127.0.0.1:18188/v1'


def test_environment_moves_all_three_relays_together():
    ports = api_relay_ports.from_environ({'PNG2PPTX_GATEWAY_PORT': '18200'})
    assert ports.by_role() == {'shape': 18200, 'arrow': 18201, 'text': 18202}
    assert ports.url('text') == 'http://127.0.0.1:18202/v1'


def test_empty_value_means_the_default():
    assert api_relay_ports.from_environ({'PNG2PPTX_GATEWAY_PORT': ''}).shape == 18188


@pytest.mark.parametrize('value', ['abc', '80', '65534', '-1'])
def test_unusable_port_is_refused_before_the_job_is_prepared(value):
    with pytest.raises(ValueError, match='PNG2PPTX_GATEWAY_PORT'):
        api_relay_ports.from_environ({'PNG2PPTX_GATEWAY_PORT': value})
