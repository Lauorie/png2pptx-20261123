"""Local ports of the model relays a worker binds on its own machine.

A worker forwards every model request through a relay on 127.0.0.1.  The port
used to be fixed, so two workers sharing a network namespace could not both
start.  ``PNG2PPTX_GATEWAY_PORT`` moves the relay; the two ports after it are
used when a run splits the relay by branch.
"""

from dataclasses import dataclass
from typing import Dict, Mapping

VARIABLE = 'PNG2PPTX_GATEWAY_PORT'
DEFAULT_PORT = 18188
ROLES = ('shape', 'arrow', 'text')


@dataclass(frozen=True)
class GatewayPorts:
    """The first relay port; branch relays follow it in ``ROLES`` order."""

    shape: int = DEFAULT_PORT

    def __post_init__(self) -> None:
        if not 1024 <= self.shape <= 65535 - (len(ROLES) - 1):
            raise ValueError('%s out of range: %d' % (VARIABLE, self.shape))

    @property
    def arrow(self) -> int:
        """Port of the arrow relay when relays are split by branch."""
        return self.shape + 1

    @property
    def text(self) -> int:
        """Port of the text relay when relays are split by branch."""
        return self.shape + 2

    @property
    def base_url(self) -> str:
        """URL of the shared relay."""
        return self.url('shape')

    def by_role(self) -> Dict[str, int]:
        """Return the port of each branch relay."""
        return {role: self.shape + offset for offset, role in enumerate(ROLES)}

    def url(self, role: str) -> str:
        """Return the relay URL of one branch."""
        return 'http://127.0.0.1:%d/v1' % self.by_role()[role]


def from_environ(environ: Mapping[str, str]) -> GatewayPorts:
    """Read the relay port from the environment.

    Args:
        environ: Environment variables.

    Returns:
        The relay ports; the historical ones when the variable is unset or empty.

    Raises:
        ValueError: When the value is not a usable port number.
    """
    raw = environ.get(VARIABLE, '')
    if not raw:
        return GatewayPorts()
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError('%s is not a port number: %r' % (VARIABLE, raw)) from exc
    return GatewayPorts(port)
