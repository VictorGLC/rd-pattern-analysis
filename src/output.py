"""Show selected notebook output without changing its computation."""

from __future__ import annotations

from contextlib import contextmanager
from collections.abc import Iterator

from IPython.utils.capture import capture_output


@contextmanager
def control_output(key: str, show: set[str]) -> Iterator[None]:
    """Run a section and replay its output only when its key is selected."""
    with capture_output() as capturado:
        yield
        # Capture figures even when a cell omits an explicit plt.show().
        import matplotlib.pyplot as plt

        if plt.get_fignums():
            plt.show()
    plt.close("all")
    if key in show or "*" in show:
        capturado.show()