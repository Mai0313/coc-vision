import os
import sys
import subprocess

import pytest

_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


def run_command(command: list[str]) -> None:
    """Execute a Python module or script command in an isolated subprocess."""
    env = os.environ.copy()
    env["PYTHON_DOTENV_DISABLED"] = "1"
    for var in _PROXY_ENV_VARS:
        env.pop(var, None)

    result = subprocess.run(  # noqa: S603
        [sys.executable, *command], check=False, capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        msg = (
            f"Command failed with exit code {result.returncode}: {command}\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )
        pytest.fail(msg)
