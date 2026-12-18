"""Shared pytest configuration.  The repository uses synthetic inputs only, so the ``market_data`` marker is
registered for forward compatibility but no test in this suite requires market data."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: test that needs external market data (none in this repository)")
