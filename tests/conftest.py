# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Skips a test when this GPU has too few CUs for a package it launches (``RESIDENT``: the launch would never end): the
package its directory is named after, and those its ``launches`` marker names."""
import importlib.util
from pathlib import Path

import pytest

from amd_kernels.routes import resident_blocker

TESTS = Path(__file__).parent


def pytest_configure(config):
    config.addinivalue_line("markers", "launches(*packages): packages the test launches besides its directory's")


def pytest_collection_modifyitems(items):
    for item in items:
        parts = item.path.relative_to(TESTS).parts
        packages = [p for mark in item.iter_markers("launches") for p in mark.args]
        if len(parts) > 2:
            packages.append(".".join(parts[:2]))
        for package in packages:
            name = f"amd_kernels.{package}"
            reason = resident_blocker(name) if importlib.util.find_spec(name) else None
            if reason is not None:
                item.add_marker(pytest.mark.skip(reason=f"{package} {reason}"))
