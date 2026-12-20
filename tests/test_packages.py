# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Every directory that holds test files is a package up to ``tests/``, so pytest imports each file as
``tests.<category>.<entry>.<file>``: ``tests/__init__.py`` runs before it, and two files of one name in different
entries do not collide when the whole tree is collected. Host only: no GPU."""

import pathlib

TESTS = pathlib.Path(__file__).resolve().parent


def test_test_directories_are_packages():
    dirs = {d for f in TESTS.rglob("test_*.py") for d in f.parents if TESTS in d.parents}
    assert sorted(str(d.relative_to(TESTS)) for d in dirs if not (d / "__init__.py").is_file()) == []
