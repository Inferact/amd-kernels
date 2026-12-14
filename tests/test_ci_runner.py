# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Host-only unit tests for tools/ci/ci.py direct-container runner helpers."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_ci():
    spec = importlib.util.spec_from_file_location("akr_ci_under_test", ROOT / "tools/ci/ci.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sync_tree_excludes_cache_git_and_optional_package(tmp_path, monkeypatch):
    ci = _load_ci()
    src = tmp_path / "src"
    (src / "amd_kernels").mkdir(parents=True)
    (src / "amd_kernels" / "__init__.py").write_text("")
    (src / "tests").mkdir()
    (src / "tests" / "test_x.py").write_text("")
    (src / ".cache" / "flydsl").mkdir(parents=True)
    (src / ".cache" / "flydsl" / "stale").write_text("x")
    (src / ".git").mkdir()
    (src / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (src / "env.sh").write_text("")

    # Test both rsync (when present) and pure-Python copytree fallback.
    for use_rsync in (True, False):
        if not use_rsync:
            monkeypatch.setattr(ci.shutil, "which", lambda _name: None)
        dst_keep = tmp_path / f"keep_{use_rsync}"
        ci._sync_tree(src, dst_keep, use_installed=False)
        assert (dst_keep / "amd_kernels" / "__init__.py").is_file()
        assert (dst_keep / "tests" / "test_x.py").is_file()
        assert not (dst_keep / ".cache").exists()
        assert not (dst_keep / ".git").exists()

        dst_inst = tmp_path / f"inst_{use_rsync}"
        ci._sync_tree(src, dst_inst, use_installed=True)
        assert not (dst_inst / "amd_kernels").exists()
        assert (dst_inst / "tests" / "test_x.py").is_file()
        assert (dst_inst / "env.sh").is_file()


def test_wrap_command_and_strip_pythonpath(tmp_path):
    ci = _load_ci()
    tree = tmp_path / "tree"
    tree.mkdir()
    direct = ci._wrap_command("direct", tree, "python3 -m pytest tests/test_x.py")
    assert direct[:2] == ["bash", "-c"] and "source env.sh" in direct[2]
    enroot = ci._wrap_command("enroot", tree, "python3 -m pytest tests/test_x.py")
    assert enroot[0].endswith("tools/enroot_test.sh")

    env = {"PYTHONPATH": f"{tree}:/other/path:{tree.resolve()}"}
    ci._strip_tree_from_pythonpath(env, tree)
    assert env["PYTHONPATH"] == "/other/path"
