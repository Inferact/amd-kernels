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


def test_shard_targets_partition_and_keep_entries_together():
    ci = _load_ci()
    planned = [
        ("repo", 1, "cmd", ""),
        ("gemm/e1/test_a", 1, "cmd", ""),
        ("gemm/e1/test_b", 1, "cmd", ""),
        ("gemm/e1/test_c", 1, "cmd", ""),
        ("gemm/e2/test_a", 1, "cmd", ""),
        ("gemm/e2/test_b", 1, "cmd", ""),
        ("moe/e3/test_a", 8, "cmd", ""),
        ("moe/e4/test_a", 8, "cmd", ""),
        ("norm/e5/test_a", 4, "cmd", ""),
        ("norm/e6/test_a", 4, "cmd", ""),
    ]
    shards = [ci._shard_targets(planned, i, 2) for i in range(2)]
    all_ids = [r[0] for s in shards for r in s]
    assert sorted(all_ids) == sorted(r[0] for r in planned)
    # Each 8-GPU and 4-GPU tier splits 1+1 across the 2 shards.
    for s in shards:
        assert sum(1 for r in s if r[1] == 8) == 1
        assert sum(1 for r in s if r[1] == 4) == 1
    # All 3 files of gemm/e1 stay on the same shard.
    e1_shards = {i for i, s in enumerate(shards) for r in s if r[0].startswith("gemm/e1/")}
    assert len(e1_shards) == 1
