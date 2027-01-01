from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path

from kymem.cli import main as cli_main
from kymem.config import load_config
from kymem.handoff import (
    EXIT_LOCK_BUSY,
    EXIT_MISMATCH,
    EXIT_OK,
    EXIT_VALIDATION,
    HandoffEngine,
)


def _make_handoff_cfg(tmp_path: Path):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        "\n".join(
            [
                "[paths]",
                f'home = "{(tmp_path / "data").as_posix()}"',
                f'workspace = "{(tmp_path / "ws").as_posix()}"',
                "",
                "[handoff]",
                "max_lines = 10",
                'link_scheme = "t3-thread://"',
            ]
        ),
        encoding="utf-8",
    )
    return cfg_file, load_config(cfg_file, env={}, home_dir=tmp_path / "h")


def test_verify_registry_and_mismatch(tmp_path: Path) -> None:
    _cfg_file, cfg = _make_handoff_cfg(tmp_path)
    reg = tmp_path / "registry.md"
    reg.write_text(
        "\n".join(
            [
                "# Registry",
                "| project | environmentId | projectId | cos_thread_id | role_card_path | handoff_path | generation | last_archive_date | enabled |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                "| demo | env-1 | proj-1 | th-1 | roles/demo.md | roles/handoff.md | R1-G2 | 2026-12-01 | true |",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    engine = HandoffEngine(cfg.handoff)

    ok = engine.verify_registry(
        registry_path=reg,
        project="demo",
        env_id="env-1",
        project_id="proj-1",
        thread_id="th-1",
        generation="R1-G2",
    )
    assert ok.exit_code == EXIT_OK
    assert ok.payload["enabled"] is True

    miss = engine.verify_registry(registry_path=reg, project="unknown")
    assert miss.exit_code == EXIT_VALIDATION
    assert miss.payload["code"] == "PROJECT_NOT_FOUND"

    bad = engine.verify_registry(registry_path=reg, project="demo", generation="R1-G9")
    assert bad.exit_code == EXIT_MISMATCH
    assert bad.payload["code"] == "REGISTRY_MISMATCH"


def test_validate_publish_rollback_and_link_retention(tmp_path: Path) -> None:
    _cfg_file, cfg = _make_handoff_cfg(tmp_path)
    engine = HandoffEngine(cfg.handoff)

    real_target = tmp_path / "real-handoff.md"
    real_target.write_text(
        "# Handoff\n- [Worker](t3-thread://v2/env/t1)\n- [Old](t3-thread://v2/env/t2)\n",
        encoding="utf-8",
    )
    symlink_target = tmp_path / "handoff-link.md"
    symlink_target.symlink_to(real_target)

    base_hash = engine.hash_file(symlink_target).payload["sha256"]

    # 1. Missing removed_evidence for dropped link -> UNACCOUNTED_LINK_DROP.
    cand_drop = tmp_path / "cand_drop.md"
    cand_drop.write_text(
        f'<!--DREAM_META\n{json.dumps({"base_handoff_sha256": base_hash})}\n-->\n'
        "# Handoff v2\n- [Worker](t3-thread://v2/env/t1)\n",
        encoding="utf-8",
    )
    drop_res = engine.validate_candidate(cand_drop, symlink_target)
    assert drop_res.exit_code == EXIT_VALIDATION
    assert drop_res.payload["code"] == "UNACCOUNTED_LINK_DROP"

    # 2. Over max_lines budget -> OVER_BUDGET_SKIP.
    cand_over = tmp_path / "cand_over.md"
    cand_over.write_text(
        f'<!--DREAM_META\n{json.dumps({"base_handoff_sha256": base_hash})}\n-->\n'
        + ("line\n" * 12),
        encoding="utf-8",
    )
    assert engine.validate_candidate(cand_over, symlink_target).payload["code"] == "OVER_BUDGET_SKIP"

    # 3. Valid candidate with accounted removed_evidence publishes atomically while preserving symlink!
    meta = {
        "base_handoff_sha256": base_hash,
        "removed_evidence": {"t3-thread://v2/env/t2": "archived after completion"},
    }
    cand_ok = tmp_path / "cand_ok.md"
    cand_ok.write_text(
        f"<!--DREAM_META\n{json.dumps(meta)}\n-->\n"
        "# Handoff v2\n- [Worker](t3-thread://v2/env/t1)\n",
        encoding="utf-8",
    )
    pub = engine.publish_handoff(cand_ok, symlink_target, prev_generation="R1-G1")
    assert pub.exit_code == EXIT_OK
    assert symlink_target.is_symlink()
    assert "# Handoff v2" in real_target.read_text(encoding="utf-8")

    # 4. Rollback with wrong SHA -> ROLLBACK_TARGET_MISMATCH (exit 3).
    bad_rb = engine.rollback_handoff(symlink_target, expected_sha="0" * 64)
    assert bad_rb.exit_code == EXIT_MISMATCH
    assert bad_rb.payload["code"] == "ROLLBACK_TARGET_MISMATCH"

    # 5. Valid rollback restores .prev and sets circuit_broken + previous_generation in dream-state.json.
    state_file = tmp_path / "dream-state.json"
    engine.update_state(state_file, "demo", {"generation": "R1-G2", "hydration_verified": True})
    rb = engine.rollback_handoff(symlink_target, state_path=state_file, project="demo")
    assert rb.exit_code == EXIT_OK
    assert "t3-thread://v2/env/t2" in real_target.read_text(encoding="utf-8")
    state_data = json.loads(state_file.read_text(encoding="utf-8"))
    assert state_data["projects"]["demo"]["generation"] == "R1-G1"
    assert state_data["projects"]["demo"]["hydration_verified"] is False
    assert state_data["projects"]["demo"]["circuit_broken"] is True


def test_handoff_lock_contention_and_cli(tmp_path: Path, capsys) -> None:
    cfg_file, cfg = _make_handoff_cfg(tmp_path)
    lock_file = cfg.handoff.run_lock
    lock_file.parent.mkdir(parents=True, exist_ok=True)

    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        code = cli_main(["--config", str(cfg_file), "handoff", "lock-exec", "--", "true"])
        assert code == EXIT_LOCK_BUSY
        assert json.loads(capsys.readouterr().out)["code"] == "LOCK_BUSY"
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # Unlocked execution succeeds and propagates exit code.
    assert cli_main(["--config", str(cfg_file), "handoff", "lock-exec", "--", "true"]) == 0
    missing = tmp_path / "missing.md"
    assert cli_main(["--config", str(cfg_file), "handoff", "hash", "--file", str(missing)]) == 0
    assert json.loads(capsys.readouterr().out)["sha256"] == "MISSING"


def test_first_publish_rollback_and_corrupted_prev_rejection(tmp_path: Path) -> None:
    _cfg_file, cfg = _make_handoff_cfg(tmp_path)
    engine = HandoffEngine(cfg.handoff)

    target = tmp_path / "brand-new-handoff.md"
    # Pre-seed stale .prev to confirm first-publish removes it instead of restoring stale data.
    stale_prev = Path(f"{target}.prev")
    stale_prev.write_text("stale garbage\n", encoding="utf-8")

    cand = tmp_path / "cand-first.md"
    cand.write_text(
        '<!--DREAM_META\n{"base_handoff_sha256": "MISSING"}\n-->\n# First Handoff\n',
        encoding="utf-8",
    )
    pub = engine.publish_handoff(cand, target, prev_generation="R0-G0")
    assert pub.exit_code == EXIT_OK
    assert not stale_prev.exists()

    state_file = tmp_path / "dream-state.json"
    rb = engine.rollback_handoff(target, state_path=state_file, project="demo")
    assert rb.exit_code == EXIT_OK
    assert rb.payload["restored_sha256"] == "MISSING"
    assert not target.exists()
    state_data = json.loads(state_file.read_text(encoding="utf-8"))
    assert state_data["projects"]["demo"]["circuit_broken"] is True

    # Tampered .prev backup must be rejected with EXIT_MISMATCH.
    target.write_text("v1\n", encoding="utf-8")
    v1_sha = engine.hash_file(target).payload["sha256"]
    cand2 = tmp_path / "cand-v2.md"
    cand2.write_text(
        f'<!--DREAM_META\n{json.dumps({"base_handoff_sha256": v1_sha})}\n-->\nv2\n',
        encoding="utf-8",
    )
    assert engine.publish_handoff(cand2, target).exit_code == EXIT_OK
    Path(f"{target}.prev").write_text("tampered\n", encoding="utf-8")
    bad_rb = engine.rollback_handoff(target)
    assert bad_rb.exit_code == EXIT_MISMATCH
    assert bad_rb.payload["code"] == "ROLLBACK_PREV_MISMATCH"
