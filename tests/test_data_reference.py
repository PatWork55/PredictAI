"""Vérifie que la provenance locale ne peut pas remplacer les empreintes FD001–FD004."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def test_verify_only_rejects_rewritten_local_manifest(tmp_path):
    reference = json.loads((ROOT / "configs/cmapss_reference.json").read_text())
    reference["files"] = {
        name: hashlib.sha256(b"fichier remplace").hexdigest() for name in reference["files"]
    }
    for name in reference["files"]:
        (tmp_path / name).write_bytes(b"fichier remplace")
    (tmp_path / "provenance.json").write_text(json.dumps(reference))
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/download_data.py"),
            "--verify-only",
            "--data-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 1
    assert "ne correspond pas à la référence" in result.stderr
    assert (tmp_path / "train_FD001.txt").read_bytes() == b"fichier remplace"
