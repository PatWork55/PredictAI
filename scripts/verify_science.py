"""Contrôle les empreintes des modèles figés et des entrées de prétraitement."""

from hashlib import file_digest
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    frozen = json.loads(
        (ROOT / "artifacts/fd001_final_evaluation/frozen_models.json").read_text(encoding="utf-8")
    )
    entries = {
        **frozen["frozen_artifact_sha256"],
        **{
            f"artifacts/fd001_preprocessing/{name}": expected
            for name, expected in frozen["prepared_input_sha256"].items()
        },
    }
    for name, expected in entries.items():
        with (ROOT / name).open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"Empreinte SHA-256 différente : {name}")
    print(
        f"{len(frozen['frozen_artifact_sha256'])} artefacts scientifiques et "
        f"{len(frozen['prepared_input_sha256'])} entrées de prétraitement vérifiés."
    )


if __name__ == "__main__":
    main()
