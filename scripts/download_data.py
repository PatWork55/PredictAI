"""Installe et vérifie les données NASA C-MAPSS depuis une archive locale ou distante."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat
import sys
import tempfile
from urllib.parse import urljoin, urlsplit
from zipfile import BadZipFile, ZipFile

import requests

from validate_data import RAW_DIR, SUBSETS, validate_subset

SOURCE_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/"
    "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)
DOWNLOAD_URLS = (
    "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1",
    SOURCE_URL,
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
)
REFERENCE = Path(__file__).resolve().parents[1] / "configs" / "cmapss_reference.json"
MANIFEST = "provenance.json"
MAX_DOWNLOAD = 100 * 1024**2
MAX_EXPANDED = 200 * 1024**2
MAX_REDIRECTS = 5
DATA_NAMES = {f"{prefix}_{subset}.txt" for prefix in ("train", "test", "RUL") for subset in SUBSETS}
DOC_SUFFIXES = {".txt", ".pdf", ".md", ".doc", ".docx", ".rtf", ".html", ".htm"}


def file_digest(path: Path) -> str:
    """Calcule l'empreinte SHA-256 sans charger le fichier entier en mémoire."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cache_is_valid(data_dir: Path, archive_digest: str | None = None) -> bool:
    """Compare les fichiers présents aux empreintes enregistrées à l'extraction."""
    try:
        manifest = json.loads((data_dir / MANIFEST).read_text(encoding="utf-8"))
        files = manifest["files"]
        return (
            (
                manifest["source_url"] in DOWNLOAD_URLS
                or (manifest["source_url"] is None and bool(manifest.get("local_archive")))
            )
            and re.fullmatch(r"[a-f0-9]{64}", manifest["archive_sha256"]) is not None
            and (archive_digest is None or manifest["archive_sha256"] == archive_digest)
            and DATA_NAMES < files.keys()
            and all(files.get(name) == digest for name, digest in reference_files().items())
            and all(
                Path(name).name == name
                and PureWindowsPath(name).name == name
                and (data_dir / name).is_file()
                and file_digest(data_dir / name) == digest
                for name, digest in files.items()
            )
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def reference_files() -> dict[str, str]:
    """Renvoie les empreintes des fichiers scientifiques de référence."""
    files = json.loads(REFERENCE.read_text(encoding="utf-8"))["files"]
    return {name: files[name] for name in sorted(DATA_NAMES)}


def download_archive(destination: Path, url: str) -> str:
    """Télécharge par blocs en suivant un nombre limité de redirections HTTPS."""
    for _ in range(MAX_REDIRECTS + 1):
        target = urlsplit(url)
        if target.scheme != "https" or not target.hostname or target.username is not None:
            raise ValueError("Le téléchargement exige une URL HTTPS sans identifiants.")
        with requests.get(url, stream=True, timeout=(10, 30), allow_redirects=False) as response:
            if response.is_redirect:
                url = urljoin(response.url, response.headers["Location"])
                continue
            response.raise_for_status()
            if response.status_code != 200:
                raise ValueError(f"Statut HTTP inattendu : {response.status_code}.")
            digest = hashlib.sha256()
            size = 0
            with destination.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=1024**2):
                    size += len(chunk)
                    if size > MAX_DOWNLOAD:
                        raise ValueError("L'archive dépasse la taille maximale prévue.")
                    digest.update(chunk)
                    stream.write(chunk)
            return digest.hexdigest()
    raise ValueError("Trop de redirections lors du téléchargement de l’archive.")


def extract_archive(archive_path: Path, destination: Path) -> dict[str, str]:
    """Copie les données et la documentation originales, y compris dans les ZIP internes."""
    files = {}
    expanded_size = 0

    def visit(archive: ZipFile, depth: int) -> None:
        nonlocal expanded_size
        if depth > 3:
            raise ValueError("Trop de niveaux d'archives ZIP imbriquées.")
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            windows_path = PureWindowsPath(member.filename)
            mode = (member.external_attr >> 16) & 0xFFFF
            if (
                path.is_absolute()
                or windows_path.anchor
                or ".." in path.parts
                or "\\" in member.filename
                or ":" in member.filename
                or stat.S_ISLNK(mode)
            ):
                raise ValueError(f"Entrée ZIP non autorisée : {member.filename!r}.")
            if member.is_dir() or "__MACOSX" in path.parts or path.name.startswith("."):
                continue

            suffix = path.suffix.lower()
            is_nested = suffix == ".zip"
            if not is_nested and suffix not in DOC_SUFFIXES and path.name not in DATA_NAMES:
                continue
            expanded_size += member.file_size
            if expanded_size > MAX_EXPANDED:
                raise ValueError("Le contenu décompressé dépasse la taille maximale prévue.")

            # Seul le nom de fichier est conservé. Les collisions sont refusées.
            content = archive.read(member)
            if is_nested:
                with ZipFile(io.BytesIO(content)) as nested:
                    visit(nested, depth + 1)
            else:
                target = destination / path.name
                if path.name in files:
                    if files[path.name] != hashlib.sha256(content).hexdigest():
                        raise ValueError(f"Deux fichiers différents portent le nom {path.name}.")
                    continue
                target.write_bytes(content)
                files[path.name] = hashlib.sha256(content).hexdigest()

    with ZipFile(archive_path) as archive:
        visit(archive, 0)
    missing = DATA_NAMES - files.keys()
    if missing:
        raise ValueError(f"Fichiers absents de l'archive : {', '.join(sorted(missing))}.")
    if not files.keys() - DATA_NAMES:
        raise ValueError("Documentation originale absente de l'archive.")
    return files


def extract_verified(archive: Path, destination: Path) -> dict[str, str]:
    """Valide les fichiers scientifiques avant toute installation."""
    files = extract_archive(archive, destination)
    mismatches = [
        name for name, expected in reference_files().items() if files.get(name) != expected
    ]
    if mismatches:
        raise ValueError(f"SHA-256 différents de la référence : {', '.join(mismatches)}.")
    for subset in SUBSETS:
        validate_subset(subset, destination)
    return files


def main() -> int:
    """Installe les fichiers après validation dans un répertoire temporaire."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Chemin du ZIP local à utiliser hors ligne.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Vérifie la copie locale sans réseau ni écriture.",
    )
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    data_dir = args.data_dir
    try:
        local_archive = args.archive.expanduser() if args.archive is not None else None
        local_digest = file_digest(local_archive) if local_archive is not None else None
        if cache_is_valid(data_dir, local_digest):
            try:
                for subset in SUBSETS:
                    validate_subset(subset, data_dir)
            except (OSError, ValueError) as error:
                print(f"Validation du cache en échec : {error}", file=sys.stderr)
            else:
                print(f"Données NASA déjà présentes et valides dans {data_dir}.")
                return 0
        if args.verify_only:
            raise ValueError("La copie locale ne correspond pas à la référence C-MAPSS.")
        data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".cmapss-", dir=data_dir) as temporary:
            staging = Path(temporary)
            if local_archive is None:
                archive = staging / "download.zip"
                for index, source in enumerate(DOWNLOAD_URLS):
                    extracted = staging / f"source-{index}"
                    extracted.mkdir()
                    print(f"Téléchargement de {source}", flush=True)
                    try:
                        digest = download_archive(archive, source)
                        files = extract_verified(archive, extracted)
                        break
                    except (
                        requests.RequestException,
                        ValueError,
                        BadZipFile,
                        RuntimeError,
                    ) as error:
                        print(f"Source indisponible : {error}", file=sys.stderr)
                else:
                    raise ValueError("Aucune source n’a fourni une archive C-MAPSS valide.")
            else:
                print(f"Import de l'archive locale {local_archive}", flush=True)
                extracted = staging
                digest = local_digest
                files = extract_verified(local_archive, extracted)
            conflicts = [
                name
                for name, expected in files.items()
                if (data_dir / name).exists() and file_digest(data_dir / name) != expected
            ]
            if conflicts:
                raise ValueError(
                    f"Fichiers existants préservés ; choisir un autre dossier : {', '.join(conflicts)}."
                )
            manifest = {
                "source_url": source if local_archive is None else None,
                "archive_sha256": digest,
                "files": files,
            }
            if local_archive is not None:
                manifest["local_archive"] = local_archive.name
            (staging / MANIFEST).write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            # Le manifeste est publié en dernier pour signaler une extraction complète.
            for name in (*(name for name in files if not (data_dir / name).exists()), MANIFEST):
                ((staging if name == MANIFEST else extracted) / name).replace(data_dir / name)
        print(f"Données NASA validées dans {data_dir}. SHA-256 : {digest}")
    except (requests.RequestException, OSError, ValueError, BadZipFile, RuntimeError) as error:
        print(f"Échec de l'installation ou de la vérification C-MAPSS : {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
