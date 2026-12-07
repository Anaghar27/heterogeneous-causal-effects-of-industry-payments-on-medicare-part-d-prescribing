"""Archive report outputs before a pipeline step replaces them."""

from datetime import datetime, timezone
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from .config import PROJECT, SAVE_REPORT_VERSIONS


def archive_outputs(step: str, *paths: Path) -> None:
    if not SAVE_REPORT_VERSIONS:
        return

    existing = [path for path in paths if path.is_file()]
    if not existing:
        return

    versions = PROJECT / "reports" / "versions"
    versions.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")

    # Publish the version once every file has been copied.
    with TemporaryDirectory(dir=versions, prefix=".staging-") as staging_dir:
        staging = Path(staging_dir)
        snapshot = staging / "snapshot"
        for path in existing:
            archived_file = snapshot / path.relative_to(PROJECT)
            archived_file.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, archived_file)

        version = versions / f"{timestamp}-{step}-{staging.name.removeprefix('.staging-')}"
        snapshot.rename(version)
