# SPDX-FileCopyrightText: 2026 Baptiste Legouix
# SPDX-License-Identifier: AGPL-3.0-or-later
# // AI-GENERATED

"""Collect bounded, read-only evidence for a GitHub Actions commit review."""

import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

MIB = 1024 * 1024
ARCHIVE_LIMIT = 32 * MIB
FILE_LIMIT = 384 * 1024
TOTAL_LIMIT = 48 * MIB
TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".log",
    ".md",
    ".tsv",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}


def list_items(endpoint, field, properties):
    """Return one JSON object per item across all GitHub API pages."""
    separator = "&" if "?" in endpoint else "?"
    result = subprocess.run(
        [
            "gh",
            "api",
            f"{endpoint}{separator}per_page=100",
            "--paginate",
            "--jq",
            f".{field}[] | {{{', '.join(properties)}}}",
        ],
        capture_output=True,
        check=True,
        text=True,
        timeout=90,
    )
    return [json.loads(line) for line in result.stdout.splitlines()]


def download_archive(endpoint):
    with subprocess.Popen(
        ["timeout", "90s", "gh", "api", endpoint],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        data = process.stdout.read(ARCHIVE_LIMIT + 1)
        if len(data) > ARCHIVE_LIMIT:
            process.terminate()
            raise ValueError("archive exceeded the download size limit")
        if process.wait():
            raise ValueError(f"archive download failed (exit {process.returncode})")
    return zipfile.ZipFile(io.BytesIO(data))


def excerpt(archive, entry, limit):
    marker = b"\n\n[Middle omitted by CI evidence collector]\n\n"
    with archive.open(entry) as stream:
        if (
            entry.file_size <= limit
            or entry.file_size > ARCHIVE_LIMIT
            or limit <= len(marker)
        ):
            return stream.read(limit)
        half = (limit - len(marker)) // 2
        start = stream.read(half)
        stream.seek(entry.file_size - half)
        return start + marker + stream.read(half)


class Evidence:
    def __init__(self, directory):
        self.directory = directory
        self.remaining = TOTAL_LIMIT

    def collect(self, endpoint, folder):
        if self.remaining <= 0:
            return {"status": "evidence size budget exhausted"}
        files = []
        status = "collected"
        try:
            with download_archive(endpoint) as archive:
                for index, entry in enumerate(archive.infolist(), start=1):
                    suffix = PurePosixPath(entry.filename).suffix.lower()
                    if entry.is_dir() or suffix not in TEXT_SUFFIXES:
                        continue
                    if self.remaining <= 0:
                        status = "partially collected: evidence size budget exhausted"
                        break
                    limit = min(FILE_LIMIT, self.remaining)
                    content = excerpt(archive, entry, limit)
                    # Use generated names so archive entries cannot escape the evidence directory.
                    path = Path(folder, f"{index:04d}{suffix}")
                    destination = self.directory / path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(content)
                    self.remaining -= len(content)
                    files.append(
                        {
                            "archive_name": entry.filename,
                            "file": path.as_posix(),
                            "original_bytes": entry.file_size,
                            "truncated": entry.file_size > limit,
                        }
                    )
        except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as error:
            status = str(error)
        if status == "collected" and not files:
            status = "archive contained no supported text files"
        return {"status": status, "files": files}


def read_run(actions, run, evidence):
    endpoint = f"{actions}/runs/{run['id']}"
    attempt = run["run_attempt"]
    attempt_endpoint = f"{endpoint}/attempts/{attempt}"
    folder = f"run-{run['id']}-attempt-{attempt}"
    try:
        run["jobs"] = list_items(
            f"{attempt_endpoint}/jobs",
            "jobs",
            ("id", "name", "status", "conclusion", "html_url", "steps"),
        )
    except (subprocess.SubprocessError, ValueError) as error:
        run["jobs_unavailable"] = str(error)
    if run["status"] == "completed":
        run["logs"] = evidence.collect(f"{attempt_endpoint}/logs", f"{folder}/logs")
    else:
        run["logs"] = {"status": "run has not completed"}

    try:
        artifacts = list_items(
            f"{endpoint}/artifacts",
            "artifacts",
            ("id", "name", "size_in_bytes", "expired"),
        )
    except (subprocess.SubprocessError, ValueError) as error:
        run["artifacts_unavailable"] = str(error)
        return
    run["artifacts"] = artifacts
    for artifact in artifacts:
        if artifact["expired"]:
            artifact["evidence"] = {"status": "expired"}
        elif artifact["size_in_bytes"] > ARCHIVE_LIMIT:
            artifact["evidence"] = {
                "status": "archive exceeded the download size limit"
            }
        else:
            artifact_endpoint = f"{actions}/artifacts/{artifact['id']}/zip"
            artifact["evidence"] = evidence.collect(
                artifact_endpoint, f"{folder}/artifact-{artifact['id']}"
            )


def main():
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    sha = os.environ["GITHUB_SHA"]
    actions = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions"
    review_run_id = int(os.environ["GITHUB_RUN_ID"])
    runs = list_items(
        f"{actions}/runs?head_sha={sha}",
        "workflow_runs",
        (
            "id",
            "name",
            "path",
            "event",
            "head_sha",
            "run_attempt",
            "status",
            "conclusion",
            "html_url",
        ),
    )
    runs = [
        run
        for run in runs
        if run["id"] != review_run_id
        and run["path"] != ".github/workflows/ai_ci_review.yml"
    ]
    evidence = Evidence(directory)
    for run in runs:
        read_run(actions, run, evidence)
    manifest = {
        "commit_sha": sha,
        "archive_limit_bytes": ARCHIVE_LIMIT,
        "file_limit_bytes": FILE_LIMIT,
        "evidence_budget_bytes": TOTAL_LIMIT,
        "runs": runs,
    }
    (directory / "index.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Indexed {len(runs)} CI runs for {sha}.")


if __name__ == "__main__":
    main()
