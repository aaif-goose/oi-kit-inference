#!/usr/bin/env python3
"""Compare registry uploads with the exact archives approved for a release."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from validate_release_packages import publishable_packages, release_order


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def archive_checksum(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def package_tag(name, version):
    prefix = "crate-" if name.startswith("oi-kit-inference") else ""
    return f"{prefix}{name}-v{version}"


def candidates(commit):
    packages = publishable_packages(json.loads(output(
        "cargo", "metadata", "--locked", "--format-version", "1", "--no-deps"
    )))
    tags = set(output("git", "tag", "--list").splitlines())
    versions = {}
    for name in release_order(packages):
        version = packages[name]["version"]
        tag = package_tag(name, version)
        if tag in tags and output("git", "rev-parse", f"{tag}^{{commit}}") != commit:
            continue
        versions[name] = version
    if not versions:
        raise ValueError("no release candidates at this commit")
    return versions


def selection(names):
    return [arg for name in names for arg in ("-p", name)]


def prepare(directory, verify_build):
    if output("git", "status", "--porcelain"):
        raise ValueError("release receipts require a clean checkout")
    commit = output("git", "rev-parse", "HEAD")
    versions = candidates(commit)
    directory.mkdir(parents=True, exist_ok=False)
    flags = [] if verify_build else ["--no-verify"]
    subprocess.run(["cargo", "package", "--locked", *flags, "--target-dir",
                    str(directory), *selection(versions)], check=True)
    records = []
    for name, version in versions.items():
        stem = f"{name}-{version}"
        archive = directory / "package" / f"{stem}.crate"
        if archive.stat().st_size > 10 * 1024 * 1024:
            raise ValueError(f"{archive.name} exceeds the crates.io 10 MiB upload limit")
        with tarfile.open(archive, "r:gz") as tar:
            info = json.load(tar.extractfile(f"{stem}/.cargo_vcs_info.json"))
        if info["git"]["sha1"] != commit or info["git"].get("dirty"):
            raise ValueError(f"{archive.name} has unexpected VCS provenance")
        records.append(dict(name=name, version=version,
                            sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))
    (directory / "receipts.json").write_text(json.dumps({
        "commit": commit, "cargo": output("cargo", "-V"), "verified_build": verify_build,
        "packages": records
    }, indent=2) + "\n")


def open_url(url):
    request = Request(url, headers={"User-Agent": "oi-kit-inference release verification "
                                    "(https://github.com/aaif-goose/oi-kit-inference)"})
    return urlopen(request, timeout=60)


def verify(directory, require_published):
    receipts = json.loads((directory / "receipts.json").read_text())
    if output("git", "rev-parse", "HEAD") != receipts["commit"]:
        raise ValueError("checked-out commit differs from the release receipts")
    pending = []
    for record in receipts["packages"]:
        name, version, expected = record["name"], record["version"], record["sha256"]
        with (directory / "package" / f"{name}-{version}.crate").open("rb") as archive:
            if archive_checksum(archive) != expected:
                raise ValueError(f"{name} {version}: local archive differs from receipt")
        endpoint = f"https://crates.io/api/v1/crates/{name}/{version}"
        try:
            with open_url(endpoint) as response:
                published = json.load(response)["version"]
        except HTTPError as error:
            if error.code == 404 and not require_published:
                pending.append(name)
                print(f"{name} {version}: pending")
                continue
            raise
        if published["checksum"] != expected or published["yanked"]:
            raise ValueError(f"{name} {version}: unexpected registry checksum or yanked version")
        with open_url(f"https://static.crates.io/crates/{name}/{name}-{version}.crate") as remote:
            if archive_checksum(remote) != expected:
                raise ValueError(f"{name} {version}: downloaded archive differs from receipt")
        print(f"{name} {version}: verified {expected}", flush=True)

    return pending


def publish(directory):
    if output("git", "status", "--porcelain"):
        raise ValueError("publication requires a clean checkout")
    receipts = json.loads((directory / "receipts.json").read_text())
    commit = receipts["commit"]
    records = receipts["packages"]
    if {r["name"]: r["version"] for r in records} != candidates(commit):
        raise ValueError("release package versions differ from the checkout")
    if output("cargo", "-V") != receipts["cargo"]:
        raise ValueError("use the Cargo version recorded in the release receipts")
    pending = verify(directory, require_published=False)
    if pending:
        if not receipts.get("verified_build"):
            raise ValueError("publication requires receipts prepared with --verify-build")
        with tempfile.TemporaryDirectory() as target:
            flags = ["--locked", "--no-verify", "--target-dir", target, *selection(pending)]
            subprocess.run(["cargo", "package", *flags], check=True)
            for record in records:
                if record["name"] in pending:
                    archive = Path(target, "package", f"{record['name']}-{record['version']}.crate")
                    with archive.open("rb") as stream:
                        if archive_checksum(stream) != record["sha256"]:
                            raise ValueError(f"{archive.name} differs from the verified build")
            subprocess.run(["cargo", "publish", *flags], check=True)
        verify(directory, require_published=True)

    finish_releases(directory, records, commit)


def finish_releases(directory, records, commit):
    for record in records:
        name, version = record["name"], record["version"]
        tag = package_tag(name, version)
        result = subprocess.run(["gh", "release", "view", tag, "--json", "isDraft"],
                                capture_output=True, text=True)
        if result.returncode == 0:
            if json.loads(result.stdout)["isDraft"]:
                raise ValueError(f"{tag} has a draft release")
            continue

        stem = f"{name}-{version}"
        with tarfile.open(directory / "package" / f"{stem}.crate") as archive:
            info = json.load(archive.extractfile(f"{stem}/.cargo_vcs_info.json"))
        changelog = Path(info["path_in_vcs"]) / "CHANGELOG.md"
        notes = f"[{name} {version} on crates.io](https://crates.io/crates/{name}/{version})"
        if changelog.exists():
            # Release-plz uses linked version headings. Maintainer changelogs
            # also support plain headings such as "## 0.3.0".
            sections = re.split(r"^## +", changelog.read_text(), flags=re.MULTILINE)
            for section in sections[1:]:
                heading, _, body = section.partition("\n")
                if re.match(rf"^\[?{re.escape(version)}(?:\]|\s|$)", heading):
                    notes = f"{body.strip()}\n\n{notes}"
                    break
        subprocess.run(["gh", "release", "create", tag, "--target", commit,
                        "--title", f"{name} {version}", "--notes", notes,
                        "--latest=false"], check=True)

    subprocess.run(["git", "fetch", "origin", "--tags"], check=True)
    for record in records:
        tag = package_tag(record["name"], record["version"])
        if output("git", "rev-parse", f"{tag}^{{commit}}") != commit:
            raise ValueError(f"{tag} points at a different commit")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "check", "confirm", "publish"])
    parser.add_argument("directory", type=Path, help="release receipt directory outside checkout")
    parser.add_argument("--verify-build", action="store_true",
                        help="build the packaged crates while preparing receipts")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory.resolve(), args.verify_build)
    elif args.action == "publish":
        publish(args.directory.resolve())
    else:
        verify(args.directory, require_published=args.action == "confirm")
