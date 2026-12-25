"""Pinned, image-free toolchain acquisition for formal RSIBench runs.

Artifacts are resolved from official upstream URLs, local ``--assets-dir``
bundles, or environment overrides, verified by SHA-256 (or pinned Git commit),
cached content-addressed, and extracted safely.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import posixpath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .concurrency import _try_lock_fd, _unlock_and_close_fd


DEFAULT_LOCK_PATH = Path(__file__).resolve().parent / "runtime" / "toolchain.lock.json"
LOCK_RELATIVE = Path("rsibench/runtime/toolchain.lock.json")
LEGACY_LOCK_RELATIVE = Path("runtime/toolchain.lock.json")
DEFAULT_CACHE = Path.home() / ".cache" / "rsibench" / "toolchains-v1"

AGENT_COMPONENTS: dict[str, tuple[str, ...]] = {
    "pi": ("node", "pi_source", "pi_npm_cache", "pi_model_data"),
    "claude-code": ("claude_code",),
    "codex": ("codex", "node"),
}


class ToolchainError(RuntimeError):
    """A pinned artifact could not be acquired or verified."""


def resolve_lock_path(
    repo_root: Path | str | None = None,
    *,
    lock_path: Path | str | None = None,
) -> Path:
    if lock_path is not None:
        return Path(lock_path)
    if repo_root is None:
        return DEFAULT_LOCK_PATH
    root = Path(repo_root)
    primary = root / LOCK_RELATIVE
    if primary.is_file():
        return primary
    legacy = root / LEGACY_LOCK_RELATIVE
    if legacy.is_file():
        return legacy
    return primary


def load_lock(
    repo_root: Path | str | None = None,
    *,
    lock_path: Path | str | None = None,
    verify_platform: bool = False,
) -> dict[str, Any]:
    path = resolve_lock_path(repo_root, lock_path=lock_path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ToolchainError(f"cannot read toolchain lock {path}: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ToolchainError(f"unsupported toolchain lock schema: {path}")
    target_platform = value.get("platform")
    if target_platform not in {"linux-x86_64", "any"}:
        raise ToolchainError(f"unsupported toolchain platform: {target_platform!r}")
    if verify_platform and target_platform == "linux-x86_64":
        if platform.system() != "Linux" or platform.machine() not in {"x86_64", "amd64"}:
            raise ToolchainError(
                f"locked toolchain requires linux-x86_64, got "
                f"{platform.system()}-{platform.machine()}"
            )
    components = value.get("components")
    if not isinstance(components, dict):
        raise ToolchainError(f"invalid toolchain components map in {path}")
    return value


def lock_digest(
    repo_root: Path | str | None = None,
    *,
    lock_path: Path | str | None = None,
) -> str:
    return _sha256(resolve_lock_path(repo_root, lock_path=lock_path))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_root(explicit: str | Path | None = None) -> Path:
    value = (
        explicit
        or os.environ.get("RSIBENCH_TOOLCHAIN_CACHE")
        or os.environ.get("RSIBENCH_TOOLCHAIN_CACHE_ROOT")
    )
    return Path(value).expanduser().resolve() if value else DEFAULT_CACHE


def _assets_root(explicit: str | Path | None = None) -> Path | None:
    value = explicit or os.environ.get("RSIBENCH_TOOLCHAIN_ASSETS")
    if not value:
        return None
    return Path(value).expanduser().resolve()


@contextlib.contextmanager
def _component_lock(cache: Path, name: str) -> Iterator[None]:
    locks = cache / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    lock_file = locks / f"{name}.lock"
    fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        while not _try_lock_fd(fd):
            time.sleep(0.02)
        yield
    finally:
        _unlock_and_close_fd(fd)


def _override(name: str) -> Path | None:
    """Resolve a local artifact override before attempting any network fetch."""
    normalized = name.upper().replace("-", "_")
    keys = [f"RSIBENCH_TOOLCHAIN_{normalized}"]
    aliases = {
        "node": (
            "RSIBENCH_TOOLCHAIN_NODE_ARTIFACT",
            "RSIBENCH_PI_SOURCE_NODE_ARCHIVE",
        ),
        "pi_source": (
            "RSIBENCH_TOOLCHAIN_PI_SOURCE_ARTIFACT",
            "RSIBENCH_PI_SOURCE_BUNDLE",
        ),
        "pi_npm_cache": (
            "RSIBENCH_TOOLCHAIN_PI_NPM_CACHE_ARTIFACT",
            "RSIBENCH_PI_NPM_CACHE_ARTIFACT",
        ),
        "pi_model_data": (
            "RSIBENCH_TOOLCHAIN_PI_MODEL_DATA_ARTIFACT",
            "RSIBENCH_PI_MODEL_DATA_ARTIFACT",
        ),
        "claude_code": ("RSIBENCH_CLAUDE_CODE_ARTIFACT",),
        "codex": ("RSIBENCH_CODEX_ARTIFACT",),
    }
    keys.extend(aliases.get(name, ()))
    for key in keys:
        value = os.environ.get(key, "").strip()
        if value:
            return Path(value).expanduser().resolve()
    return None


def _sidecar_sha256(asset_path: Path, assets_dir: Path) -> str | None:
    sidecar = asset_path.with_name(asset_path.name + ".sha256")
    if sidecar.is_file():
        token = sidecar.read_text(encoding="utf-8").strip().split()[0]
        if token:
            return token.lower()
    sums = assets_dir / "SHA256SUMS"
    if sums.is_file():
        for line in sums.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and Path(parts[-1].lstrip("*")).name == asset_path.name:
                return parts[0].lower()
    return None


def _find_asset_in_dir(
    name: str,
    spec: dict[str, Any],
    assets_dir: Path,
) -> Path | None:
    if not assets_dir.is_dir():
        return None
    candidates: list[str] = []
    asset_name = str(spec.get("asset_name") or "").strip()
    if asset_name:
        candidates.append(asset_name)
    url = str(spec.get("url") or "").strip()
    if url:
        parsed_name = PurePosixPath(urllib.parse.urlparse(url).path).name
        if parsed_name and parsed_name not in candidates:
            candidates.append(parsed_name)
    for suffix in (
        ".tar.xz",
        ".tar.gz",
        ".tgz",
        ".tar.bz2",
        ".tar",
        ".git.bundle",
        ".bundle",
        "",
    ):
        candidate = f"{name}{suffix}"
        if candidate not in candidates:
            candidates.append(candidate)
    executable = str(spec.get("executable") or "").strip()
    if executable:
        exe_name = Path(executable).name
        if exe_name and exe_name not in candidates:
            candidates.append(exe_name)
    for filename in candidates:
        path = assets_dir / filename
        if path.is_file():
            return path
    return None


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward Authorization headers across host boundaries."""

    def redirect_request(self, request, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(request, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        old_host = urllib.parse.urlparse(request.full_url).hostname
        new_host = urllib.parse.urlparse(newurl).hostname
        if old_host != new_host:
            redirected.headers.pop("Authorization", None)
            redirected.unredirected_hdrs.pop("Authorization", None)
        return redirected


def _store_verified_local(
    name: str,
    source: Path,
    expected_sha256: str | None,
    cache: Path,
) -> Path:
    if not source.is_file():
        raise ToolchainError(f"local artifact for {name} is not a file: {source}")
    actual = _sha256(source)
    if expected_sha256 and actual != expected_sha256.lower():
        raise ToolchainError(
            f"{name} SHA256 mismatch: expected {expected_sha256}, got {actual} ({source})"
        )
    digest = (expected_sha256 or actual).lower()
    destination = cache / "objects" / digest[:2] / digest
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or _sha256(destination) != digest:
        temp = destination.with_name(destination.name + f".tmp-{os.getpid()}")
        try:
            shutil.copyfile(source, temp)
            os.replace(temp, destination)
        finally:
            temp.unlink(missing_ok=True)
    return destination


def _download(
    name: str,
    spec: dict[str, Any],
    cache: Path,
    offline: bool,
    *,
    assets_dir: Path | None = None,
) -> Path | None:
    expected = str(spec.get("sha256") or "").strip().lower() or None
    override = _override(name)
    if override is not None:
        return _store_verified_local(name, override, expected, cache)

    if assets_dir is not None:
        asset = _find_asset_in_dir(name, spec, assets_dir)
        if asset is not None:
            effective_expected = expected or _sidecar_sha256(asset, assets_dir)
            return _store_verified_local(name, asset, effective_expected, cache)

    if expected is not None:
        destination = cache / "objects" / expected[:2] / expected
        destination.parent.mkdir(parents=True, exist_ok=True)
        candidates = [destination, *sorted(destination.parent.glob(f"{expected}.*"))]
        for candidate in candidates:
            if not candidate.is_file() or ".tmp-" in candidate.name:
                continue
            if _sha256(candidate) == expected:
                return candidate
            raise ToolchainError(
                f"cached object for {name} failed SHA256 verification: {candidate}"
            )
    else:
        install_dir = cache / "installs" / name / str(spec["version"])
        installed_manifest = _verify_installed_manifest(name, spec, install_dir)
        if installed_manifest is not None and installed_manifest.get("sha256"):
            recorded = str(installed_manifest["sha256"]).lower()
            cached_obj = cache / "objects" / recorded[:2] / recorded
            if cached_obj.is_file():
                if _sha256(cached_obj) == recorded:
                    return cached_obj
                raise ToolchainError(
                    f"cached object for {name} failed SHA256 verification: {cached_obj}"
                )
        if installed_manifest is not None and installed_manifest.get("online_built"):
            return None

    kind = str(spec.get("kind") or "")
    if kind == "git_repo":
        # Checked out directly from spec['url'] at spec['commit'] when online,
        # or reused from verified local install when offline.
        return None
    if not offline and name in {"pi_npm_cache", "pi_model_data"} and expected is None:
        # Built directly from the checked-out pi_source and pinned npm when
        # no pre-packaged release archive is supplied via --assets-dir.
        return None

    if offline:
        raise ToolchainError(
            f"offline cache has no verified object for {name}: "
            f"supply via --assets-dir or RSIBENCH_TOOLCHAIN_{name.upper()}"
        )

    url = str(spec.get("url") or "").strip()
    if not url or kind == "npm_cache" or (
        urllib.parse.urlparse(url).hostname == "github.com"
        and "/releases/download/" not in url
        and "/archive/" not in url
    ):
        raise ToolchainError(
            f"{name} ({kind}) has no direct downloadable archive URL; "
            f"supply an archive via --assets-dir or RSIBENCH_TOOLCHAIN_{name.upper()}"
        )
    if expected is None:
        raise ToolchainError(
            f"{name} cannot be downloaded without a pinned sha256 in toolchain lock"
        )

    destination = cache / "objects" / expected[:2] / expected
    destination.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "rsibench-toolchain/1"}
    request = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_SafeRedirect())
    last_error: BaseException | None = None
    for attempt in range(1, 4):
        temp = destination.with_name(destination.name + f".tmp-{os.getpid()}")
        try:
            with opener.open(request, timeout=60) as response, temp.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            actual = _sha256(temp)
            if actual != expected:
                raise ToolchainError(
                    f"{name} SHA256 mismatch: expected {expected}, got {actual}"
                )
            os.replace(temp, destination)
            return destination
        except (OSError, urllib.error.URLError, ToolchainError) as exc:
            last_error = exc
            temp.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep(attempt)
    raise ToolchainError(f"failed to download {name}: {last_error}")


def _validate_archive_raw_path(raw: str, label: str) -> list[str]:
    if not raw or "\\" in raw or "\0" in raw:
        raise ToolchainError(f"unsafe {label}: {raw!r}")
    if raw.startswith(("/", "\\")) or PurePosixPath(raw).is_absolute():
        raise ToolchainError(f"unsafe {label}: {raw!r}")
    if PureWindowsPath(raw).drive:
        raise ToolchainError(f"unsafe {label}: {raw!r}")
    posix_parts = PurePosixPath(raw).parts
    if ".." in posix_parts:
        raise ToolchainError(f"unsafe {label}: {raw!r}")
    return [part for part in posix_parts if part not in {"", "."}]


def _safe_members(
    archive: tarfile.TarFile, strip: int
) -> list[tuple[tarfile.TarInfo, Path]]:
    result: list[tuple[tarfile.TarInfo, Path]] = []
    for member in archive.getmembers():
        if member.isdev() or member.isfifo():
            raise ToolchainError(f"unsafe archive special file: {member.name}")
        raw_parts = _validate_archive_raw_path(member.name, "archive member")
        parts = raw_parts[strip:]
        if not parts:
            continue
        relative = Path(*parts)
        if relative.is_absolute() or ".." in relative.parts:
            raise ToolchainError(f"unsafe archive member: {member.name}")
        if member.issym():
            linkname = member.linkname
            if (
                not linkname
                or "\\" in linkname
                or "\0" in linkname
                or linkname.startswith(("/", "\\"))
                or PurePosixPath(linkname).is_absolute()
                or PureWindowsPath(linkname).drive
            ):
                raise ToolchainError(
                    f"unsafe archive link: {member.name} -> {member.linkname}"
                )
            parent_posix = relative.parent.as_posix()
            normalized = posixpath.normpath(posixpath.join(parent_posix, linkname))
            if (
                normalized.startswith("/")
                or normalized == ".."
                or normalized.startswith("../")
            ):
                raise ToolchainError(
                    f"unsafe archive link: {member.name} -> {member.linkname}"
                )
        if member.islnk():
            link_raw_parts = _validate_archive_raw_path(
                member.linkname, "archive hardlink"
            )
            link_parts = link_raw_parts[strip:]
            if not link_parts or ".." in link_parts:
                raise ToolchainError(
                    f"unsafe archive hardlink: {member.name} -> {member.linkname}"
                )
        result.append((member, relative))
    return result


def _extract_tar(artifact: Path, destination: Path, spec: dict[str, Any]) -> None:
    strip = int(spec.get("strip_components", 0))
    with tarfile.open(artifact, "r:*") as archive:
        members = _safe_members(archive, strip)
        for member, relative in members:
            target = destination / relative
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if member.issym() or member.islnk():
                continue
            if not member.isfile():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            if source is None:
                raise ToolchainError(f"cannot extract archive member: {member.name}")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            os.chmod(target, member.mode & 0o777)
        for member, relative in members:
            target = destination / relative
            if member.issym():
                target.parent.mkdir(parents=True, exist_ok=True)
                if os.name == "nt":
                    resolved_rel = posixpath.normpath(
                        posixpath.join(relative.parent.as_posix(), member.linkname)
                    )
                    target_is_dir = (destination / Path(*resolved_rel.split("/"))).is_dir()
                    os.symlink(
                        member.linkname.replace("/", os.sep),
                        target,
                        target_is_directory=target_is_dir,
                    )
                else:
                    os.symlink(member.linkname, target)
            elif member.islnk():
                link_parts = _validate_archive_raw_path(
                    member.linkname, "archive hardlink"
                )[strip:]
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(destination / Path(*link_parts), target)


def _git_checkout_verified(source_url: str, target_dir: Path, commit: str, name: str) -> None:
    completed = subprocess.run(
        ["git", "clone", "--no-checkout", source_url, str(target_dir)],
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode:
        raise ToolchainError(
            f"git clone failed for {name}: {completed.stderr.strip()}"
        )
    checkout = subprocess.run(
        ["git", "-C", str(target_dir), "checkout", "--detach", commit],
        text=True,
        capture_output=True,
        check=False,
    )
    if checkout.returncode:
        raise ToolchainError(
            f"git checkout failed for {name}@{commit}: {checkout.stderr.strip()}"
        )
    head = subprocess.check_output(
        ["git", "-C", str(target_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != commit:
        raise ToolchainError(f"{name} commit mismatch: expected {commit}, got {head}")


def _verify_installed_manifest(
    name: str,
    spec: dict[str, Any],
    destination: Path,
) -> dict[str, Any] | None:
    manifest = destination / ".rsibench-toolchain.json"
    if not manifest.is_file():
        return None
    try:
        current = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if current.get("name") != name or current.get("version") != spec.get("version"):
        return None
    expected_sha = str(spec.get("sha256") or "").strip().lower() or None
    if expected_sha and current.get("sha256") != expected_sha:
        return None
    if spec.get("commit") and current.get("commit") != spec.get("commit"):
        return None
    return current


def _resolve_pi_source_dir(cache: Path, version: str) -> Path:
    candidate = cache / "installs" / "pi_source" / version / "source"
    if candidate.is_dir():
        return candidate
    installs = cache / "installs" / "pi_source"
    if installs.is_dir():
        for entry in sorted(installs.iterdir(), reverse=True):
            src = entry / "source"
            if src.is_dir():
                return src
    raise ToolchainError(
        "pi_source must be installed before building Pi assets online"
    )


def _resolve_npm_for_cache(cache: Path) -> tuple[str, dict[str, str]]:
    env = os.environ.copy()
    node_root = cache / "installs" / "node"
    if node_root.is_dir():
        for entry in sorted(node_root.iterdir(), reverse=True):
            for candidate_name in ("npm", "npm.cmd"):
                candidate = entry / "bin" / candidate_name
                if candidate.is_file():
                    env["PATH"] = str(candidate.parent) + os.pathsep + env.get("PATH", "")
                    return str(candidate), env
    host_npm = shutil.which("npm")
    if host_npm:
        return host_npm, env
    raise ToolchainError(
        "npm executable not found to build pi_npm_cache online; "
        "install node/npm or supply --assets-dir"
    )


def _build_pi_npm_cache_online(cache: Path, version: str, target_dir: Path) -> None:
    pi_source = _resolve_pi_source_dir(cache, version)
    npm_exe, env = _resolve_npm_for_cache(cache)
    with tempfile.TemporaryDirectory(prefix="rsibench-pi-npm-build-") as scratch:
        work = Path(scratch) / "source"
        shutil.copytree(
            pi_source,
            work,
            ignore=shutil.ignore_patterns(".git", "node_modules"),
        )
        subcmd = "ci" if (work / "package-lock.json").is_file() else "install"
        completed = subprocess.run(
            [
                npm_exe,
                subcmd,
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                "--cache",
                str(target_dir),
            ],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()[-2000:]
            raise ToolchainError(
                f"online pi_npm_cache build failed (npm {subcmd} rc={completed.returncode}): {detail}"
            )


def _build_pi_model_data_online(cache: Path, version: str, target_dir: Path) -> None:
    pi_source = _resolve_pi_source_dir(cache, version)
    rel = Path("packages/ai/src/providers/data")
    src_data = pi_source / rel
    dst_data = target_dir / rel
    if src_data.is_dir():
        dst_data.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_data, dst_data)
    else:
        dst_data.mkdir(parents=True, exist_ok=True)


def _install_component(
    name: str,
    spec: dict[str, Any],
    artifact: Path | None,
    cache: Path,
    *,
    offline: bool,
) -> Path:
    destination = cache / "installs" / name / str(spec["version"])
    current = _verify_installed_manifest(name, spec, destination)
    if current is not None:
        if artifact is not None:
            artifact_sha = _sha256(artifact)
            if current.get("sha256") and current["sha256"] == artifact_sha:
                marker = destination / "artifact-path.txt"
                if not marker.is_file():
                    marker.write_text(str(artifact) + "\n", encoding="utf-8")
                return destination
        elif str(spec.get("kind") or "") == "git_repo" and (destination / "source").is_dir():
            return destination
        elif current.get("online_built") and destination.is_dir():
            return destination

    kind = str(spec["kind"])
    online_pi_fallback = (
        artifact is None and not offline and name in {"pi_npm_cache", "pi_model_data"}
    )
    if artifact is None and kind != "git_repo" and not online_pi_fallback:
        raise ToolchainError(f"missing artifact for {name} ({kind})")
    if artifact is None and kind == "git_repo" and offline:
        raise ToolchainError(
            f"offline cache has no verified git_repo install for {name}; "
            f"supply a bundle or tarball via --assets-dir"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=destination.parent))
    try:
        artifact_sha = _sha256(artifact) if artifact is not None else None
        online_built = False
        if online_pi_fallback:
            if name == "pi_npm_cache":
                _build_pi_npm_cache_online(cache, str(spec["version"]), temp)
            else:
                _build_pi_model_data_online(cache, str(spec["version"]), temp)
            online_built = True
        elif kind == "executable":
            assert artifact is not None
            target = temp / str(spec["executable"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(artifact, target)
            target.chmod(0o755)
        elif kind in {"tar", "npm_cache"}:
            assert artifact is not None
            _extract_tar(artifact, temp, spec)
            source_executable = spec.get("source_executable")
            executable = spec.get("executable")
            if source_executable and executable:
                source = temp / str(source_executable)
                target = temp / str(executable)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, target)
                target.chmod(0o755)
        elif kind == "git_bundle":
            assert artifact is not None
            _git_checkout_verified(
                str(artifact), temp / "source", str(spec["commit"]), name
            )
        elif kind == "git_repo":
            if artifact is not None:
                if tarfile.is_tarfile(artifact):
                    _extract_tar(artifact, temp / "source", spec)
                else:
                    _git_checkout_verified(
                        str(artifact), temp / "source", str(spec["commit"]), name
                    )
            else:
                _git_checkout_verified(
                    str(spec["url"]), temp / "source", str(spec["commit"]), name
                )
        else:
            raise ToolchainError(f"unsupported artifact kind for {name}: {kind}")

        manifest_value: dict[str, Any] = {
            "name": name,
            "version": spec["version"],
            "source_url": spec.get("url"),
        }
        if online_built:
            manifest_value["online_built"] = True
        if artifact_sha is not None:
            manifest_value["sha256"] = artifact_sha
        elif spec.get("sha256"):
            manifest_value["sha256"] = str(spec["sha256"]).lower()
        if spec.get("commit"):
            manifest_value["commit"] = str(spec["commit"])

        (temp / ".rsibench-toolchain.json").write_text(
            json.dumps(manifest_value, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if artifact is not None:
            (temp / "artifact-path.txt").write_text(
                str(artifact) + "\n", encoding="utf-8"
            )
        if destination.exists():
            stale = destination.with_name(destination.name + f".stale-{os.getpid()}")
            os.replace(destination, stale)
            os.replace(temp, destination)
            shutil.rmtree(stale)
        else:
            os.replace(temp, destination)
        return destination
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def ensure_component(
    repo_root: Path | str | None,
    name: str,
    *,
    cache_root: str | Path | None = None,
    offline: bool = False,
    assets_dir: str | Path | None = None,
    lock_path: Path | str | None = None,
) -> Path:
    lock = load_lock(repo_root, lock_path=lock_path)
    components = lock["components"]
    if name not in components:
        raise ToolchainError(f"unknown locked component: {name}")
    cache = _cache_root(cache_root)
    assets = _assets_root(assets_dir)
    with _component_lock(cache, name):
        artifact = _download(
            name, components[name], cache, offline, assets_dir=assets
        )
        return _install_component(
            name, components[name], artifact, cache, offline=offline
        )


def _version_tuple(raw: str) -> tuple[int, ...]:
    parts = []
    for piece in raw.strip().split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _satisfies_python_requires(version_info: tuple[int, int, int], spec: str) -> bool:
    for clause in [c.strip() for c in spec.split(",") if c.strip()]:
        for op in (">=", "<=", "==", "!=", ">", "<"):
            if clause.startswith(op):
                target = _version_tuple(clause[len(op) :])
                cur = version_info[: len(target)]
                if op == ">=" and not (cur >= target):
                    return False
                if op == "<=" and not (cur <= target):
                    return False
                if op == "==" and not (cur == target):
                    return False
                if op == "!=" and not (cur != target):
                    return False
                if op == ">" and not (cur > target):
                    return False
                if op == "<" and not (cur < target):
                    return False
                break
    return True


def controller_python_compatible(
    repo_root: Path | str | None,
    executable: str | Path,
    *,
    lock: dict[str, Any] | None = None,
    lock_path: Path | str | None = None,
) -> bool:
    """Return whether an interpreter satisfies the locked controller spec."""
    candidate = Path(executable).expanduser()
    if not candidate.is_file() or not os.access(candidate, os.X_OK):
        return False
    loaded = lock or load_lock(repo_root, lock_path=lock_path)
    controller = loaded.get("controller") or {}
    if not controller:
        return True
    try:
        if candidate.resolve() == Path(sys.executable).resolve():
            ver = sys.version_info[:3]
            if controller.get("python_requires") and not _satisfies_python_requires(
                ver, str(controller["python_requires"])
            ):
                return False
            for pkg in ("e2b", "sforge"):
                if controller.get(pkg) and metadata.version(pkg) != str(controller[pkg]):
                    return False
            return True
    except (OSError, metadata.PackageNotFoundError):
        return False

    probe = """
import importlib.metadata as metadata, json, sys
expected = json.loads(sys.argv[1])
print(json.dumps({"ver": list(sys.version_info[:3])}))
for pkg in ("e2b", "sforge"):
    if expected.get(pkg) and metadata.version(pkg) != str(expected[pkg]):
        raise SystemExit(11)
"""
    completed = subprocess.run(
        [str(candidate), "-c", probe, json.dumps(controller)],
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        return False
    try:
        info = json.loads(completed.stdout.strip().splitlines()[-1])
        ver = tuple(int(x) for x in info["ver"])
    except (ValueError, KeyError, IndexError):
        return False
    req = controller.get("python_requires")
    return not req or _satisfies_python_requires(ver, str(req))


def ensure_controller(
    repo_root: Path | str | None,
    *,
    cache_root: str | Path | None = None,
    offline: bool = False,
    preferred_python: str | Path | None = None,
    assets_dir: str | Path | None = None,
    lock_path: Path | str | None = None,
) -> Path:
    """Use a compatible controller interpreter or provision one via uv."""
    resolved_root = Path(repo_root).resolve() if repo_root is not None else None
    lock = load_lock(resolved_root, lock_path=lock_path)
    preferred = Path(preferred_python or sys.executable).expanduser().absolute()
    if controller_python_compatible(resolved_root, preferred, lock=lock):
        return preferred
    if resolved_root is None or not (resolved_root / "uv.lock").is_file():
        raise ToolchainError(
            f"controller python {preferred} is incompatible with {lock.get('controller')} "
            f"and no uv.lock is present to provision a fallback"
        )
    cache = _cache_root(cache_root)
    uv_root = ensure_component(
        resolved_root,
        "uv",
        cache_root=cache,
        offline=offline,
        assets_dir=assets_dir,
        lock_path=lock_path,
    )
    uv = uv_root / str(lock["components"]["uv"]["executable"])
    identity = hashlib.sha256()
    for path in (
        resolve_lock_path(resolved_root, lock_path=lock_path),
        resolved_root / "uv.lock",
        resolved_root / "pyproject.toml",
    ):
        identity.update(path.read_bytes())
    runtime = cache / "controllers" / identity.hexdigest()[:16]
    python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if controller_python_compatible(resolved_root, python, lock=lock):
        return python
    with _component_lock(cache, "controller"):
        if controller_python_compatible(resolved_root, python, lock=lock):
            return python
        runtime.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["UV_PYTHON_INSTALL_DIR"] = str(cache / "python")
        env["UV_CACHE_DIR"] = str(cache / "uv-cache")
        offline_args = ["--offline"] if offline else []
        fallback_python = str(lock["controller"]["fallback_python"])
        subprocess.run(
            [str(uv), "python", "install", "--no-bin", *offline_args, fallback_python],
            env=env,
            check=True,
        )
        env["UV_PROJECT_ENVIRONMENT"] = str(runtime)
        subprocess.run(
            [
                str(uv),
                "sync",
                "--frozen",
                "--no-dev",
                *offline_args,
                "--python",
                fallback_python,
            ],
            cwd=resolved_root,
            env=env,
            check=True,
        )
        if not controller_python_compatible(resolved_root, python, lock=lock):
            raise ToolchainError(
                f"uv created an unqualified controller environment: {python}"
            )
    return python


def _component_paths(name: str, spec: dict[str, Any], installed: Path) -> dict[str, str]:
    paths: dict[str, str] = {name: str(installed)}
    if name == "pi_source":
        paths["pi_source_root"] = str(installed / "source")
    if name == "pi_npm_cache":
        paths["pi_npm_cache_root"] = str(installed)
    if name == "pi_model_data":
        paths["pi_model_data_root"] = str(installed)
    if spec.get("executable"):
        executable = installed / str(spec["executable"])
        if not executable.is_file():
            raise ToolchainError(
                f"{name} executable is missing: {executable}"
            )
        paths[f"{name}_executable"] = str(executable)
    companions = spec.get("companion_executables") or {}
    if not isinstance(companions, dict):
        raise ToolchainError(f"{name} companion_executables must be an object")
    for companion_name, relative in companions.items():
        executable = installed / str(relative)
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise ToolchainError(
                f"{name} companion executable is missing or not executable: "
                f"{companion_name}={executable}"
            )
        paths[f"{name}_{companion_name}_executable"] = str(executable)
    artifact_marker = installed / "artifact-path.txt"
    if artifact_marker.is_file():
        paths[f"{name}_artifact"] = artifact_marker.read_text(encoding="utf-8").strip()
    return paths


def ensure_for_agent(
    repo_root: Path | str | None,
    agent: str,
    *,
    cache_root: str | Path | None = None,
    offline: bool = False,
    include_controller: bool = True,
    preferred_python: str | Path | None = None,
    assets_dir: str | Path | None = None,
    lock_path: Path | str | None = None,
) -> dict[str, str]:
    if agent not in AGENT_COMPONENTS:
        raise ToolchainError(f"unsupported agent: {agent}")
    lock = load_lock(repo_root, lock_path=lock_path)
    result: dict[str, str] = {
        "toolchain_lock_sha256": lock_digest(repo_root, lock_path=lock_path)
    }
    if include_controller and lock.get("controller"):
        result["python"] = str(
            ensure_controller(
                repo_root,
                cache_root=cache_root,
                offline=offline,
                preferred_python=preferred_python,
                assets_dir=assets_dir,
                lock_path=lock_path,
            )
        )
    for name in AGENT_COMPONENTS[agent]:
        installed = ensure_component(
            repo_root,
            name,
            cache_root=cache_root,
            offline=offline,
            assets_dir=assets_dir,
            lock_path=lock_path,
        )
        result.update(_component_paths(name, lock["components"][name], installed))
    return result


def verify_offline(
    repo_root: Path | str | None = None,
    agent: str | None = None,
    *,
    components: Iterable[str] | None = None,
    cache_root: str | Path | None = None,
    assets_dir: str | Path | None = None,
    include_controller: bool = False,
    preferred_python: str | Path | None = None,
    lock_path: Path | str | None = None,
) -> dict[str, str]:
    """Verify pinned toolchain components offline against lock checksums."""
    lock = load_lock(repo_root, lock_path=lock_path)
    result: dict[str, str] = {
        "toolchain_lock_sha256": lock_digest(repo_root, lock_path=lock_path)
    }
    if components is not None:
        target_components = list(components)
    elif agent is not None:
        if agent not in AGENT_COMPONENTS:
            raise ToolchainError(f"unsupported agent: {agent}")
        target_components = list(AGENT_COMPONENTS[agent])
    else:
        target_components = list(lock["components"].keys())

    if include_controller and lock.get("controller"):
        result["python"] = str(
            ensure_controller(
                repo_root,
                cache_root=cache_root,
                offline=True,
                preferred_python=preferred_python,
                assets_dir=assets_dir,
                lock_path=lock_path,
            )
        )

    for name in target_components:
        spec = lock["components"].get(name)
        if spec is None:
            raise ToolchainError(f"unknown locked component: {name}")
        installed = ensure_component(
            repo_root,
            name,
            cache_root=cache_root,
            offline=True,
            assets_dir=assets_dir,
            lock_path=lock_path,
        )
        manifest = _verify_installed_manifest(name, spec, installed)
        if manifest is None:
            raise ToolchainError(
                f"installed component {name} failed manifest verification: {installed}"
            )
        marker = installed / "artifact-path.txt"
        if marker.is_file():
            artifact_path = Path(marker.read_text(encoding="utf-8").strip())
            if not artifact_path.is_file():
                raise ToolchainError(
                    f"cached artifact missing for {name}: {artifact_path}"
                )
            expected_sha = manifest.get("sha256") or spec.get("sha256")
            if expected_sha and _sha256(artifact_path) != str(expected_sha).lower():
                raise ToolchainError(
                    f"cached artifact SHA256 mismatch for {name}: {artifact_path}"
                )
        result.update(_component_paths(name, spec, installed))

    for key, value in result.items():
        if key.endswith("sha256"):
            continue
        if not Path(value).exists():
            raise ToolchainError(f"verified path disappeared: {key}={value}")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "ensure", "verify"))
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--agent", choices=sorted(AGENT_COMPONENTS), required=True)
    parser.add_argument("--cache-root")
    parser.add_argument("--assets-dir")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--no-controller", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    root = Path(args.repo_root).expanduser().resolve() if args.repo_root else None
    lock = load_lock(root)
    if args.action == "plan":
        controller = lock.get("controller") or {}
        print(
            json.dumps(
                {
                    "agent": args.agent,
                    "cache_root": str(_cache_root(args.cache_root)),
                    "assets_dir": (
                        str(_assets_root(args.assets_dir))
                        if _assets_root(args.assets_dir)
                        else None
                    ),
                    "components": list(AGENT_COMPONENTS[args.agent]),
                    "controller_python_requires": controller.get("python_requires"),
                    "controller_fallback_python": controller.get("fallback_python"),
                    "toolchain_lock_sha256": lock_digest(root),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.action == "verify" and args.offline:
        result = verify_offline(
            root,
            args.agent,
            cache_root=args.cache_root,
            assets_dir=args.assets_dir,
            include_controller=not args.no_controller,
        )
    else:
        result = ensure_for_agent(
            root,
            args.agent,
            cache_root=args.cache_root,
            offline=args.offline,
            include_controller=not args.no_controller,
            assets_dir=args.assets_dir,
        )
    if args.action == "verify":
        for key, value in result.items():
            if key.endswith("sha256"):
                continue
            if not Path(value).exists():
                raise ToolchainError(f"verified path disappeared: {key}={value}")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
