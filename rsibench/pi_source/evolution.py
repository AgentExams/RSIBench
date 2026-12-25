"""Minimal Git-backed controller for source-level Pi harness evolution.

This module deliberately does not know how to call a Meta-agent or score a
benchmark. It owns the state transitions around those systems:

* an accepted source commit is immutable while a candidate is edited;
* every submitted edit is committed and validated in a clean Git worktree;
* build/smoke failures are archived as a final external candidate verdict;
* only accepting a candidate moves the accepted ref; and
* training evidence is reusable while that accepted commit is unchanged.

Cross-platform Git notes (Windows & Linux):
* ``_git_ref_transaction`` sends LF-only UTF-8 bytes to ``git update-ref --stdin``
  because Windows text-mode pipes rewrite ``\\n`` to ``\\r\\n`` and break Git.
* Bare store, bootstrap, and generation clones set ``core.autocrlf = false`` and
  ``core.longpaths = true`` so line endings and long TypeScript paths stay
  byte-exact across worktrees and ``git apply``.
* Text subprocess calls specify ``encoding="utf-8", errors="replace"`` to avoid
  locale-dependent decoding failures, and ``_rmtree`` clears read-only Git
  object permissions before unlinking on Windows.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

from .modules import ChangeManifest, SourceModuleRegistry


ACCEPTED_REF = "refs/rsibench/accepted"
GENERATION_REF_PREFIX = "refs/rsibench/generations/gen-"
CANDIDATE_REF_PREFIX = "refs/rsibench/candidates/"
REJECTED_REF_PREFIX = "refs/rsibench/rejected/"
ABLATION_REF_PREFIX = "refs/rsibench/ablations/"


class PiSourceEvolutionError(RuntimeError):
    """A source-evolution state or validation contract was violated."""


@dataclass(frozen=True)
class CommandSpec:
    """One controller-owned validation command.

    ``argv`` is executed directly, never through a shell. Shell lifecycle
    hooks are intentionally outside this MVP until their isolation contract is
    finalized.
    """

    name: str
    argv: tuple[str, ...]
    timeout_seconds: int = 900

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("command name cannot be blank")
        if not self.argv:
            raise ValueError("command argv cannot be empty")
        if self.timeout_seconds < 1:
            raise ValueError("command timeout must be positive")


@dataclass(frozen=True)
class CommandResult:
    phase: str
    name: str
    argv: tuple[str, ...]
    returncode: int | None
    timed_out: bool
    duration_seconds: float
    stdout_tail: str
    stderr_tail: str

    @property
    def passed(self) -> bool:
        return not self.timed_out and self.returncode == 0


@dataclass(frozen=True)
class ValidationResult:
    candidate_id: str
    attempt: int
    source_commit: str
    passed: bool
    failed_phase: str | None
    commands: tuple[CommandResult, ...]
    changed_paths: tuple[str, ...]
    patch_path: Path
    report_path: Path
    feedback_path: Path | None
    artifact_path: Path | None
    artifact_sha256: str | None
    manifest_path: Path | None
    modules: tuple[str, ...]


@dataclass(frozen=True)
class CandidateEditContext:
    candidate_id: str
    attempt: int
    worktree: Path
    accepted_commit: str
    feedback_path: Path | None


@dataclass(frozen=True)
class CandidateOutcome:
    candidate_id: str
    source_commit: str | None
    validation: ValidationResult | None
    attempts: int
    ready_for_performance_gate: bool
    reason: str


@dataclass(frozen=True)
class TrainingCacheDecision:
    reuse: bool
    source_commit: str
    provenance_sha256: str
    reason: str
    evidence_ref: str | None = None


@dataclass(frozen=True)
class AblationVariantResult:
    module: str
    action: str
    source_commit: str | None
    omitted_change_ids: tuple[str, ...]
    replayed_change_ids: tuple[str, ...]
    commands: tuple[CommandResult, ...]
    passed: bool
    worktree: Path | None
    retained_modules: tuple[str, ...] = ()

    @property
    def retained_change_ids(self) -> tuple[str, ...]:
        """Accepted change IDs represented by this keep-one variant."""

        return self.replayed_change_ids

    @property
    def independently_identifiable(self) -> bool:
        """Whether this variant contains only its nominal physical module."""

        return self.retained_modules in ((), (self.module,))


EditorCallback = Callable[[CandidateEditContext], bool | str | None]


def _safe_id(value: str) -> str:
    text = str(value)
    if not text or text in {".", ".."}:
        raise ValueError(f"unsafe candidate id: {value!r}")
    if any(not (char.isalnum() or char in "._-") for char in text):
        raise ValueError(f"unsafe candidate id: {value!r}")
    return text


def _tail(text: str | None, limit: int = 12_000) -> str:
    value = text or ""
    return value if len(value) <= limit else value[-limit:]


def _canonical_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _rmtree(path: Path) -> None:
    """Remove a directory tree including read-only Git object files on Windows."""

    if not path.exists():
        return

    def _handle_readonly(func: Any, target: str, _exc: BaseException) -> None:
        try:
            os.chmod(target, stat.S_IWRITE)
            func(target)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_handle_readonly)
    else:  # pragma: no cover - Python <3.12 compatibility
        shutil.rmtree(path, onerror=_handle_readonly)


def _resolve_command_argv(
    argv: tuple[str, ...], env: Mapping[str, str]
) -> list[str]:
    """Resolve bare command names (e.g. npm -> npm.cmd) on Windows without shell."""

    resolved = list(argv)
    if not resolved:
        return resolved
    cmd0 = resolved[0]
    if os.name == "nt" and Path(cmd0).name == cmd0 and not Path(cmd0).exists():
        found = shutil.which(cmd0, path=env.get("PATH"))
        if found:
            resolved[0] = found
    return resolved


_EXECUTABLE_SOURCE_SUFFIXES = {
    ".c",
    ".cc",
    ".cjs",
    ".cpp",
    ".cts",
    ".h",
    ".hpp",
    ".js",
    ".jsx",
    ".mjs",
    ".mts",
    ".py",
    ".sh",
    ".ts",
    ".tsx",
}


def _without_comment_only_lines(text: str) -> str:
    """Canonicalize source while ignoring whitespace and comment-only lines."""

    kept: list[str] = []
    in_block_comment = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        while line:
            if in_block_comment:
                end = line.find("*/")
                if end < 0:
                    line = ""
                    break
                line = line[end + 2 :].lstrip()
                in_block_comment = False
                continue
            if line.startswith("/*"):
                end = line.find("*/", 2)
                if end < 0:
                    in_block_comment = True
                    line = ""
                    break
                line = line[end + 2 :].lstrip()
                continue
            if line.startswith(("//", "#", "<!--", "-->")):
                line = ""
                break
            break
        if line:
            kept.append("".join(line.split()))
    return "".join(kept)


class PiSourceEvolution:
    """Own an isolated Git store and its accepted/candidate generations."""

    def __init__(
        self,
        root: Path | str,
        *,
        build_commands: Sequence[CommandSpec],
        smoke_commands: Sequence[CommandSpec],
        artifact_paths: Sequence[str] = (),
        environment: Mapping[str, str] | None = None,
        module_registry: SourceModuleRegistry | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.git_dir = self.root / "source.git"
        self.worktrees = self.root / "worktrees"
        self.records = self.root / "records"
        self.artifacts = self.root / "artifacts"
        self.generations = self.root / "generations"
        self.build_commands = tuple(build_commands)
        self.smoke_commands = tuple(smoke_commands)
        self.artifact_paths = tuple(self._safe_relative_path(p) for p in artifact_paths)
        self.environment = {str(k): str(v) for k, v in (environment or {}).items()}
        self.module_registry = module_registry

    @staticmethod
    def _safe_relative_path(value: str | Path) -> str:
        raw = str(value).replace("\\", "/")
        posix = PurePosixPath(raw)
        if (
            posix.is_absolute()
            or Path(raw).is_absolute()
            or Path(raw).drive != ""
            or raw.startswith("~")
            or ".." in posix.parts
            or not posix.parts
        ):
            raise ValueError(f"path must be a safe relative path: {value!r}")
        return posix.as_posix()

    def _git(self, *args: str, cwd: Path | None = None) -> str:
        command = ["git"]
        if cwd is None:
            command.extend(["--git-dir", str(self.git_dir)])
        else:
            command.extend(["-C", str(cwd)])
        command.extend(args)
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode != 0:
            detail = _tail(completed.stderr or completed.stdout, 4000)
            raise PiSourceEvolutionError(
                f"git command failed ({completed.returncode}): "
                f"{' '.join(command)}\n{detail}"
            )
        return completed.stdout.strip()

    def _git_ref_transaction(self, commands: Sequence[str]) -> None:
        """Apply related ref changes as one compare-and-swap transaction."""

        script = "\n".join(("start", *commands, "prepare", "commit", ""))
        command = ["git", "--git-dir", str(self.git_dir), "update-ref", "--stdin"]
        completed = subprocess.run(
            command,
            input=script.encode("utf-8"),
            check=False,
            capture_output=True,
        )
        if completed.returncode != 0:
            detail = _tail(
                (completed.stderr or completed.stdout).decode(
                    "utf-8", errors="replace"
                ),
                4000,
            )
            raise PiSourceEvolutionError(
                f"atomic Git ref transaction failed ({completed.returncode}):\n{detail}"
            )

    def _is_ancestor(self, ancestor: str, descendant: str) -> bool:
        completed = subprocess.run(
            [
                "git",
                "--git-dir",
                str(self.git_dir),
                "merge-base",
                "--is-ancestor",
                ancestor,
                descendant,
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode not in {0, 1}:
            raise PiSourceEvolutionError(
                "git ancestry check failed: "
                + _tail(completed.stderr or completed.stdout, 4000)
            )
        return completed.returncode == 0

    def _blob_sha(self, commit: str, path: str) -> str | None:
        completed = subprocess.run(
            [
                "git",
                "--git-dir",
                str(self.git_dir),
                "rev-parse",
                "--verify",
                f"{commit}:{path}",
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode == 0:
            return completed.stdout.strip()
        return None

    def initialize(
        self,
        source_dir: Path | str,
        *,
        upstream_url: str = "https://github.com/earendil-works/pi.git",
        upstream_ref: str = "v0.82.1",
        upstream_commit: str = "b4f293684bba718d59cc1157679bcf6157b3a7f5",
        baseline_support_paths: Sequence[str] = (),
        baseline_overlays: Mapping[str, Path | str | None] | None = None,
        baseline_patches: Sequence[Path | str] = (),
    ) -> str:
        """Import a source snapshot as generation zero.

        The store root must be new or empty. The source directory is read-only;
        its ``.git``, dependency, cache, and generated-output directories are
        excluded from the imported baseline.
        """

        source = Path(source_dir).resolve()
        if not source.is_dir():
            raise FileNotFoundError(f"Pi source directory not found: {source}")
        if self.git_dir.exists():
            raise FileExistsError(
                f"source evolution store already exists: {self.git_dir}"
            )
        if self.root.exists() and any(self.root.iterdir()):
            raise FileExistsError(f"source evolution root is not empty: {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)
        self.worktrees.mkdir()
        self.records.mkdir()
        self.artifacts.mkdir()
        self.generations.mkdir()
        subprocess.run(
            ["git", "init", "--bare", str(self.git_dir)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        self._git("config", "core.autocrlf", "false")
        self._git("config", "core.longpaths", "true")

        bootstrap = self.root / "bootstrap"
        shutil.copytree(
            source,
            bootstrap,
            ignore=shutil.ignore_patterns(
                ".git", "node_modules", "dist", "__pycache__", ".DS_Store"
            ),
        )
        support_hashes: dict[str, str] = {}
        for relative in baseline_support_paths:
            rel = self._safe_relative_path(relative)
            source_path = source / rel
            destination = bootstrap / rel
            if not source_path.exists():
                raise FileNotFoundError(
                    f"Pi baseline support path is missing: {source_path}"
                )
            if destination.exists():
                if destination.is_dir():
                    _rmtree(destination)
                else:
                    destination.unlink()
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source_path.is_dir():
                shutil.copytree(source_path, destination)
            else:
                shutil.copy2(source_path, destination)
            support_hashes[rel] = (
                self._tree_sha256(destination)
                if destination.is_dir()
                else hashlib.sha256(destination.read_bytes()).hexdigest()
            )
        overlay_hashes: dict[str, str | None] = {}
        for relative, overlay_value in (baseline_overlays or {}).items():
            rel = self._safe_relative_path(relative)
            overlay = (
                Path(overlay_value).resolve() if overlay_value is not None else None
            )
            destination = bootstrap / rel
            if destination.is_symlink() or destination.is_file():
                destination.unlink()
            elif destination.is_dir():
                _rmtree(destination)
            if overlay is None or not overlay.exists():
                overlay_hashes[rel] = None
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            if overlay.is_dir():
                shutil.copytree(overlay, destination)
                overlay_hashes[rel] = self._tree_sha256(destination)
            else:
                shutil.copy2(overlay, destination)
                overlay_hashes[rel] = hashlib.sha256(
                    destination.read_bytes()
                ).hexdigest()
        patch_hashes: dict[str, str] = {}
        resolved_patches: list[Path] = []
        for patch_value in baseline_patches:
            patch = Path(patch_value).resolve()
            if not patch.is_file():
                raise FileNotFoundError(f"Pi baseline patch is missing: {patch}")
            resolved_patches.append(patch)
            patch_hashes[patch.name] = hashlib.sha256(patch.read_bytes()).hexdigest()
        try:
            subprocess.run(
                ["git", "init"],
                cwd=bootstrap,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            self._git("config", "core.autocrlf", "false", cwd=bootstrap)
            self._git("config", "core.longpaths", "true", cwd=bootstrap)
            for patch in resolved_patches:
                self._git(
                    "apply",
                    "--whitespace=nowarn",
                    str(patch),
                    cwd=bootstrap,
                )
            self._git(
                "config", "user.name", "RSIBench Source Controller", cwd=bootstrap
            )
            self._git("config", "user.email", "rsibench@invalid.local", cwd=bootstrap)
            self._git("add", "-A", cwd=bootstrap)
            for relative in support_hashes:
                self._git("add", "-f", "--", relative, cwd=bootstrap)
            for relative, digest in overlay_hashes.items():
                if digest is not None:
                    self._git("add", "-f", "--", relative, cwd=bootstrap)
            self._git(
                "commit",
                "-m",
                f"RSIBench Pi baseline {upstream_ref}",
                cwd=bootstrap,
            )
            commit = self._git("rev-parse", "HEAD", cwd=bootstrap)
            self._git("remote", "add", "store", str(self.git_dir), cwd=bootstrap)
            self._git(
                "push",
                "store",
                f"HEAD:{ACCEPTED_REF}",
                f"HEAD:{GENERATION_REF_PREFIX}000",
                cwd=bootstrap,
            )
        finally:
            _rmtree(bootstrap)

        self._write_json(
            self.root / "baseline.json",
            {
                "schema_version": 1,
                "upstream_url": upstream_url,
                "upstream_ref": upstream_ref,
                "upstream_commit": upstream_commit,
                "source_commit": commit,
                "baseline_support_paths": support_hashes,
                "baseline_overlays": overlay_hashes,
                "baseline_patches": patch_hashes,
            },
        )
        self._write_json(
            self.root / "state.json",
            {
                "schema_version": 1,
                "accepted_commit": commit,
                "generation": 0,
            },
        )
        self._materialize_local_generation(
            generation=0,
            source_commit=commit,
            parent_accepted_commit=None,
            candidate_id=None,
            build_root=None,
            artifact_path=None,
            artifact_sha256=None,
        )
        return commit

    def _materialize_local_generation(
        self,
        *,
        generation: int,
        source_commit: str,
        parent_accepted_commit: str | None,
        candidate_id: str | None,
        build_root: Path | None,
        artifact_path: Path | None,
        artifact_sha256: str | None,
    ) -> Path:
        """Keep a complete independent local source checkout for one generation."""

        destination = self.generations / f"gen-{generation:03d}"
        if destination.exists():
            raise FileExistsError(f"local generation already exists: {destination}")
        staging = self.generations / f".gen-{generation:03d}.staging"
        if staging.exists():
            raise FileExistsError(f"local generation staging exists: {staging}")
        source = staging / "source"
        staging.mkdir(parents=True)
        try:
            completed = subprocess.run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--no-hardlinks",
                    "--no-checkout",
                    "-c",
                    "core.autocrlf=false",
                    "-c",
                    "core.longpaths=true",
                    str(self.git_dir),
                    str(source),
                ],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if completed.returncode != 0:
                raise PiSourceEvolutionError(
                    "failed to clone local generation source: "
                    + _tail(completed.stderr or completed.stdout, 4000)
                )
            self._git("config", "core.autocrlf", "false", cwd=source)
            self._git("config", "core.longpaths", "true", cwd=source)
            self._git("checkout", "--detach", source_commit, cwd=source)
            observed_commit = self._git("rev-parse", "HEAD", cwd=source)
            if observed_commit != source_commit:
                raise PiSourceEvolutionError(
                    f"local generation checkout is {observed_commit}, expected {source_commit}"
                )
            if self._git("status", "--porcelain", cwd=source):
                raise PiSourceEvolutionError(
                    "local generation source checkout is dirty"
                )
            source_tree = self._git("rev-parse", "HEAD^{tree}", cwd=source)
            runtime_package = (
                build_root / "packages/coding-agent" if build_root is not None else None
            )
            self._write_json(
                staging / "generation.json",
                {
                    "schema_version": 1,
                    "generation": generation,
                    "source_commit": source_commit,
                    "source_tree": source_tree,
                    "parent_accepted_commit": parent_accepted_commit,
                    "candidate_id": candidate_id,
                    "local_source_root": str(source),
                    "local_build_root": str(build_root) if build_root else None,
                    "local_runtime_package_root": (
                        str(runtime_package) if runtime_package else None
                    ),
                    "artifact_path": str(artifact_path) if artifact_path else None,
                    "artifact_sha256": artifact_sha256,
                    "source_complete_and_local": True,
                    "build_executed_locally": build_root is not None,
                },
            )
            os.replace(staging, destination)
        except Exception:
            _rmtree(staging)
            raise
        # Paths written while staging must point at the permanent directory.
        manifest = json.loads(
            (destination / "generation.json").read_text(encoding="utf-8")
        )
        manifest["local_source_root"] = str(destination / "source")
        self._write_json(destination / "generation.json", manifest)
        return destination

    def verify_local_generation(self, generation: int) -> dict[str, Any]:
        """Fail closed unless the saved local source still matches its commit."""

        root = self.generations / f"gen-{generation:03d}"
        manifest_path = root / "generation.json"
        if not manifest_path.is_file():
            raise PiSourceEvolutionError(
                f"local generation manifest is missing: {manifest_path}"
            )
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = root / "source"
        if not source.is_dir():
            raise PiSourceEvolutionError(
                f"local generation source is missing: {source}"
            )
        commit = self._git("rev-parse", "HEAD", cwd=source)
        tree = self._git("rev-parse", "HEAD^{tree}", cwd=source)
        dirty = self._git("status", "--porcelain", cwd=source)
        if commit != value.get("source_commit") or tree != value.get("source_tree"):
            raise PiSourceEvolutionError("local generation source commit/tree mismatch")
        if dirty:
            raise PiSourceEvolutionError(
                "local generation source was modified after saving"
            )
        return value

    def build_local_generation(self, generation: int) -> Path:
        """Clean-build a saved local generation and return its Pi package root."""

        value = self.verify_local_generation(generation)
        existing = str(value.get("local_runtime_package_root") or "")
        if value.get("build_executed_locally") is True and existing:
            package = Path(existing)
            if (package / "dist/cli.js").is_file():
                return package
            raise PiSourceEvolutionError(
                f"saved local generation runtime package is missing: {package}"
            )
        commit = str(value["source_commit"])
        build_root = self.worktrees / "generation-build" / f"gen-{generation:03d}"
        if build_root.exists():
            raise FileExistsError(
                f"generation build worktree already exists: {build_root}"
            )
        build_root.parent.mkdir(parents=True, exist_ok=True)
        self._git("worktree", "add", "--detach", str(build_root), commit)
        commands: list[CommandResult] = []
        failed = False
        for phase, specs in (
            ("build", self.build_commands),
            ("smoke", self.smoke_commands),
        ):
            for spec in specs:
                result = self._run_command(spec, phase=phase, cwd=build_root)
                commands.append(result)
                if not result.passed:
                    failed = True
                    break
            if failed:
                break
        report = {
            "schema_version": 1,
            "generation": generation,
            "source_commit": commit,
            "local_build_root": str(build_root),
            "passed": not failed,
            "commands": [asdict(item) | {"passed": item.passed} for item in commands],
        }
        self._write_json(
            self.generations / f"gen-{generation:03d}" / "build.json", report
        )
        if failed:
            raise PiSourceEvolutionError(
                f"local generation {generation} build/smoke failed"
            )
        package = build_root / "packages/coding-agent"
        if not (package / "dist/cli.js").is_file():
            raise PiSourceEvolutionError(
                f"local generation build produced no Pi CLI: {package}"
            )
        value.update(
            {
                "local_build_root": str(build_root),
                "local_runtime_package_root": str(package),
                "build_executed_locally": True,
                "build_record": str(
                    self.generations / f"gen-{generation:03d}" / "build.json"
                ),
            }
        )
        self._write_json(
            self.generations / f"gen-{generation:03d}" / "generation.json", value
        )
        return package

    def accepted_runtime_package_root(self) -> Path:
        """Return the locally-built runtime for the current accepted generation."""

        return self.build_local_generation(self.generation())

    def accepted_source_root(self) -> Path:
        """Return the immutable local source checkout for the accepted generation."""

        generation = self.generation()
        self.verify_local_generation(generation)
        return self.generations / f"gen-{generation:03d}" / "source"

    def accepted_commit(self) -> str:
        return self._git("rev-parse", ACCEPTED_REF)

    def generation(self) -> int:
        state = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        return int(state["generation"])

    def _next_generation(self) -> int:
        output = self._git(
            "for-each-ref", "--format=%(refname)", "refs/rsibench/generations/"
        )
        numbers: list[int] = []
        for ref in output.splitlines():
            if not ref.startswith(GENERATION_REF_PREFIX):
                continue
            suffix = ref.removeprefix(GENERATION_REF_PREFIX)
            try:
                numbers.append(int(suffix))
            except ValueError:
                continue
        return max(numbers, default=-1) + 1

    def create_candidate(self, candidate_id: str) -> Path:
        cid = _safe_id(candidate_id)
        destination = self.worktrees / "candidates" / cid
        if destination.exists():
            raise FileExistsError(f"candidate worktree already exists: {destination}")
        accepted = self.accepted_commit()
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._git("worktree", "add", "--detach", str(destination), accepted)
        self._git("config", "user.name", "RSIBench Meta Agent", cwd=destination)
        self._git("config", "user.email", "meta-agent@invalid.local", cwd=destination)
        self._git("update-ref", f"{CANDIDATE_REF_PREFIX}{cid}", accepted, "0" * 40)
        self._write_json(
            self.records / cid / "candidate.json",
            {
                "schema_version": 1,
                "candidate_id": cid,
                "base_commit": accepted,
                "status": "editing",
            },
        )
        return destination

    def record_candidate_manifest(
        self,
        candidate_id: str,
        manifest: ChangeManifest | Mapping[str, Any],
    ) -> Path:
        """Persist the Meta-agent declaration outside the editable Pi tree."""

        cid = _safe_id(candidate_id)
        parsed = (
            manifest
            if isinstance(manifest, ChangeManifest)
            else ChangeManifest.from_mapping(manifest)
        )
        record_root = self.records / cid
        self._write_json(
            record_root / "meta-agent-manifest.json",
            parsed.to_meta_submission_json(),
        )
        path = record_root / "change-manifest.json"
        self._write_json(path, parsed.to_json())
        return path

    def resolve_candidate_manifest(
        self,
        candidate_id: str,
        actual_files: Sequence[str] | None = None,
    ) -> ChangeManifest:
        """Persist controller-authoritative files and physical module owners."""

        cid = _safe_id(candidate_id)
        raw_path = self.records / cid / "meta-agent-manifest.json"
        if raw_path.is_file():
            try:
                declared = ChangeManifest.from_mapping(
                    json.loads(raw_path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError, TypeError) as exc:
                raise PiSourceEvolutionError(
                    f"invalid Meta-agent change manifest: {exc}"
                ) from exc
        else:
            declared = self.candidate_manifest(cid)
        if declared is None:
            raise PiSourceEvolutionError(
                f"candidate {cid!r} has no change manifest to resolve"
            )
        if self.module_registry is None:
            return declared
        if actual_files is None:
            worktree = self.candidate_worktree(cid)
            tracked = self._git(
                "diff", "--name-only", self.accepted_commit(), cwd=worktree
            ).splitlines()
            untracked = self._git(
                "ls-files", "--others", "--exclude-standard", cwd=worktree
            ).splitlines()
            actual_files = tuple(sorted(set(tracked + untracked)))
        resolved = self.module_registry.resolve_physical_manifest(
            declared, actual_files
        )
        self._write_json(
            self.records / cid / "module-resolution.json",
            {
                "schema_version": 1,
                "authority": "controller_git_diff_and_module_registry",
                "resolved_files": list(resolved.files),
                "resolved_modules": list(resolved.modules),
                "resolved_layer": resolved.layer,
                "resolved_requires_rebuild": resolved.requires_rebuild,
            },
        )
        self._write_json(
            self.records / cid / "change-manifest.json", resolved.to_json()
        )
        return resolved

    def record_candidate_strategy_validation(
        self, candidate_id: str, diagnostics: Sequence[str]
    ) -> Path:
        """Persist controller-owned cross-round strategy diagnostics.

        This record is overwritten on every repair attempt, so a Meta-agent can
        repair a rejected semantic repetition in the same cumulative worktree.
        """

        cid = _safe_id(candidate_id)
        path = self.records / cid / "strategy-validation.json"
        self._write_json(
            path,
            {
                "schema_version": 1,
                "passed": not diagnostics,
                "diagnostics": [str(item) for item in diagnostics],
            },
        )
        return path

    def candidate_manifest(self, candidate_id: str) -> ChangeManifest | None:
        path = self.records / _safe_id(candidate_id) / "change-manifest.json"
        if not path.is_file():
            return None
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return ChangeManifest.from_mapping(value)
        except (OSError, ValueError, TypeError) as exc:
            raise PiSourceEvolutionError(
                f"invalid candidate change manifest: {exc}"
            ) from exc

    def candidate_worktree(self, candidate_id: str) -> Path:
        return self.worktrees / "candidates" / _safe_id(candidate_id)

    def submit_candidate(self, candidate_id: str, *, attempt: int) -> tuple[str, bool]:
        """Commit the current candidate worktree and update its audit ref.

        Returns ``(commit, changed)``. A no-change submission remains auditable
        but must not enter validation or the performance gate.
        """

        cid = _safe_id(candidate_id)
        worktree = self.candidate_worktree(cid)
        if not worktree.is_dir():
            raise FileNotFoundError(f"candidate worktree not found: {worktree}")
        self._git("add", "-A", cwd=worktree)
        changed = bool(self._git("status", "--porcelain", cwd=worktree))
        if changed:
            self._git(
                "commit",
                "-m",
                f"RSIBench candidate {cid} validation attempt {attempt}",
                cwd=worktree,
            )
        commit = self._git("rev-parse", "HEAD", cwd=worktree)
        self._git("update-ref", f"{CANDIDATE_REF_PREFIX}{cid}", commit)
        return commit, changed

    def changed_paths(self, base_commit: str, candidate_commit: str) -> tuple[str, ...]:
        output = self._git(
            "diff", "--name-only", "--diff-filter=ACDMRT", base_commit, candidate_commit
        )
        return tuple(line for line in output.splitlines() if line)

    def has_executable_source_change(
        self, base_commit: str, candidate_commit: str
    ) -> bool:
        """Return whether executable source changed, ignoring comments/whitespace."""

        for path in self.changed_paths(base_commit, candidate_commit):
            if Path(path).suffix.lower() not in _EXECUTABLE_SOURCE_SUFFIXES:
                continue
            values: list[str] = []
            for commit in (base_commit, candidate_commit):
                completed = subprocess.run(
                    [
                        "git",
                        "--git-dir",
                        str(self.git_dir),
                        "show",
                        f"{commit}:{path}",
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                values.append(completed.stdout if completed.returncode == 0 else "")
            if _without_comment_only_lines(values[0]) != _without_comment_only_lines(
                values[1]
            ):
                return True
        return False

    def repair_until_valid(
        self,
        candidate_id: str,
        editor: EditorCallback,
        *,
        max_attempts: int = 3,
        start_attempt: int = 1,
        initial_feedback: Path | None = None,
        required_executable_change_from: str | None = None,
    ) -> CandidateOutcome:
        """Submit a candidate and apply an independent external verdict.

        The Meta-agent is responsible for compiling and smoking its final bytes
        inside its own sandbox. Controller validation remains authoritative, but
        a candidate error found here is final: its diagnostics are archived and
        are never returned as another edit turn. ``max_attempts`` remains only
        for explicit pre-submission protocol continuations such as a causal-review
        material-change requirement.
        """

        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if start_attempt < 1:
            raise ValueError("start_attempt must be positive")
        cid = _safe_id(candidate_id)
        accepted = self.accepted_commit()
        feedback = initial_feedback
        last_commit: str | None = None
        last_validation: ValidationResult | None = None
        final_attempt = start_attempt + max_attempts - 1
        for attempt in range(start_attempt, final_attempt + 1):
            proceed = editor(
                CandidateEditContext(
                    candidate_id=cid,
                    attempt=attempt,
                    worktree=self.candidate_worktree(cid),
                    accepted_commit=accepted,
                    feedback_path=feedback,
                )
            )
            if proceed is False or proceed == "abstain":
                return CandidateOutcome(
                    cid,
                    last_commit,
                    last_validation,
                    attempt,
                    False,
                    "meta_agent_abstained",
                )
            if proceed == "no_change":
                return CandidateOutcome(
                    cid,
                    last_commit,
                    last_validation,
                    attempt,
                    False,
                    "meta_agent_no_change",
                )
            if proceed not in {None, True, "submit"}:
                raise PiSourceEvolutionError(
                    "editor callback must return submit, abstain, no_change, "
                    "True, False, or None"
                )
            commit, changed = self.submit_candidate(cid, attempt=attempt)
            last_commit = commit
            if not changed and commit == accepted:
                feedback = (
                    self.records / cid / f"submission-attempt-{attempt:02d}.md"
                )
                feedback.write_text(
                    "# Invalid source submission\n\n"
                    "This is repair-only controller feedback, not downstream "
                    "task evidence. Do not cite it as failure evidence, root cause, "
                    "mechanism, or a predicted task fix. Preserve the valid "
                    "training-trajectory causal objective.\n\n"
                    "The controller found no source diff relative to the accepted "
                    "commit. `no_change` and `abstain` are forbidden. Edit at least "
                    "one allowed source file, then return `decision=submit` with a "
                    "manifest whose files exactly match the Git diff.\n",
                    encoding="utf-8",
                )
                return CandidateOutcome(
                    cid,
                    commit,
                    last_validation,
                    attempt,
                    False,
                    "empty_submission_rejected",
                )
            if required_executable_change_from is not None and not self.has_executable_source_change(
                required_executable_change_from, commit
            ):
                feedback = (
                    self.records / cid / f"material-change-attempt-{attempt:02d}.md"
                )
                feedback.write_text(
                    "# Post-review executable change required\n\n"
                    "This is repair-only controller feedback, not downstream task "
                    "evidence. Do not cite it as failure evidence, root cause, "
                    "mechanism, or a predicted task fix.\n\n"
                    "The same-session post-validation review rejected the previous "
                    "candidate. The cumulative worktree is preserved, but this "
                    "submission has no new executable source change relative to "
                    f"rejected commit `{required_executable_change_from}`. Comment-only, "
                    "whitespace-only, manifest-only, and unchanged resubmissions are "
                    "forbidden and do not consume a performance attempt. Use edit/write "
                    "now to revert the falsified mechanism or implement the review's "
                    "new behavior-changing direction, then submit the cumulative diff.\n",
                    encoding="utf-8",
                )
                (self.records / cid / f"material-change-attempt-{attempt:02d}.json").write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "passed": False,
                            "reason": "post_review_requires_new_executable_source_change",
                            "rejected_source_commit": required_executable_change_from,
                            "submitted_source_commit": commit,
                            "performance_attempt_consumed": False,
                            "feedback_ref": str(feedback.resolve()),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                continue
            validation = self.validate_commit(cid, commit, accepted, attempt=attempt)
            last_validation = validation
            if validation.passed:
                return CandidateOutcome(
                    cid,
                    commit,
                    validation,
                    attempt,
                    True,
                    "validation_passed",
                )
            return CandidateOutcome(
                cid,
                commit,
                validation,
                attempt,
                False,
                "external_validation_failed",
            )
        exhausted_reason = (
            "validation_attempts_exhausted"
            if last_validation is not None
            else "source_submission_attempts_exhausted"
        )
        return CandidateOutcome(
            cid,
            last_commit,
            last_validation,
            final_attempt,
            False,
            exhausted_reason,
        )

    def validate_commit(
        self,
        candidate_id: str,
        source_commit: str,
        base_commit: str,
        *,
        attempt: int,
    ) -> ValidationResult:
        cid = _safe_id(candidate_id)
        attempt_root = self.records / cid / f"validation-attempt-{attempt:02d}"
        attempt_root.mkdir(parents=True, exist_ok=True)
        changed = self.changed_paths(base_commit, source_commit)
        if self.module_registry is not None:
            self.resolve_candidate_manifest(cid, changed)
        patch_path = attempt_root / "source.patch"
        patch_path.write_text(
            self._git("diff", "--binary", base_commit, source_commit) + "\n",
            encoding="utf-8",
        )

        manifest_path: Path | None = None
        modules: tuple[str, ...] = ()
        results: list[CommandResult] = []
        failed_phase: str | None = None
        strategy = self.records / cid / "strategy-validation.json"
        strategy_value = None
        if strategy.is_file():
            try:
                strategy_value = json.loads(strategy.read_text(encoding="utf-8"))
            except (OSError, TypeError, ValueError):
                strategy_value = {
                    "passed": False,
                    "diagnostics": ["invalid strategy-validation.json"],
                }
        if isinstance(strategy_value, Mapping) and not strategy_value.get("passed"):
            diagnostics = [
                str(item) for item in (strategy_value.get("diagnostics") or [])
            ] or ["candidate violates cross-round strategy constraints"]
            failed_phase = "strategy"
            results.append(
                CommandResult(
                    phase="strategy",
                    name="cross-round-pivot-contract",
                    argv=("validate-evolution-strategy",),
                    returncode=1,
                    timed_out=False,
                    duration_seconds=0.0,
                    stdout_tail="",
                    stderr_tail="\n".join(diagnostics),
                )
            )
        if self.module_registry is not None:
            manifest_path = self.records / cid / "change-manifest.json"
            try:
                manifest = self.candidate_manifest(cid)
            except PiSourceEvolutionError as exc:
                manifest = None
                diagnostics = [str(exc)]
            else:
                diagnostics = []
            if manifest is None:
                diagnostics.append("candidate change manifest is required")
            else:
                checked = self.module_registry.validate_manifest(manifest, changed)
                diagnostics.extend(checked.diagnostics)
                modules = checked.actual_modules
            if diagnostics and failed_phase is None:
                failed_phase = "manifest"
                results.append(
                    CommandResult(
                        phase="manifest",
                        name="change-manifest-contract",
                        argv=("validate-change-manifest",),
                        returncode=1,
                        timed_out=False,
                        duration_seconds=0.0,
                        stdout_tail="",
                        stderr_tail="\n".join(diagnostics),
                    )
                )

        build_worktree = self.worktrees / "build" / cid / f"attempt-{attempt:02d}"
        if failed_phase is None:
            if build_worktree.exists():
                raise FileExistsError(
                    f"build worktree already exists: {build_worktree}"
                )
            build_worktree.parent.mkdir(parents=True, exist_ok=True)
            self._git("worktree", "add", "--detach", str(build_worktree), source_commit)
            for phase, commands in (
                ("build", self.build_commands),
                ("smoke", self.smoke_commands),
            ):
                for spec in commands:
                    result = self._run_command(spec, phase=phase, cwd=build_worktree)
                    results.append(result)
                    if not result.passed:
                        failed_phase = phase
                        break
                if failed_phase is not None:
                    break

        passed = failed_phase is None
        artifact_path: Path | None = None
        artifact_sha256: str | None = None
        if passed and self.artifact_paths:
            missing = [
                rel
                for rel in self.artifact_paths
                if not (build_worktree / rel).exists()
            ]
            if missing:
                failed_phase = "artifact"
                passed = False
                results.append(
                    CommandResult(
                        phase="artifact",
                        name="artifact-contract",
                        argv=("verify-artifacts", *missing),
                        returncode=1,
                        timed_out=False,
                        duration_seconds=0.0,
                        stdout_tail="",
                        stderr_tail="Missing declared artifacts: " + ", ".join(missing),
                    )
                )
            else:
                artifact_path = self.artifacts / cid / f"attempt-{attempt:02d}"
                artifact_path.mkdir(parents=True, exist_ok=False)
                for rel in self.artifact_paths:
                    source = build_worktree / rel
                    destination = artifact_path / rel
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if source.is_dir():
                        shutil.copytree(source, destination)
                    else:
                        shutil.copy2(source, destination)
                artifact_sha256 = self._tree_sha256(artifact_path)

        report_path = attempt_root / "validation.json"
        report = {
            "schema_version": 1,
            "candidate_id": cid,
            "attempt": attempt,
            "base_commit": base_commit,
            "source_commit": source_commit,
            "passed": passed,
            "failed_phase": failed_phase,
            "changed_paths": list(changed),
            "patch_path": str(patch_path),
            "manifest_path": str(manifest_path) if manifest_path else None,
            "modules": list(modules),
            "commands": [asdict(item) | {"passed": item.passed} for item in results],
            "artifact_path": str(artifact_path) if artifact_path else None,
            "artifact_sha256": artifact_sha256,
        }
        self._write_json(report_path, report)
        feedback_path = None
        if not passed:
            feedback_path = attempt_root / "feedback.md"
            feedback_path.write_text(self._render_feedback(report), encoding="utf-8")
        return ValidationResult(
            candidate_id=cid,
            attempt=attempt,
            source_commit=source_commit,
            passed=passed,
            failed_phase=failed_phase,
            commands=tuple(results),
            changed_paths=changed,
            patch_path=patch_path,
            report_path=report_path,
            feedback_path=feedback_path,
            artifact_path=artifact_path,
            artifact_sha256=artifact_sha256,
            manifest_path=manifest_path,
            modules=modules,
        )

    def accept(
        self,
        outcome: CandidateOutcome,
        *,
        performance_gate_passed: bool,
        performance_gate_ref: str,
    ) -> int:
        """Atomically promote a validated candidate to the next generation."""

        if not outcome.ready_for_performance_gate or outcome.validation is None:
            raise PiSourceEvolutionError("candidate has not passed source validation")
        if not outcome.validation.passed or outcome.source_commit is None:
            raise PiSourceEvolutionError("candidate validation did not pass")
        if not performance_gate_passed:
            raise PiSourceEvolutionError("candidate performance gate did not pass")
        if not performance_gate_ref.strip():
            raise PiSourceEvolutionError(
                "candidate performance gate evidence is required"
            )
        cid = _safe_id(outcome.candidate_id)
        old = self.accepted_commit()
        new = outcome.source_commit
        candidate_record = json.loads(
            (self.records / cid / "candidate.json").read_text(encoding="utf-8")
        )
        candidate_base = str(candidate_record.get("base_commit") or "")
        if candidate_base != old:
            raise PiSourceEvolutionError(
                "candidate is stale: accepted source moved after the candidate "
                f"was created (candidate base {candidate_base or 'missing'}, current {old})"
            )
        manifest = self.candidate_manifest(cid)
        if manifest is not None:
            for record_path in (self.records / "generations").glob("gen-*.json"):
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if record.get("change_id") == manifest.change_id:
                    raise PiSourceEvolutionError(
                        f"accepted change_id already exists: {manifest.change_id}"
                    )
        next_generation = self._next_generation()
        generation_ref = f"{GENERATION_REF_PREFIX}{next_generation:03d}"
        build_root = (
            self.worktrees / "build" / cid / f"attempt-{outcome.validation.attempt:02d}"
        )
        local_generation = self._materialize_local_generation(
            generation=next_generation,
            source_commit=new,
            parent_accepted_commit=old,
            candidate_id=cid,
            build_root=build_root,
            artifact_path=outcome.validation.artifact_path,
            artifact_sha256=outcome.validation.artifact_sha256,
        )
        self._git_ref_transaction(
            (
                f"create {generation_ref} {new}",
                f"update {ACCEPTED_REF} {new} {old}",
            )
        )
        self._write_json(
            self.root / "state.json",
            {
                "schema_version": 1,
                "accepted_commit": new,
                "generation": next_generation,
                "accepted_candidate": cid,
            },
        )
        self._update_candidate_record(cid, status="accepted", source_commit=new)
        generation_root = self.records / "generations"
        generation_root.mkdir(parents=True, exist_ok=True)
        accepted_patch = generation_root / f"gen-{next_generation:03d}.patch"
        shutil.copy2(outcome.validation.patch_path, accepted_patch)
        generation_record = {
            "schema_version": 1,
            "generation": next_generation,
            "candidate_id": cid,
            "parent_accepted_commit": old,
            "source_commit": new,
            "change_id": manifest.change_id if manifest else None,
            "manifest": manifest.to_json() if manifest else None,
            "changed_files": list(outcome.validation.changed_paths),
            "patch_path": str(accepted_patch),
            "patch_sha256": hashlib.sha256(accepted_patch.read_bytes()).hexdigest(),
            "artifact_sha256": outcome.validation.artifact_sha256,
            "local_generation_root": str(local_generation),
            "local_source_root": str(local_generation / "source"),
            "local_build_root": str(build_root),
            "local_runtime_package_root": str(build_root / "packages/coding-agent"),
            "validation_ref": str(outcome.validation.report_path),
            "performance_gate_ref": performance_gate_ref,
        }
        self._write_json(
            generation_root / f"gen-{next_generation:03d}.json",
            generation_record,
        )
        if self.module_registry is not None:
            self.write_current_module_state()
            self.write_ablation_plan()
        return next_generation

    def reject(self, candidate_id: str, *, reason: str) -> str:
        """Archive a candidate ref without changing the accepted ref."""

        cid = _safe_id(candidate_id)
        candidate_ref = f"{CANDIDATE_REF_PREFIX}{cid}"
        commit = self._git("rev-parse", candidate_ref)
        self._git_ref_transaction(
            (
                f"create {REJECTED_REF_PREFIX}{cid} {commit}",
                f"delete {candidate_ref} {commit}",
            )
        )
        self._update_candidate_record(
            cid, status="rejected", source_commit=commit, reason=reason
        )
        return commit

    def rollback(self, generation: int, *, reason: str) -> str:
        """Move only the accepted ref to a saved generation; user trees are untouched."""

        if generation < 0:
            raise ValueError("generation must be non-negative")
        target = self._git("rev-parse", f"{GENERATION_REF_PREFIX}{generation:03d}")
        old = self.accepted_commit()
        self._git("update-ref", ACCEPTED_REF, target, old)
        self._write_json(
            self.root / "state.json",
            {
                "schema_version": 1,
                "accepted_commit": target,
                "generation": generation,
                "rollback_from_commit": old,
                "rollback_reason": reason,
            },
        )
        if self.module_registry is not None:
            self.write_current_module_state()
            self.write_ablation_plan()
        return target

    def _baseline_commit(self) -> str:
        value = json.loads((self.root / "baseline.json").read_text(encoding="utf-8"))
        return str(value["source_commit"])

    def active_generation_records(self) -> tuple[dict[str, Any], ...]:
        """Return accepted records on the ancestry of the current accepted ref."""

        accepted = self.accepted_commit()
        records: list[dict[str, Any]] = []
        for path in sorted((self.records / "generations").glob("gen-*.json")):
            value = json.loads(path.read_text(encoding="utf-8"))
            source_commit = str(value.get("source_commit") or "")
            if source_commit and self._is_ancestor(source_commit, accepted):
                records.append(value)
        return tuple(sorted(records, key=lambda item: int(item["generation"])))

    def current_module_state(self) -> dict[str, Any]:
        if self.module_registry is None:
            raise PiSourceEvolutionError("module registry is not configured")
        baseline = self._baseline_commit()
        accepted = self.accepted_commit()
        changed = self.changed_paths(baseline, accepted)
        active = self.active_generation_records()
        states: dict[str, Any] = {}
        for module in self.module_registry.modules:
            module_files = []
            for rel in changed:
                try:
                    owner = self.module_registry.owner_for_path(rel)
                except ValueError:
                    owner = None
                if owner is not None and owner.module_id == module.module_id:
                    module_files.append(rel)
            change_ids = []
            for record in active:
                manifest = record.get("manifest")
                if not isinstance(manifest, dict):
                    continue
                modules = [
                    manifest.get("primary_module"),
                    *manifest.get("compound_modules", []),
                ]
                if module.module_id in modules:
                    change_ids.append(str(record.get("change_id") or ""))
            states[module.module_id] = {
                "layer": module.layer,
                "label": module.label,
                "net_changed": bool(module_files),
                "changed_files": sorted(module_files),
                "accepted_change_ids": [item for item in change_ids if item],
                "requires_core_rebuild": module.requires_core_rebuild,
            }
        return {
            "schema_version": 1,
            "baseline_source_commit": baseline,
            "accepted_source_commit": accepted,
            "changed_files_from_a0": list(changed),
            "active_generations": [int(item["generation"]) for item in active],
            "modules": states,
        }

    def write_current_module_state(self) -> Path:
        return self._write_json(
            self.root / "current-module-state.json", self.current_module_state()
        )

    def _ablation_dependency_closure(
        self,
        module_id: str,
        *,
        state: Mapping[str, Any],
        active: Sequence[Mapping[str, Any]],
        selected_ids: set[str],
    ) -> tuple[str, ...]:
        """Return the physical-module closure of atomic accepted changes."""

        if self.module_registry is None:
            raise PiSourceEvolutionError("module registry is not configured")
        changed_selected_ids = {
            selected_id
            for selected_id in selected_ids
            if bool(state["modules"][selected_id]["net_changed"])
        }
        retained = {module_id}
        changed = True
        while changed:
            changed = False
            for record in active:
                manifest = record.get("manifest")
                if not isinstance(manifest, dict):
                    continue
                compound = manifest.get("compound_modules", [])
                if not isinstance(compound, list):
                    compound = []
                record_modules = {
                    str(value)
                    for value in (manifest.get("primary_module"), *compound)
                    if isinstance(value, str) and value
                }
                if not retained.isdisjoint(record_modules):
                    expanded = record_modules & changed_selected_ids
                    if not expanded.issubset(retained):
                        retained.update(expanded)
                        changed = True
        return tuple(
            module.module_id
            for module in self.module_registry.modules
            if module.module_id in retained
        )

    def ablation_plan(self) -> dict[str, Any]:
        state = self.current_module_state()
        active = self.active_generation_records()
        selected_ids = set(state["modules"])
        rows = []
        for module_id, value in state["modules"].items():
            changed = bool(value["net_changed"])
            retained_modules = (
                self._ablation_dependency_closure(
                    module_id,
                    state=state,
                    active=active,
                    selected_ids=selected_ids,
                )
                if changed
                else ()
            )
            rows.append(
                {
                    "module": module_id,
                    "layer": value["layer"],
                    "net_changed": changed,
                    "action": (
                        "keep_module_dependency_closure_and_clean_build"
                        if len(retained_modules) > 1
                        else "keep_only_module_and_clean_build"
                        if changed and value["requires_core_rebuild"]
                        else "keep_only_module_and_resource_validate"
                        if changed
                        else "skip_unchanged_module"
                    ),
                    "retained_modules": list(retained_modules),
                    "independently_identifiable": len(retained_modules) <= 1,
                    "retain_change_ids": sorted(
                        {
                            change_id
                            for retained_module in retained_modules
                            for change_id in state["modules"][retained_module][
                                "accepted_change_ids"
                            ]
                        }
                    ),
                    "changed_files": sorted(
                        {
                            path
                            for retained_module in retained_modules
                            for path in state["modules"][retained_module][
                                "changed_files"
                            ]
                        }
                    ),
                }
            )
        return {
            "schema_version": 2,
            "ablation_method": "keep_one_changed_module",
            "baseline_source_commit": state["baseline_source_commit"],
            "accepted_source_commit": state["accepted_source_commit"],
            "variants": rows,
        }

    def write_ablation_plan(self) -> Path:
        return self._write_json(self.root / "ablation-plan.json", self.ablation_plan())

    def run_ablation_variants(
        self, *, module_ids: Sequence[str] | None = None
    ) -> tuple[AblationVariantResult, ...]:
        """Materialize and validate every changed-module keep-one variant.

        Each variant starts from A0 and copies its target module's net accepted
        bytes from A*. A single accepted change may deliberately span multiple
        physical modules; those modules form one atomic dependency closure and
        must be retained together. Other registered modules remain
        byte-identical to A0. Unchanged modules are explicit skipped rows and
        consume no build.
        """

        if self.module_registry is None:
            raise PiSourceEvolutionError("module registry is not configured")
        state = self.current_module_state()
        active = self.active_generation_records()
        accepted = self.accepted_commit()
        baseline = self._baseline_commit()
        base_run_id = accepted[:12]
        run_id = base_run_id
        retry_index = 0
        while (self.records / "ablations" / run_id).exists() or (
            self.worktrees / "ablations" / run_id
        ).exists():
            retry_index += 1
            run_id = f"{base_run_id}-retry-{retry_index:03d}"
        output_root = self.records / "ablations" / run_id
        output_root.mkdir(parents=True)
        results: list[AblationVariantResult] = []

        selected_ids = (
            set(module_ids)
            if module_ids is not None
            else {module.module_id for module in self.module_registry.modules}
        )
        unknown_ids = selected_ids - set(self.module_registry.by_id)
        if unknown_ids:
            raise PiSourceEvolutionError(
                "unknown ablation modules: " + ", ".join(sorted(unknown_ids))
            )

        for module in self.module_registry.modules:
            if module.module_id not in selected_ids:
                continue
            module_state = state["modules"][module.module_id]
            if not module_state["net_changed"]:
                results.append(
                    AblationVariantResult(
                        module=module.module_id,
                        action="skip_unchanged_module",
                        source_commit=accepted,
                        omitted_change_ids=(),
                        replayed_change_ids=(),
                        commands=(),
                        passed=True,
                        worktree=None,
                        retained_modules=(),
                    )
                )
                continue

            retained_modules = self._ablation_dependency_closure(
                module.module_id,
                state=state,
                active=active,
                selected_ids=selected_ids,
            )

            variant_root = self.worktrees / "ablations" / run_id / module.module_id
            variant_root.parent.mkdir(parents=True, exist_ok=True)
            self._git("worktree", "add", "--detach", str(variant_root), baseline)
            self._git(
                "config", "user.name", "RSIBench Ablation Controller", cwd=variant_root
            )
            self._git(
                "config", "user.email", "ablation@invalid.local", cwd=variant_root
            )
            retained = sorted(
                {
                    change_id
                    for retained_module in retained_modules
                    for change_id in state["modules"][retained_module][
                        "accepted_change_ids"
                    ]
                }
            )
            omitted = [
                str(record.get("change_id") or "")
                for record in active
                if str(record.get("change_id") or "")
                and str(record.get("change_id") or "") not in set(retained)
            ]
            replayed = list(retained)
            replay_failed = False
            command_results: list[CommandResult] = []
            target_files = sorted(
                {
                    path
                    for retained_module in retained_modules
                    for path in state["modules"][retained_module]["changed_files"]
                }
            )
            if target_files:
                started = time.monotonic()
                patch = subprocess.run(
                    [
                        "git", "--git-dir", str(self.git_dir), "diff", "--binary",
                        baseline, accepted, "--", *target_files,
                    ],
                    check=False,
                    capture_output=True,
                )
                completed = subprocess.run(
                    ["git", "apply", "--index", "--allow-binary-replacement"],
                    cwd=variant_root,
                    check=False,
                    input=patch.stdout if patch.returncode == 0 else b"",
                    capture_output=True,
                )
                returncode = patch.returncode or completed.returncode
                command_results.append(
                    CommandResult(
                        phase="keep-one-materialize",
                        name=f"copy-{module.module_id}-from-full",
                        argv=(
                            "git", "diff", "--binary", baseline, accepted,
                            "--", *target_files, "|", "git", "apply", "--index",
                        ),
                        returncode=returncode,
                        timed_out=False,
                        duration_seconds=time.monotonic() - started,
                        stdout_tail=_tail(
                            completed.stdout.decode("utf-8", errors="replace")
                        ),
                        stderr_tail=_tail(
                            patch.stderr.decode("utf-8", errors="replace")
                            + completed.stderr.decode("utf-8", errors="replace")
                        ),
                    )
                )
                replay_failed = returncode != 0
            if not replay_failed:
                self._git(
                    "commit",
                    "-m",
                    f"Keep only accepted module {module.module_id}",
                    cwd=variant_root,
                )

            variant_commit = self._git("rev-parse", "HEAD", cwd=variant_root)
            if not replay_failed:
                mismatches: list[str] = []
                for rel in state["changed_files_from_a0"]:
                    owner = self.module_registry.owner_for_path(rel)
                    expected_commit = (
                        accepted
                        if owner is not None and owner.module_id in retained_modules
                        else baseline
                    )
                    if self._blob_sha(variant_commit, rel) != self._blob_sha(
                        expected_commit, rel
                    ):
                        mismatches.append(rel)
                integrity_result = CommandResult(
                    phase="replay-integrity",
                    name="module-byte-ownership",
                    argv=("verify-ablation-bytes", module.module_id),
                    returncode=1 if mismatches else 0,
                    timed_out=False,
                    duration_seconds=0.0,
                    stdout_tail=(
                        "retained dependency closure matches Full; all other "
                        "modules match A0"
                        if not mismatches
                        else ""
                    ),
                    stderr_tail=(
                        "Unexpected ablation bytes: " + ", ".join(mismatches)
                        if mismatches
                        else ""
                    ),
                )
                command_results.append(integrity_result)
                replay_failed = not integrity_result.passed
            if not replay_failed:
                for phase, commands in (
                    ("build", self.build_commands),
                    ("smoke", self.smoke_commands),
                ):
                    for spec in commands:
                        command_result = self._run_command(
                            spec, phase=phase, cwd=variant_root
                        )
                        command_results.append(command_result)
                        if not command_result.passed:
                            replay_failed = True
                            break
                    if replay_failed:
                        break
            ref_name = f"{ABLATION_REF_PREFIX}{run_id}/{module.module_id}"
            self._git("update-ref", ref_name, variant_commit, "0" * 40)
            results.append(
                AblationVariantResult(
                    module=module.module_id,
                    action=(
                        "keep_module_dependency_closure_and_clean_build"
                        if len(retained_modules) > 1
                        else "keep_only_module_and_clean_build"
                        if module.requires_core_rebuild
                        else "keep_only_module_and_resource_validate"
                    ),
                    source_commit=variant_commit,
                    omitted_change_ids=tuple(omitted),
                    replayed_change_ids=tuple(replayed),
                    commands=tuple(command_results),
                    passed=not replay_failed,
                    worktree=variant_root,
                    retained_modules=retained_modules,
                )
            )

        report = {
            "schema_version": 2,
            "ablation_method": "keep_one_changed_module",
            "ablation_run_id": run_id,
            "retry_of": base_run_id if retry_index else None,
            "baseline_source_commit": baseline,
            "full_source_commit": accepted,
            "variants": [
                {
                    "module": item.module,
                    "action": item.action,
                    "source_commit": item.source_commit,
                    "omitted_change_ids": list(item.omitted_change_ids),
                    "replayed_change_ids": list(item.replayed_change_ids),
                    "retained_modules": list(item.retained_modules),
                    "independently_identifiable": item.independently_identifiable,
                    "passed": item.passed,
                    "worktree": str(item.worktree) if item.worktree else None,
                    "commands": [
                        asdict(command) | {"passed": command.passed}
                        for command in item.commands
                    ],
                }
                for item in results
            ],
        }
        self._write_json(output_root / "ablation-report.json", report)
        return tuple(results)

    def training_cache_decision(
        self,
        cache_path: Path | str,
        provenance: Mapping[str, Any],
    ) -> TrainingCacheDecision:
        commit = self.accepted_commit()
        fingerprint = _canonical_hash(provenance)
        path = Path(cache_path)
        if not path.is_file():
            return TrainingCacheDecision(False, commit, fingerprint, "cache_missing")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return TrainingCacheDecision(False, commit, fingerprint, "cache_invalid")
        if value.get("source_commit") != commit:
            return TrainingCacheDecision(
                False, commit, fingerprint, "accepted_source_changed"
            )
        if value.get("provenance_sha256") != fingerprint:
            return TrainingCacheDecision(
                False, commit, fingerprint, "training_provenance_changed"
            )
        return TrainingCacheDecision(
            True,
            commit,
            fingerprint,
            "accepted_source_and_training_provenance_unchanged",
            str(value.get("evidence_ref") or "") or None,
        )

    def record_training_cache(
        self,
        cache_path: Path | str,
        provenance: Mapping[str, Any],
        *,
        evidence_ref: str,
    ) -> Path:
        path = Path(cache_path)
        self._write_json(
            path,
            {
                "schema_version": 1,
                "source_commit": self.accepted_commit(),
                "provenance_sha256": _canonical_hash(provenance),
                "provenance": dict(provenance),
                "evidence_ref": str(evidence_ref),
            },
        )
        return path

    def runtime_package_root(self, validation: ValidationResult) -> Path:
        """Return the clean-built Pi coding-agent package for task evaluation."""

        if not validation.passed:
            raise PiSourceEvolutionError("source validation did not pass")
        worktree = (
            self.worktrees
            / "build"
            / validation.candidate_id
            / f"attempt-{validation.attempt:02d}"
        )
        package = worktree / "packages/coding-agent"
        cli = package / "dist/cli.js"
        if not cli.is_file():
            raise PiSourceEvolutionError(
                f"validated Pi runtime package is missing {cli}"
            )
        return package

    def _run_command(
        self, spec: CommandSpec, *, phase: str, cwd: Path
    ) -> CommandResult:
        env = os.environ.copy()
        env.update(self.environment)
        resolved_argv = _resolve_command_argv(spec.argv, env)
        started = time.monotonic()
        try:
            completed = subprocess.run(
                resolved_argv,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=spec.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                phase=phase,
                name=spec.name,
                argv=spec.argv,
                returncode=None,
                timed_out=True,
                duration_seconds=time.monotonic() - started,
                stdout_tail=_tail(exc.stdout if isinstance(exc.stdout, str) else ""),
                stderr_tail=_tail(exc.stderr if isinstance(exc.stderr, str) else ""),
            )
        return CommandResult(
            phase=phase,
            name=spec.name,
            argv=spec.argv,
            returncode=completed.returncode,
            timed_out=False,
            duration_seconds=time.monotonic() - started,
            stdout_tail=_tail(completed.stdout),
            stderr_tail=_tail(completed.stderr),
        )

    @staticmethod
    def _tree_sha256(root: Path) -> str:
        digest = hashlib.sha256()
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = path.relative_to(root).as_posix().encode("utf-8")
            digest.update(len(rel).to_bytes(8, "big"))
            digest.update(rel)
            data = path.read_bytes()
            digest.update(len(data).to_bytes(8, "big"))
            digest.update(data)
        return digest.hexdigest()

    @staticmethod
    def _render_feedback(report: Mapping[str, Any]) -> str:
        lines = [
            "# Independent Pi candidate validation verdict",
            "",
            "This archived report is not returned to the Meta-agent as a repair "
            "turn. The candidate failed the external verdict after its required "
            "in-sandbox self-check and is rejected.",
            "",
            f"- Candidate: `{report['candidate_id']}`",
            f"- Attempt: `{report['attempt']}`",
            f"- Source commit: `{report['source_commit']}`",
            f"- Failed phase: `{report['failed_phase']}`",
            f"- Changed paths: `{', '.join(report['changed_paths'])}`",
            "",
            "The accepted source remains unchanged. Generated `dist/**` output is "
            "never part of the submitted candidate.",
        ]
        for command in report["commands"]:
            if command["passed"]:
                continue
            lines.extend(
                [
                    "",
                    f"## {command['phase']}: {command['name']}",
                    "",
                    f"- Exit code: `{command['returncode']}`",
                    f"- Timed out: `{command['timed_out']}`",
                    f"- Command: `{' '.join(command['argv'])}`",
                    "",
                    "### stdout (tail)",
                    "",
                    "```text",
                    command["stdout_tail"],
                    "```",
                    "",
                    "### stderr (tail)",
                    "",
                    "```text",
                    command["stderr_tail"],
                    "```",
                ]
            )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _write_json(path: Path, value: Mapping[str, Any]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
        return path

    def _update_candidate_record(self, candidate_id: str, **updates: Any) -> None:
        path = self.records / candidate_id / "candidate.json"
        value = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        value.update(updates)
        self._write_json(path, value)


def default_pi_0821_commands() -> (
    tuple[tuple[CommandSpec, ...], tuple[CommandSpec, ...]]
):
    """Controller-owned Node build/smoke defaults for the pinned Pi source."""

    build = (
        CommandSpec("install", ("npm", "ci", "--ignore-scripts"), 1200),
        CommandSpec("build-offline", ("npm", "run", "build:offline"), 1800),
    )
    smoke = (
        CommandSpec(
            "pi-version",
            ("node", "packages/coding-agent/dist/cli.js", "--version"),
            60,
        ),
    )
    return build, smoke
