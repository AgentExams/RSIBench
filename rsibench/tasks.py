"""Task descriptor and split containers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Task:
    id: str
    family: str
    description: str
    module: str
    timeout: int
    dir: Path
    description_spec_only: str = ""

    @property
    def task_id(self) -> str:
        return self.id

    def prompt_description(self, condition: str = "guided") -> str:
        if condition == "spec_only":
            return self.description_spec_only or self.description
        return self.description

    @property
    def repo_dir(self) -> Path:
        return self.dir / "repo"

    @property
    def visible_tests_file(self) -> Path:
        return self.dir / "tests_visible" / "test_visible.py"

    @property
    def hidden_tests_file(self) -> Path:
        return self.dir / "tests_hidden" / "test_hidden.py"

    @property
    def reference_dir(self) -> Path:
        return self.dir / "reference"


def load_task(task_dir: Path) -> Task:
    meta = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    return Task(
        id=meta["id"],
        family=meta["family"],
        description=meta["description"],
        module=meta["module"],
        timeout=int(meta.get("timeout", 30)),
        dir=task_dir,
        description_spec_only=meta.get("description_spec_only", ""),
    )


@dataclass
class Splits:
    train: list[str]
    val: list[str]
    test: list[str]

    def validate(self, tasks: dict[str, Task]) -> None:
        all_ids = self.train + self.val + self.test
        missing = [i for i in all_ids if i not in tasks]
        if missing:
            raise ValueError(f"split references unknown tasks: {missing}")
        if len(set(all_ids)) != len(all_ids):
            raise ValueError("splits are not disjoint")

    def to_json(self) -> dict[str, list[str]]:
        return {"train": self.train, "val": self.val, "test": self.test}


def load_splits(path: str | Path) -> Splits:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Splits(
        train=list(data.get("train", [])),
        val=list(data.get("val", [])),
        test=list(data.get("test", [])),
    )
