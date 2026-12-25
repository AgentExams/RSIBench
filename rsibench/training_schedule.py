"""Deterministic training-task schedules for RSI optimization steps."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainingStepBatch:
    step: int
    task_ids: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        value = asdict(self)
        value["task_ids"] = list(self.task_ids)
        return value


@dataclass(frozen=True)
class TrainingSchedule:
    train_task_ids: tuple[str, ...]
    requested_batch_size: int
    effective_batch_size: int
    num_steps: int
    train_rollouts_per_task: int
    shuffle_seed: int
    without_replacement_until_exhausted: bool
    steps: tuple[TrainingStepBatch, ...]

    @property
    def total_train_rollouts(self) -> int:
        return sum(len(batch.task_ids) for batch in self.steps) * int(
            self.train_rollouts_per_task
        )

    @property
    def effective_train_epochs(self) -> float:
        if not self.train_task_ids:
            return 0.0
        return (
            sum(len(batch.task_ids) for batch in self.steps)
            / len(self.train_task_ids)
        )

    def batch_for_step(self, step: int) -> list[str]:
        if step < 1 or step > len(self.steps):
            raise IndexError(f"training step {step} is outside 1..{len(self.steps)}")
        return list(self.steps[step - 1].task_ids)

    def to_json(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "version": 1,
            "train_task_ids": list(self.train_task_ids),
            "train_task_ids_sha256": _hash_json(list(self.train_task_ids)),
            "requested_batch_size": self.requested_batch_size,
            "effective_batch_size": self.effective_batch_size,
            "num_steps": self.num_steps,
            "train_rollouts_per_task": self.train_rollouts_per_task,
            "shuffle_seed": self.shuffle_seed,
            "without_replacement_until_exhausted": (
                self.without_replacement_until_exhausted
            ),
            "total_train_rollouts": self.total_train_rollouts,
            "effective_train_epochs": self.effective_train_epochs,
            "steps": [batch.to_json() for batch in self.steps],
        }
        value["schedule_sha256"] = _hash_json(value)
        return value

    def write(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_json(), ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return target


def generate_training_schedule(
    train_task_ids: list[str] | tuple[str, ...],
    *,
    train_batch_size: int,
    num_steps: int,
    train_rollouts_per_task: int = 1,
    shuffle_seed: int = 42,
    without_replacement_until_exhausted: bool = True,
) -> TrainingSchedule:
    """Build the complete training schedule before any model is called."""

    if train_batch_size < 1:
        raise ValueError("train_batch_size must be positive")
    if num_steps < 0:
        raise ValueError("num_steps must be non-negative")
    if train_rollouts_per_task < 1:
        raise ValueError("train_rollouts_per_task must be positive")

    canonical = tuple(sorted(str(task_id) for task_id in train_task_ids))
    if len(canonical) != len(set(canonical)):
        raise ValueError("training task ids must be unique")
    if num_steps and not canonical:
        raise ValueError("cannot schedule optimization steps without training tasks")

    effective_batch_size = min(train_batch_size, len(canonical)) if canonical else 0
    rng = random.Random(int(shuffle_seed))
    batches: list[TrainingStepBatch] = []

    if without_replacement_until_exhausted:
        remaining: list[str] = []
        for step in range(1, num_steps + 1):
            selected: list[str] = []
            deferred: list[str] = []
            while len(selected) < effective_batch_size:
                if not remaining:
                    remaining = list(canonical)
                    rng.shuffle(remaining)
                task_id = remaining.pop(0)
                if task_id in selected:
                    deferred.append(task_id)
                    continue
                selected.append(task_id)
            remaining.extend(deferred)
            batches.append(TrainingStepBatch(step=step, task_ids=tuple(selected)))
    else:
        for step in range(1, num_steps + 1):
            selected = (
                list(canonical)
                if effective_batch_size == len(canonical)
                else rng.sample(list(canonical), effective_batch_size)
            )
            batches.append(TrainingStepBatch(step=step, task_ids=tuple(selected)))

    return TrainingSchedule(
        train_task_ids=canonical,
        requested_batch_size=int(train_batch_size),
        effective_batch_size=effective_batch_size,
        num_steps=int(num_steps),
        train_rollouts_per_task=int(train_rollouts_per_task),
        shuffle_seed=int(shuffle_seed),
        without_replacement_until_exhausted=bool(
            without_replacement_until_exhausted
        ),
        steps=tuple(batches),
    )


def _hash_json(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
