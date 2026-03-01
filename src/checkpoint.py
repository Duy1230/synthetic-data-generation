"""Checkpoint persistence for resumable generation runs."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from src.config import CheckpointConfig
from src.schemas import CheckpointState

LOGGER = logging.getLogger(__name__)


class CheckpointManager:
    """Persists run state to disk and supports checkpoint resume."""

    def __init__(self, *, checkpoint_config: CheckpointConfig, run_id: str):
        self._config = checkpoint_config
        self._path = Path(checkpoint_config.dir) / f"{run_id}.json"
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> CheckpointState:
        if not self._path.exists():
            return CheckpointState()

        try:
            with self._path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            return CheckpointState.model_validate(payload)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Failed to load checkpoint (%s): %s", self._path, exc)
            return CheckpointState()

    def save(self, state: CheckpointState) -> None:
        tmp_path = self._path.with_suffix(f"{self._path.suffix}.tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(state.model_dump(), handle, ensure_ascii=False, indent=2)
        tmp_path.replace(self._path)

    def clear(self) -> None:
        if self._path.exists():
            self._path.unlink()
