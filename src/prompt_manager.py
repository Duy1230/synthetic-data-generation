"""Prompt template loading and rendering."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound

from src.schemas import TaskType


class PromptManager:
    """Loads Jinja2 templates from disk and renders task prompts."""

    def __init__(self, prompt_dir: str | Path):
        self.prompt_dir = Path(prompt_dir)
        if not self.prompt_dir.exists():
            raise FileNotFoundError(f"Prompt directory not found: {self.prompt_dir}")
        self.seed_dir = self.prompt_dir / "seeds"

        self._env = Environment(
            loader=FileSystemLoader(str(self.prompt_dir)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
            undefined=StrictUndefined,
        )

    def _resolve_template_name(self, task_type: TaskType, subtype: str = "general") -> str:
        subtype_clean = subtype.strip() or "general"
        nested_path = self.prompt_dir / task_type / f"{subtype_clean}.j2"
        if nested_path.exists():
            return f"{task_type}/{subtype_clean}.j2"

        if subtype_clean == "general":
            fallback = self.prompt_dir / f"{task_type}.j2"
            if fallback.exists():
                return f"{task_type}.j2"
        else:
            fallback = self.prompt_dir / f"{task_type}.j2"
            if fallback.exists():
                return f"{task_type}.j2"

        raise FileNotFoundError(
            f"No template found for task '{task_type}' subtype '{subtype_clean}' "
            f"in {self.prompt_dir}"
        )

    def discover_subtypes(self, task_type: TaskType) -> list[str]:
        task_dir = self.prompt_dir / task_type
        if task_dir.exists() and task_dir.is_dir():
            subtypes = sorted(path.stem for path in task_dir.glob("*.j2"))
            if subtypes:
                return subtypes

        fallback = self.prompt_dir / f"{task_type}.j2"
        if fallback.exists():
            return ["general"]

        return []

    def load_seeds(self, task_type: TaskType, subtype: str) -> list[dict[str, Any]]:
        if not self.seed_dir.exists():
            return []

        subtype_clean = subtype.strip() or "general"
        seed_path = self.seed_dir / f"{task_type}_{subtype_clean}.json"
        if not seed_path.exists():
            return []

        with seed_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)

        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        return []

    def render_template(self, template_name: str, **kwargs: object) -> str:
        try:
            template = self._env.get_template(template_name)
        except TemplateNotFound as exc:
            raise FileNotFoundError(
                f"Template file '{template_name}' not found in {self.prompt_dir}"
            ) from exc
        return template.render(**kwargs).strip()

    def render(self, task_type: TaskType, subtype: str = "general", **kwargs: object) -> str:
        template_name = self._resolve_template_name(task_type=task_type, subtype=subtype)
        seed_examples = kwargs.pop("seed_examples", None)
        if seed_examples is None:
            seed_examples = self.load_seeds(task_type=task_type, subtype=subtype)
        kwargs["seed_examples"] = seed_examples
        kwargs["subtype"] = subtype
        return self.render_template(template_name=template_name, **kwargs)

    def render_quality(self, template_stem: str, **kwargs: object) -> str:
        return self.render_template(template_name=f"quality/{template_stem}.j2", **kwargs)

    def available_templates(self) -> list[str]:
        templates: list[str] = []
        templates.extend(path.name for path in self.prompt_dir.glob("*.j2"))
        for task_dir in sorted(path for path in self.prompt_dir.iterdir() if path.is_dir()):
            if task_dir.name in {"seeds", "quality"}:
                continue
            templates.extend(
                f"{task_dir.name}/{path.name}" for path in sorted(task_dir.glob("*.j2"))
            )
        return sorted(templates)
