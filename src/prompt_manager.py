"""Prompt template loading and rendering."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, TemplateNotFound

from src.schemas import TaskType


class PromptManager:
    """Loads Jinja2 templates from disk and renders task prompts."""

    def __init__(self, prompt_dir: str | Path):
        self.prompt_dir = Path(prompt_dir)
        if not self.prompt_dir.exists():
            raise FileNotFoundError(f"Prompt directory not found: {self.prompt_dir}")

        self._env = Environment(
            loader=FileSystemLoader(str(self.prompt_dir)),
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
            undefined=StrictUndefined,
        )

    def render(self, task_type: TaskType, **kwargs: object) -> str:
        template_name = f"{task_type}.j2"
        try:
            template = self._env.get_template(template_name)
        except TemplateNotFound as exc:
            raise FileNotFoundError(
                f"Template file '{template_name}' not found in {self.prompt_dir}"
            ) from exc
        return template.render(**kwargs).strip()

    def available_templates(self) -> list[str]:
        return sorted([path.name for path in self.prompt_dir.glob("*.j2")])
