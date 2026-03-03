"""Async OpenAI-compatible client wrapper with retries and concurrency limits."""

from __future__ import annotations

import asyncio
import logging
import random
import re
import socket
from urllib.parse import urlparse
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from src.config import (
    HFTorchDType,
    LLMAutoPreference,
    LLMConfig,
    LLMProvider,
)

LOGGER = logging.getLogger(__name__)
_THINK_BLOCK_PATTERN = re.compile(
    r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMClient:
    """Client supporting API and local HF checkpoint backends."""

    def __init__(self, config: LLMConfig):
        self._config = config
        self._semaphore = asyncio.Semaphore(config.concurrency)
        self._provider = config.provider
        self._client: AsyncOpenAI | None = None
        self._hf_tokenizer: Any = None
        self._hf_model: Any = None
        self._hf_lock = asyncio.Lock()

        self._initialize_provider()

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()

    async def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = [
            {"role": "system", "content": system_prompt or self._config.system_prompt},
            {"role": "user", "content": prompt},
        ]

        async with self._semaphore:
            if self._provider == LLMProvider.HF_TRANSFORMERS:
                return await self._generate_hf_with_retries(messages=messages)
            return await self._generate_with_retries(messages=messages)

    def _initialize_provider(self) -> None:
        if self._provider == LLMProvider.OPENAI_COMPATIBLE:
            self._initialize_openai_backend(strict_preflight=True)
            return
        if self._provider == LLMProvider.HF_TRANSFORMERS:
            self._initialize_hf_backend()
            return
        if self._provider == LLMProvider.AUTO:
            self._initialize_auto_provider()
            return
        raise ValueError(f"Unsupported llm.provider: {self._provider}")

    def _initialize_auto_provider(self) -> None:
        if self._config.auto_preference == LLMAutoPreference.OPENAI_COMPATIBLE:
            candidates = [LLMProvider.OPENAI_COMPATIBLE, LLMProvider.HF_TRANSFORMERS]
        else:
            candidates = [LLMProvider.HF_TRANSFORMERS, LLMProvider.OPENAI_COMPATIBLE]

        errors: dict[str, str] = {}
        for candidate in candidates:
            try:
                if candidate == LLMProvider.OPENAI_COMPATIBLE:
                    self._initialize_openai_backend(strict_preflight=True)
                else:
                    self._initialize_hf_backend()
                self._provider = candidate
                LOGGER.info(
                    "Selected llm.provider=%s (auto preference=%s)",
                    self._provider.value,
                    self._config.auto_preference.value,
                )
                return
            except Exception as exc:  # noqa: BLE001
                errors[candidate.value] = str(exc)
                self._client = None
                self._hf_model = None
                self._hf_tokenizer = None

        error_lines = "\n".join(f"- {name}: {reason}" for name, reason in errors.items())
        raise RuntimeError(
            "Unable to initialize any LLM backend in auto mode. "
            "Tried providers in order:\n"
            f"{error_lines}\n"
            "Set `llm.provider` explicitly or use `--llm-method`."
        )

    def _initialize_openai_backend(self, *, strict_preflight: bool) -> None:
        if (
            strict_preflight
            and self._config.preflight_check
            and not self._is_openai_endpoint_reachable()
        ):
            raise RuntimeError(
                "OpenAI-compatible endpoint is unreachable at "
                f"{self._config.base_url}. Start your server, set "
                "`llm.provider: hf_transformers`, or use `--llm-method`."
            )
        self._client = AsyncOpenAI(
            base_url=self._config.base_url,
            api_key=self._config.api_key,
            timeout=float(self._config.timeout_seconds),
        )

    def _initialize_hf_backend(self) -> None:
        self._load_hf_backend()

    def _is_openai_endpoint_reachable(self) -> bool:
        parsed = urlparse(self._config.base_url)
        host = parsed.hostname
        if not host:
            return False
        if parsed.port is not None:
            port = parsed.port
        else:
            port = 443 if parsed.scheme == "https" else 80

        try:
            with socket.create_connection(
                (host, port),
                timeout=float(self._config.preflight_timeout_seconds),
            ):
                return True
        except OSError:
            return False

    async def _generate_with_retries(self, messages: list[dict[str, str]]) -> str:
        use_json_mode = self._config.json_mode
        for attempt in range(self._config.retries + 1):
            try:
                return await self._chat_completion(
                    messages=messages,
                    use_json_mode=use_json_mode,
                )
            except Exception as exc:  # noqa: BLE001
                if use_json_mode and self._looks_like_json_mode_error(exc):
                    LOGGER.warning(
                        "JSON mode unsupported by backend; retrying without response_format"
                    )
                    use_json_mode = False
                    continue

                if attempt >= self._config.retries or not self._is_retryable(exc):
                    raise

                sleep_for = min(2**attempt, 30) + random.uniform(0.0, 0.25)
                LOGGER.warning(
                    "LLM request failed (%s/%s): %s. Retrying in %.2fs.",
                    attempt + 1,
                    self._config.retries + 1,
                    type(exc).__name__,
                    sleep_for,
                )
                await asyncio.sleep(sleep_for)

        raise RuntimeError("LLM request failed after retries")

    async def _generate_hf_with_retries(self, messages: list[dict[str, str]]) -> str:
        for attempt in range(self._config.retries + 1):
            try:
                async with self._hf_lock:
                    return await asyncio.to_thread(self._generate_hf_sync, messages)
            except Exception as exc:  # noqa: BLE001
                if attempt >= self._config.retries:
                    raise
                sleep_for = min(2**attempt, 30) + random.uniform(0.0, 0.25)
                LOGGER.warning(
                    "Local HF generation failed (%s/%s): %s. Retrying in %.2fs.",
                    attempt + 1,
                    self._config.retries + 1,
                    type(exc).__name__,
                    sleep_for,
                )
                await asyncio.sleep(sleep_for)

        raise RuntimeError("Local HF generation failed after retries")

    async def _chat_completion(
        self,
        messages: list[dict[str, str]],
        use_json_mode: bool,
    ) -> str:
        if self._client is None:
            raise RuntimeError("OpenAI-compatible client is not initialized")
        params: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
            "top_p": self._config.top_p,
        }
        if use_json_mode:
            params["response_format"] = {"type": "json_object"}

        response = await self._client.chat.completions.create(**params)
        if not response.choices:
            return ""

        message = response.choices[0].message
        content = message.content or ""
        if isinstance(content, str):
            return content.strip()

        # Some backends may return structured content chunks.
        if isinstance(content, list):
            values: list[str] = []
            for item in content:
                if isinstance(item, str):
                    values.append(item)
                    continue
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    values.append(item["text"])
            return "\n".join(values).strip()

        return str(content).strip()

    def _load_hf_backend(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "hf_transformers backend requires 'transformers' and 'torch' packages"
            ) from exc

        model_ref = self._config.model
        tokenizer_kwargs: dict[str, Any] = {
            "trust_remote_code": self._config.hf_trust_remote_code,
        }
        if self._config.hf_cache_dir:
            tokenizer_kwargs["cache_dir"] = self._config.hf_cache_dir

        self._hf_tokenizer = AutoTokenizer.from_pretrained(
            model_ref, **tokenizer_kwargs)
        if (
            self._hf_tokenizer.pad_token_id is None
            and self._hf_tokenizer.eos_token_id is not None
        ):
            self._hf_tokenizer.pad_token = self._hf_tokenizer.eos_token

        model_kwargs: dict[str, Any] = dict(tokenizer_kwargs)
        model_kwargs["torch_dtype"] = self._resolve_torch_dtype(torch)
        if self._config.hf_device_map.strip():
            model_kwargs["device_map"] = self._config.hf_device_map

        self._hf_model = AutoModelForCausalLM.from_pretrained(
            model_ref, **model_kwargs)

    def _resolve_torch_dtype(self, torch_module: Any) -> Any:
        dtype = self._config.hf_torch_dtype
        if dtype == HFTorchDType.AUTO:
            return "auto"
        if dtype == HFTorchDType.FLOAT16:
            return torch_module.float16
        if dtype == HFTorchDType.BFLOAT16:
            return torch_module.bfloat16
        if dtype == HFTorchDType.FLOAT32:
            return torch_module.float32
        return "auto"

    def _generate_hf_sync(self, messages: list[dict[str, str]]) -> str:
        if self._hf_model is None or self._hf_tokenizer is None:
            raise RuntimeError("HF backend is not initialized")

        import torch

        apply_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self._config.hf_enable_thinking is not None:
            apply_kwargs["enable_thinking"] = self._config.hf_enable_thinking

        if hasattr(self._hf_tokenizer, "apply_chat_template"):
            try:
                rendered = self._hf_tokenizer.apply_chat_template(
                    messages, **apply_kwargs)
            except TypeError:
                apply_kwargs.pop("enable_thinking", None)
                rendered = self._hf_tokenizer.apply_chat_template(
                    messages, **apply_kwargs)
        else:
            rendered = "\n\n".join(
                f"{message['role'].upper()}: {message['content']}" for message in messages
            )

        model_inputs = self._hf_tokenizer([rendered], return_tensors="pt")
        try:
            model_inputs = model_inputs.to(self._hf_model.device)
        except Exception:  # noqa: BLE001
            pass

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self._config.max_tokens,
        }
        if self._hf_tokenizer.eos_token_id is not None:
            generation_kwargs["pad_token_id"] = self._hf_tokenizer.eos_token_id

        if self._config.temperature <= 0:
            generation_kwargs["do_sample"] = False
        else:
            generation_kwargs["do_sample"] = True
            generation_kwargs["temperature"] = self._config.temperature
            generation_kwargs["top_p"] = self._config.top_p
            if self._config.top_k > 0:
                generation_kwargs["top_k"] = self._config.top_k

        with torch.no_grad():
            output_ids = self._hf_model.generate(
                **model_inputs, **generation_kwargs)

        generated_only = output_ids[0][model_inputs["input_ids"].shape[-1]:]
        content = self._hf_tokenizer.decode(
            generated_only, skip_special_tokens=True).strip()
        return self._normalize_hf_output(content)

    @staticmethod
    def _normalize_hf_output(content: str) -> str:
        cleaned = _THINK_BLOCK_PATTERN.sub("", content).strip()
        if "</think>" in cleaned:
            cleaned = cleaned.split("</think>", 1)[-1].strip()
        return cleaned

    @staticmethod
    def _looks_like_json_mode_error(exc: Exception) -> bool:
        message = str(exc).lower()
        return (
            "response_format" in message
            or "json mode" in message
            or "json_object" in message
            or "not supported" in message
        )

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        retryable_types = (
            APIConnectionError,
            APITimeoutError,
            RateLimitError,
            InternalServerError,
            TimeoutError,
            ConnectionError,
        )
        return isinstance(exc, retryable_types)
