"""Async OpenAI-compatible client wrapper with retries and concurrency limits."""

from __future__ import annotations

import asyncio
import logging
import random
import re
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from src.config import LLMConfig

LOGGER = logging.getLogger(__name__)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMClient:
    """Async client supporting OpenAI-compatible and local HF backends."""

    def __init__(self, config: LLMConfig):
        self._config = config
        self._semaphore = asyncio.Semaphore(config.concurrency)
        self._client: AsyncOpenAI | None = None
        self._hf_model: Any | None = None
        self._hf_tokenizer: Any | None = None

        if config.backend == "openai_compatible":
            self._client = AsyncOpenAI(
                base_url=config.base_url,
                api_key=config.api_key,
                timeout=float(config.timeout_seconds),
            )
        elif config.backend == "huggingface_local":
            self._initialize_huggingface_backend()
        else:
            raise ValueError(f"Unsupported llm.backend: {config.backend}")

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()

    async def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        messages = [
            {"role": "system", "content": system_prompt or self._config.system_prompt},
            {"role": "user", "content": prompt},
        ]

        async with self._semaphore:
            if self._config.backend == "openai_compatible":
                return await self._generate_openai_with_retries(messages=messages)
            return await self._generate_hf_with_retries(messages=messages)

    async def _generate_openai_with_retries(self, messages: list[dict[str, str]]) -> str:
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
                return await asyncio.to_thread(self._hf_generate_sync, messages)
            except Exception as exc:  # noqa: BLE001
                if attempt >= self._config.retries:
                    raise
                sleep_for = min(2**attempt, 30) + random.uniform(0.0, 0.25)
                LOGGER.warning(
                    "HF request failed (%s/%s): %s. Retrying in %.2fs.",
                    attempt + 1,
                    self._config.retries + 1,
                    type(exc).__name__,
                    sleep_for,
                )
                await asyncio.sleep(sleep_for)

        raise RuntimeError("HF request failed after retries")

    async def _chat_completion(
        self,
        messages: list[dict[str, str]],
        use_json_mode: bool,
    ) -> str:
        if self._client is None:
            raise RuntimeError("OpenAI-compatible backend not initialized")
        params: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": self._config.temperature,
            "max_tokens": self._config.max_tokens,
        }
        if self._config.top_p is not None:
            params["top_p"] = self._config.top_p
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

    def _initialize_huggingface_backend(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Hugging Face backend requires 'transformers' and 'torch'. "
                "Install dependencies from requirements.txt."
            ) from exc

        model_id = self._config.resolved_hf_model()
        tokenizer_kwargs: dict[str, Any] = {
            "trust_remote_code": self._config.hf_trust_remote_code,
            "use_fast": self._config.hf_use_fast_tokenizer,
        }
        self._hf_tokenizer = AutoTokenizer.from_pretrained(model_id, **tokenizer_kwargs)

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": self._config.hf_trust_remote_code,
        }
        device_map_value: Any = self._config.hf_device_map
        if device_map_value.startswith("cuda:"):
            device_map_value = {"": device_map_value}
        model_kwargs["device_map"] = device_map_value

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if self._config.hf_torch_dtype == "auto":
            model_kwargs["torch_dtype"] = "auto"
        else:
            model_kwargs["torch_dtype"] = dtype_map[self._config.hf_torch_dtype]

        if self._config.hf_load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    "4-bit loading requires bitsandbytes support from transformers."
                ) from exc

            if self._config.hf_torch_dtype == "bfloat16":
                compute_dtype = torch.bfloat16
            elif self._config.hf_torch_dtype == "float32":
                compute_dtype = torch.float32
            else:
                compute_dtype = torch.float16

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
            )

        self._hf_model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    def _hf_generate_sync(self, messages: list[dict[str, str]]) -> str:
        if self._hf_model is None or self._hf_tokenizer is None:
            raise RuntimeError("Hugging Face backend not initialized")

        text = self._build_hf_prompt(messages)
        model_inputs = self._hf_tokenizer([text], return_tensors="pt")
        model_inputs = self._move_inputs_to_model_device(model_inputs)

        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self._config.max_tokens,
        }
        if self._config.temperature > 0:
            generate_kwargs["do_sample"] = True
            generate_kwargs["temperature"] = self._config.temperature
            if self._config.top_p is not None:
                generate_kwargs["top_p"] = self._config.top_p
            if self._config.top_k is not None:
                generate_kwargs["top_k"] = self._config.top_k
        else:
            generate_kwargs["do_sample"] = False

        generated_ids = self._hf_model.generate(**model_inputs, **generate_kwargs)
        input_length = model_inputs["input_ids"].shape[1]
        output_ids = generated_ids[0][input_length:]
        content = self._hf_tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        return self._strip_thinking_block(content)

    def _build_hf_prompt(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self._hf_tokenizer, "apply_chat_template"):
            kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if self._config.hf_enable_thinking is not None:
                kwargs["enable_thinking"] = self._config.hf_enable_thinking
            try:
                return self._hf_tokenizer.apply_chat_template(messages, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                return self._hf_tokenizer.apply_chat_template(messages, **kwargs)

        # Fallback if tokenizer has no chat template.
        lines: list[str] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            lines.append(f"{role}: {content}")
        lines.append("assistant:")
        return "\n".join(lines)

    def _move_inputs_to_model_device(self, model_inputs: Any) -> Any:
        try:
            return model_inputs.to(self._hf_model.device)
        except Exception:  # noqa: BLE001
            return model_inputs

    @staticmethod
    def _strip_thinking_block(text: str) -> str:
        cleaned = _THINK_BLOCK_RE.sub("", text)
        return cleaned.strip()
