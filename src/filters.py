"""Quality filtering and deduplication for generated samples."""

from __future__ import annotations

import hashlib
import re
from typing import Iterable

from datasketch import MinHash, MinHashLSH

from src.config import QualityConfig
from src.schemas import GeneratedSample

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


class QualityFilter:
    """Applies heuristic quality checks and optional near-duplicate filtering."""

    def __init__(self, quality_config: QualityConfig):
        self._config = quality_config
        self._num_perm = 128
        self._dedup_counter = 0
        self._seen_exact: set[str] = set()
        self._lsh: MinHashLSH | None = None
        if quality_config.dedup:
            self._lsh = MinHashLSH(
                threshold=quality_config.dedup_threshold,
                num_perm=self._num_perm,
            )

    def filter_samples(
        self,
        samples: Iterable[GeneratedSample],
    ) -> tuple[list[GeneratedSample], int]:
        accepted: list[GeneratedSample] = []
        filtered_count = 0

        for sample in samples:
            if not self._passes_basic_checks(sample):
                filtered_count += 1
                continue
            if self._is_duplicate(sample):
                filtered_count += 1
                continue
            accepted.append(sample)

        return accepted, filtered_count

    def _passes_basic_checks(self, sample: GeneratedSample) -> bool:
        instruction = sample.instruction.strip()
        output = sample.output.strip()
        if not instruction or not output:
            return False
        if (
            self._config.min_quality_score is not None
            and (
                sample.quality_score is None
                or sample.quality_score < self._config.min_quality_score
            )
        ):
            return False
        if len(instruction) < self._config.min_instruction_length:
            return False
        if len(output) < self._config.min_response_length:
            return False
        if len(output) > self._config.max_response_length:
            return False
        return True

    def _is_duplicate(self, sample: GeneratedSample) -> bool:
        if not self._config.dedup:
            return False

        canonical = sample.canonical_text().lower()
        exact_hash = hashlib.sha1(canonical.encode("utf-8")).hexdigest()
        if exact_hash in self._seen_exact:
            return True

        minhash = self._build_minhash(canonical)
        assert self._lsh is not None
        near_matches = self._lsh.query(minhash)
        if near_matches:
            return True

        self._seen_exact.add(exact_hash)
        key = f"s-{self._dedup_counter}"
        self._dedup_counter += 1
        self._lsh.insert(key, minhash)
        return False

    def _build_minhash(self, text: str) -> MinHash:
        minhash = MinHash(num_perm=self._num_perm)
        tokens = _TOKEN_PATTERN.findall(text)
        if not tokens:
            minhash.update(text.encode("utf-8"))
            return minhash

        for token in set(tokens):
            minhash.update(token.encode("utf-8"))
        return minhash
