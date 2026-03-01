"""Core orchestration logic for synthetic SFT data generation."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from src.checkpoint import CheckpointManager
from src.chunker import iter_document_chunks
from src.client import LLMClient
from src.config import AppConfig
from src.filters import QualityFilter
from src.formatters import DatasetWriter
from src.loader import iter_domain_documents
from src.parser import ResponseParser
from src.prompt_manager import PromptManager
from src.schemas import CheckpointState, GeneratedSample, TextChunk

LOGGER = logging.getLogger(__name__)


@dataclass
class ChunkResult:
    chunk_id: str
    samples: list[GeneratedSample]
    failed_tasks: int


@dataclass
class GenerationStats:
    processed_chunks: int = 0
    skipped_chunks: int = 0
    generated_samples: int = 0
    accepted_samples: int = 0
    filtered_samples: int = 0
    failed_chunks: int = 0


async def _process_chunk(
    *,
    chunk: TextChunk,
    config: AppConfig,
    prompt_manager: PromptManager,
    client: LLMClient,
    parser: ResponseParser,
) -> ChunkResult:
    all_samples: list[GeneratedSample] = []
    failed_tasks = 0

    for task_type in config.generation.task_types:
        try:
            prompt = prompt_manager.render(
                task_type=task_type,
                chunk_text=chunk.text,
                metadata=chunk.metadata,
                n_samples=config.generation.samples_per_chunk,
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
            )
            response = await client.generate(prompt=prompt)
            parsed = parser.parse(
                task_type=task_type,
                response_text=response,
                chunk=chunk,
                expected_count=config.generation.samples_per_chunk,
            )
            all_samples.extend(parsed)
        except Exception as exc:  # noqa: BLE001
            failed_tasks += 1
            LOGGER.warning(
                "Chunk %s task %s failed: %s",
                chunk.chunk_id,
                task_type,
                exc,
            )

    return ChunkResult(
        chunk_id=chunk.chunk_id,
        samples=all_samples,
        failed_tasks=failed_tasks,
    )


def _checkpoint_state(
    *,
    processed_chunk_ids: set[str],
    failed_chunk_ids: set[str],
    stats: GenerationStats,
) -> CheckpointState:
    return CheckpointState(
        processed_chunk_ids=sorted(processed_chunk_ids),
        failed_chunk_ids=sorted(failed_chunk_ids),
        generated_samples=stats.generated_samples,
        accepted_samples=stats.accepted_samples,
        filtered_samples=stats.filtered_samples,
        failed_chunks=stats.failed_chunks,
    )


def _writer_append_mode(
    output_path: Path,
    overwrite: bool,
    checkpoint_enabled: bool,
    loaded_state: CheckpointState,
) -> bool:
    if not output_path.exists():
        if checkpoint_enabled and loaded_state.processed_chunk_ids:
            raise FileNotFoundError(
                f"Checkpoint state exists but output file is missing: {output_path}. "
                "Set output.overwrite=true to start fresh or restore the output file."
            )
        return False
    if overwrite:
        return False
    if checkpoint_enabled and loaded_state.processed_chunk_ids:
        return True
    raise FileExistsError(
        f"Output file already exists: {output_path}. "
        "Use output.overwrite=true or enable checkpoint resume."
    )


def _drain_results(
    *,
    completed: Iterable[ChunkResult],
    quality_filter: QualityFilter,
    writer: DatasetWriter,
    stats: GenerationStats,
    processed_chunk_ids: set[str],
    failed_chunk_ids: set[str],
    task_types_count: int,
) -> None:
    for result in completed:
        stats.processed_chunks += 1
        stats.generated_samples += len(result.samples)

        accepted, filtered_count = quality_filter.filter_samples(result.samples)
        stats.accepted_samples += len(accepted)
        stats.filtered_samples += filtered_count

        for sample in accepted:
            writer.write(sample)

        if result.failed_tasks >= task_types_count:
            stats.failed_chunks += 1
            failed_chunk_ids.add(result.chunk_id)

        processed_chunk_ids.add(result.chunk_id)


async def generate_dataset(config: AppConfig) -> GenerationStats:
    output_path = Path(config.output.path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_manager: CheckpointManager | None = None
    loaded_state = CheckpointState()
    if config.checkpoint.enabled:
        checkpoint_manager = CheckpointManager(
            checkpoint_config=config.checkpoint,
            run_id=config.run_hash(),
        )
        if config.output.overwrite:
            checkpoint_manager.clear()
        else:
            loaded_state = checkpoint_manager.load()

    append_mode = _writer_append_mode(
        output_path=output_path,
        overwrite=config.output.overwrite,
        checkpoint_enabled=config.checkpoint.enabled,
        loaded_state=loaded_state,
    )

    prompt_manager = PromptManager(config.generation.prompt_dir)
    parser = ResponseParser()
    quality_filter = QualityFilter(config.quality)
    client = LLMClient(config.llm)
    writer = DatasetWriter(
        output_path=output_path,
        output_format=config.output.format,
        append=append_mode,
    )

    stats = GenerationStats(
        generated_samples=loaded_state.generated_samples,
        accepted_samples=loaded_state.accepted_samples,
        filtered_samples=loaded_state.filtered_samples,
        failed_chunks=loaded_state.failed_chunks,
    )
    processed_chunk_ids = set(loaded_state.processed_chunk_ids)
    failed_chunk_ids = set(loaded_state.failed_chunk_ids)

    buffer_limit = max(config.llm.concurrency * 2, 1)
    pending_tasks: set[asyncio.Task[ChunkResult]] = set()

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            transient=True,
        ) as progress:
            task_id = progress.add_task("Generating synthetic samples...", total=None)

            for document in iter_domain_documents(config.input):
                for chunk in iter_document_chunks(document, config.chunking):
                    if chunk.chunk_id in processed_chunk_ids:
                        stats.skipped_chunks += 1
                        continue

                    pending_tasks.add(
                        asyncio.create_task(
                            _process_chunk(
                                chunk=chunk,
                                config=config,
                                prompt_manager=prompt_manager,
                                client=client,
                                parser=parser,
                            )
                        )
                    )

                    if len(pending_tasks) >= buffer_limit:
                        done, pending_tasks = await asyncio.wait(
                            pending_tasks,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        completed_results: list[ChunkResult] = []
                        for done_task in done:
                            try:
                                completed_results.append(done_task.result())
                            except Exception as exc:  # noqa: BLE001
                                LOGGER.error("Chunk task crashed: %s", exc)
                                stats.failed_chunks += 1
                        _drain_results(
                            completed=completed_results,
                            quality_filter=quality_filter,
                            writer=writer,
                            stats=stats,
                            processed_chunk_ids=processed_chunk_ids,
                            failed_chunk_ids=failed_chunk_ids,
                            task_types_count=len(config.generation.task_types),
                        )
                        progress.advance(task_id, advance=len(completed_results))

                        if (
                            checkpoint_manager is not None
                            and stats.processed_chunks % config.checkpoint.save_every == 0
                            and stats.processed_chunks > 0
                        ):
                            checkpoint_manager.save(
                                _checkpoint_state(
                                    processed_chunk_ids=processed_chunk_ids,
                                    failed_chunk_ids=failed_chunk_ids,
                                    stats=stats,
                                )
                            )

            if pending_tasks:
                done, _ = await asyncio.wait(pending_tasks)
                completed_results = []
                for done_task in done:
                    try:
                        completed_results.append(done_task.result())
                    except Exception as exc:  # noqa: BLE001
                        LOGGER.error("Chunk task crashed: %s", exc)
                        stats.failed_chunks += 1

                _drain_results(
                    completed=completed_results,
                    quality_filter=quality_filter,
                    writer=writer,
                    stats=stats,
                    processed_chunk_ids=processed_chunk_ids,
                    failed_chunk_ids=failed_chunk_ids,
                    task_types_count=len(config.generation.task_types),
                )
                progress.advance(task_id, advance=len(completed_results))

        if checkpoint_manager is not None:
            checkpoint_manager.save(
                _checkpoint_state(
                    processed_chunk_ids=processed_chunk_ids,
                    failed_chunk_ids=failed_chunk_ids,
                    stats=stats,
                )
            )

    finally:
        writer.close()
        await client.aclose()

    return stats
