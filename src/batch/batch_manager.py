"""Functionality for managing OpenAI batch operations."""

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.batch.batch_generator import generate_batch_requests
from src.batch.batch_tracker import BatchTracker
from src.batch.logger import batch_logger
from src.batch.schemas import BatchMetadata
from src.config import config


class BatchManager:
    """Manages OpenAI batch operations."""

    def __init__(self) -> None:
        """Initialize the batch manager."""
        self.client = OpenAI()
        self.tracker = BatchTracker()

    async def create_batch(
        self,
        metric_id: str,
        exercises: List[Dict[str, Any]],
        techniques: List[str],
        metrics_file_name: str,
    ) -> BatchMetadata:
        """Create a new batch job for a metric.

        Args:
            metric_id: ID of the metric to evaluate
            exercises: List of exercise data
            techniques: List of technique IDs to use
            metrics_file_name: Name of the metrics file (e.g., 'metrics_002')

        Returns:
            Metadata for the created batch

        Raises:
            ValueError: If batch creation fails
        """
        batch_logger.info(
            f"Creating batch for metric {metric_id} with {len(exercises)} exercises "
            f"and {len(techniques)} techniques"
        )

        # Create temporary file for batch requests
        with tempfile.NamedTemporaryFile(mode="w+", suffix=".jsonl", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)

            try:
                # Generate batch requests
                request_count = await generate_batch_requests(
                    metric_id=metric_id,
                    exercises=exercises,
                    techniques=techniques,
                    output_path=tmp_path,
                    metrics_file_name=metrics_file_name,
                )

                if request_count == 0:
                    raise ValueError("No valid requests generated for batch")

                # Upload file to OpenAI
                batch_logger.info("Uploading batch file to OpenAI")
                with open(tmp_path, "rb") as f:
                    file_obj = self.client.files.create(file=f, purpose="batch")

                # Create batch
                batch_logger.info(f"Creating batch with file {file_obj.id}")
                batch = self.client.batches.create(
                    input_file_id=file_obj.id,
                    endpoint="/v1/chat/completions",
                    completion_window="24h",
                )

                # Create metadata
                metadata = BatchMetadata(
                    batch_id=batch.id,
                    metric_id=metric_id,
                    model=techniques[0].split("/")[-1],  # Use first technique's model
                    status=batch.status,
                    input_file_id=file_obj.id,
                    created_at=datetime.fromtimestamp(batch.created_at),
                    request_counts={"total": request_count, "completed": 0, "failed": 0},
                    technique_ids=techniques,
                )

                # Track the batch
                await self.tracker.add_batch(metadata)

                return metadata

            except Exception as e:
                batch_logger.error(f"Failed to create batch: {str(e)}")
                raise ValueError(f"Failed to create batch: {str(e)}")

            finally:
                # Clean up temp file
                tmp_path.unlink(missing_ok=True)

    async def check_status(self, batch_id: str) -> Optional[BatchMetadata]:
        """Check the status of a batch.

        Args:
            batch_id: ID of the batch to check

        Returns:
            Updated BatchMetadata if found, None otherwise
        """
        batch_logger.info(f"Checking status of batch {batch_id}")

        try:
            # Get current metadata
            metadata = await self.tracker.get_batch(batch_id)
            if not metadata:
                return None

            # Get batch from OpenAI
            batch = self.client.batches.retrieve(batch_id)

            # Update status and counts
            await self.tracker.update_status(
                batch_id=batch_id,
                status=batch.status,
                output_file_id=batch.output_file_id,
                error_file_id=batch.error_file_id,
                completed_at=(
                    datetime.fromtimestamp(batch.completed_at) if batch.completed_at else None
                ),
                request_counts=batch.request_counts,
            )

            return await self.tracker.get_batch(batch_id)

        except Exception as e:
            batch_logger.error(f"Failed to check batch status: {str(e)}")
            return None

    async def fetch_results(self, batch_id: str) -> Optional[Path]:
        """Fetch results for a completed batch.

        Args:
            batch_id: ID of the batch to fetch results for

        Returns:
            Path to results file if successful, None otherwise
        """
        batch_logger.info(f"Fetching results for batch {batch_id}")

        try:
            # Get batch metadata
            metadata = await self.tracker.get_batch(batch_id)
            if not metadata:
                return None

            if metadata.status != "completed":
                batch_logger.warning(
                    f"Batch {batch_id} is not completed (status: {metadata.status})"
                )
                return None

            if not metadata.output_file_id:
                batch_logger.error(f"No output file ID for completed batch {batch_id}")
                return None

            # Create results directory
            results_dir = Path("output") / "batch_results"
            results_dir.mkdir(parents=True, exist_ok=True)

            # Download results
            output_path = results_dir / f"{batch_id}_results.jsonl"
            response = self.client.files.content(metadata.output_file_id)

            with open(output_path, "wb") as f:
                f.write(response.read())

            batch_logger.info(f"Saved batch results to {output_path}")
            return output_path

        except Exception as e:
            batch_logger.error(f"Failed to fetch batch results: {str(e)}")
            return None

    async def list_batches(
        self, status: Optional[str] = None, metric_id: Optional[str] = None
    ) -> List[BatchMetadata]:
        """List all tracked batches, optionally filtered.

        Args:
            status: Optional status to filter by
            metric_id: Optional metric ID to filter by

        Returns:
            List of matching BatchMetadata objects
        """
        return await self.tracker.list_batches(status=status, metric_id=metric_id)
