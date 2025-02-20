"""Functionality for tracking batch jobs."""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.batch.logger import batch_logger
from src.batch.schemas import BatchMetadata
from src.utils.paths import get_project_root


class BatchTracker:
    """Tracks batch jobs and their metadata."""

    def __init__(self) -> None:
        """Initialize the batch tracker."""
        self.tracking_file = get_project_root() / "data" / "batch_tracker.json"
        self._ensure_tracking_file()

    def _ensure_tracking_file(self) -> None:
        """Ensure the tracking file exists with valid JSON."""
        if not self.tracking_file.exists():
            self.tracking_file.parent.mkdir(exist_ok=True)
            self._save_data({"batches": {}})

    def _load_data(self) -> Dict:
        """Load the current tracking data."""
        try:
            with open(self.tracking_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            batch_logger.error(f"Failed to load tracking data: {str(e)}")
            return {"batches": {}}

    def _save_data(self, data: Dict) -> None:
        """Save tracking data to file."""
        try:
            with open(self.tracking_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
        except Exception as e:
            batch_logger.error(f"Failed to save tracking data: {str(e)}")

    async def add_batch(self, metadata: BatchMetadata) -> None:
        """Add a new batch to tracking.

        Args:
            metadata: Batch metadata to add
        """
        batch_logger.info(f"Adding batch {metadata.batch_id} to tracker")
        data = self._load_data()
        data["batches"][metadata.batch_id] = metadata.model_dump(mode="json")
        self._save_data(data)

    async def update_status(
        self,
        batch_id: str,
        status: str,
        output_file_id: Optional[str] = None,
        error_file_id: Optional[str] = None,
        completed_at: Optional[datetime] = None,
        request_counts: Optional[Dict[str, int]] = None,
    ) -> None:
        """Update the status and related fields of a batch.

        Args:
            batch_id: ID of the batch to update
            status: New status
            output_file_id: Optional ID of output file
            error_file_id: Optional ID of error file
            completed_at: Optional completion timestamp
            request_counts: Optional updated request counts
        """
        batch_logger.info(f"Updating batch {batch_id} status to {status}")
        data = self._load_data()

        if batch_id not in data["batches"]:
            batch_logger.error(f"Batch {batch_id} not found in tracker")
            return

        batch_data = data["batches"][batch_id]
        batch_data["status"] = status

        if output_file_id:
            batch_data["output_file_id"] = output_file_id
        if error_file_id:
            batch_data["error_file_id"] = error_file_id
        if completed_at:
            batch_data["completed_at"] = completed_at.isoformat()
        if request_counts:
            batch_data["request_counts"] = request_counts

        self._save_data(data)

    async def get_batch(self, batch_id: str) -> Optional[BatchMetadata]:
        """Get metadata for a specific batch.

        Args:
            batch_id: ID of the batch to retrieve

        Returns:
            BatchMetadata if found, None otherwise
        """
        data = self._load_data()
        batch_data = data["batches"].get(batch_id)

        if not batch_data:
            batch_logger.warning(f"Batch {batch_id} not found in tracker")
            return None

        return BatchMetadata.model_validate(batch_data)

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
        data = self._load_data()
        batches = []

        for batch_data in data["batches"].values():
            if status and batch_data["status"] != status:
                continue
            if metric_id and batch_data["metric_id"] != metric_id:
                continue
            batches.append(BatchMetadata.model_validate(batch_data))

        return batches
