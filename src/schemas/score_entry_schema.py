"""Schema for score entries."""

from typing import Any, Dict, NamedTuple, Optional, Union


class ScoreEntry(NamedTuple):
    """Represents a single score entry with its metadata."""

    raw_score: Any
    score_type: str  # Type of the score (e.g., 'int', 'float', 'str', 'bool')
    file_path: str
    exercise_id: str
    metric_id: str
    technique_id: str
    date: str  # Date extracted from student_id
    answer_type: str  # Type of exercise (numerical or radio_button)
    latency: Optional[float] = None  # Latency in seconds for LLM techniques
    run_timestamp: str = ""  # Timestamp of the evaluation run
    normalized_score: Optional[Union[int, float, str, bool]] = (
        None  # Normalized version of raw_score
    )
    student_id: str = ""  # Full student ID from dataset
    ai_solution_generated: bool = False  # Whether AI solution was generated (solution is not None)
    chosen: bool = True  # Whether the student chose this exercise
    forced_choice_with: Optional[str] = None  # UUID of related exercise if this was a forced choice

    def to_dict(self) -> Dict[str, Any]:
        """Convert the ScoreEntry to a dictionary with named fields.

        Returns:
            Dictionary representation of the ScoreEntry
        """
        return {
            "raw_score": self.raw_score,
            "score_type": self.score_type,
            "file_path": self.file_path,
            "exercise_id": self.exercise_id,
            "metric_id": self.metric_id,
            "technique_id": self.technique_id,
            "date": self.date,
            "answer_type": self.answer_type,
            "latency": self.latency,
            "run_timestamp": self.run_timestamp,
            "normalized_score": self.normalized_score,
            "student_id": self.student_id,
            "ai_solution_generated": self.ai_solution_generated,
            "chosen": self.chosen,
            "forced_choice_with": self.forced_choice_with,
        }
