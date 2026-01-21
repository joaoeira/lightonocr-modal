"""Volume file operations utilities."""

from pathlib import Path
import json


def get_job_status(storage_dir: str, job_id: str) -> dict | None:
    """Read job status from volume."""
    status_file = Path(storage_dir) / job_id / "status.json"
    if status_file.exists():
        return json.loads(status_file.read_text())
    return None


def list_job_results(storage_dir: str, job_id: str) -> list[str]:
    """List result files for a job."""
    results_dir = Path(storage_dir) / job_id / "results"
    if results_dir.exists():
        return sorted([f.name for f in results_dir.glob("*.txt")])
    return []
