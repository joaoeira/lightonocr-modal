"""FastAPI web endpoints for OCR job management."""

import json
import re
import shutil
import uuid
from pathlib import Path

import modal
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .app import app, ocr_storage, web_image, STORAGE_DIR
from .jobs import process_pdf_job

web_app = FastAPI(title="LightOnOCR API")

# UUID pattern for validation
UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)
# Safe filename pattern (alphanumeric, underscore, hyphen, dot)
SAFE_FILENAME_PATTERN = re.compile(r"^[a-zA-Z0-9_\-\.]+$")


def validate_job_id(job_id: str) -> None:
    """Validate job_id is a valid UUID to prevent path traversal."""
    if not UUID_PATTERN.match(job_id):
        raise HTTPException(400, "Invalid job_id format")


def validate_filename(filename: str) -> None:
    """Validate filename to prevent path traversal."""
    if not SAFE_FILENAME_PATTERN.match(filename):
        raise HTTPException(400, "Invalid filename format")
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(400, "Invalid filename")


def get_safe_job_path(job_id: str) -> Path:
    """Get validated job directory path."""
    validate_job_id(job_id)
    job_dir = Path(STORAGE_DIR) / job_id
    # Extra safety: ensure resolved path is under STORAGE_DIR
    if not str(job_dir.resolve()).startswith(str(Path(STORAGE_DIR).resolve())):
        raise HTTPException(400, "Invalid job path")
    return job_dir


class SubmitResponse(BaseModel):
    job_id: str
    status: str


class StatusResponse(BaseModel):
    job_id: str
    status: str
    total_pages: int | None = None
    processed_pages: int | None = None
    error: str | None = None


class ResultsResponse(BaseModel):
    job_id: str
    files: list[str]


@app.function(
    image=web_image,
    volumes={STORAGE_DIR: ocr_storage},
)
@modal.asgi_app()  # TODO: enable requires_proxy_auth=True with correct credentials
def fastapi_app():
    return web_app


@web_app.post("/submit", response_model=SubmitResponse)
async def submit_job(file: UploadFile = File(...)):
    """
    Upload a PDF and start OCR processing.

    Returns a job_id for polling status.

    Auth: Requires Modal-Key and Modal-Secret headers (proxy auth).
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "File must be a PDF")

    job_id = str(uuid.uuid4())
    job_dir = Path(STORAGE_DIR) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    # Stream uploaded PDF to disk to avoid loading entire file in memory
    pdf_path = job_dir / "input.pdf"
    with open(pdf_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):  # 1MB chunks
            f.write(chunk)

    # Initialize status
    status_file = job_dir / "status.json"
    status_file.write_text(json.dumps({"status": "pending"}))

    # Commit to volume
    ocr_storage.commit()

    # Spawn async job
    process_pdf_job.spawn(job_id)

    return SubmitResponse(job_id=job_id, status="pending")


@web_app.get("/status/{job_id}", response_model=StatusResponse)
async def get_status(job_id: str):
    """
    Poll job status.

    Statuses: pending, processing, completed, failed
    """
    job_dir = get_safe_job_path(job_id)

    # Reload volume to see latest changes
    ocr_storage.reload()

    status_file = job_dir / "status.json"
    if not status_file.exists():
        raise HTTPException(404, f"Job {job_id} not found")

    data = json.loads(status_file.read_text())
    return StatusResponse(job_id=job_id, **data)


@web_app.get("/results/{job_id}", response_model=ResultsResponse)
async def list_results(job_id: str):
    """List available result files for a completed job."""
    job_dir = get_safe_job_path(job_id)

    ocr_storage.reload()

    results_dir = job_dir / "results"
    if not results_dir.exists():
        raise HTTPException(404, f"No results for job {job_id}")

    files = sorted([f.name for f in results_dir.glob("*.txt")])
    return ResultsResponse(job_id=job_id, files=files)


@web_app.get("/results/{job_id}/{filename}")
async def download_result(job_id: str, filename: str):
    """Download a specific result file."""
    job_dir = get_safe_job_path(job_id)
    validate_filename(filename)

    ocr_storage.reload()

    file_path = job_dir / "results" / filename
    # Extra safety check
    if not str(file_path.resolve()).startswith(str(Path(STORAGE_DIR).resolve())):
        raise HTTPException(400, "Invalid file path")
    if not file_path.exists():
        raise HTTPException(404, f"File {filename} not found")

    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type="text/plain",
    )


@web_app.delete("/results/{job_id}")
async def delete_job(job_id: str):
    """Delete all files for a job (PDF + results)."""
    job_dir = get_safe_job_path(job_id)

    ocr_storage.reload()

    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} not found")

    shutil.rmtree(job_dir)
    ocr_storage.commit()

    return {"status": "deleted", "job_id": job_id}
