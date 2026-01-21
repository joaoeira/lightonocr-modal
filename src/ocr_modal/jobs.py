"""Job orchestration logic for parallel OCR processing."""

import json
from pathlib import Path

import modal

from .app import app, ocr_storage, web_image, STORAGE_DIR
from .ocr import OCRWorker


@app.function(
    image=web_image,
    volumes={STORAGE_DIR: ocr_storage},
    timeout=60 * 60,  # 1 hour max for full job
)
def process_pdf_job(job_id: str, batch_size: int = 10) -> dict:
    """
    Orchestrate parallel OCR processing for a PDF.

    1. Count pages in PDF
    2. Split into batches of `batch_size` pages
    3. Process batches in parallel using .starmap()
    4. Update job status
    """
    import pypdfium2 as pdfium

    job_dir = Path(STORAGE_DIR) / job_id
    status_file = job_dir / "status.json"
    pdf_path = job_dir / "input.pdf"

    def write_status(status: str, **kwargs):
        """Write status to file without committing."""
        data = {"status": status, **kwargs}
        status_file.write_text(json.dumps(data))

    try:
        # Count pages (with proper cleanup)
        pdf = pdfium.PdfDocument(str(pdf_path))
        total_pages = len(pdf)
        pdf.close()

        write_status("processing", total_pages=total_pages, processed_pages=0)
        ocr_storage.commit()  # Commit once at start

        # Create batches
        batches = []
        for start in range(0, total_pages, batch_size):
            end = min(start + batch_size, total_pages)
            page_indices = list(range(start, end))
            batches.append((job_id, page_indices))

        # Process batches in parallel across containers
        worker = OCRWorker()
        results = list(worker.process_batch.starmap(batches))

        # Count processed pages
        processed = sum(len(r) for r in results)

        write_status("completed", total_pages=total_pages, processed_pages=processed)
        ocr_storage.commit()  # Commit once at end

        return {"status": "completed", "total_pages": total_pages, "processed_pages": processed}

    except Exception as e:
        write_status("failed", error=str(e))
        ocr_storage.commit()  # Commit on failure
        raise
