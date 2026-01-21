# LightOnOCR Modal

Serverless OCR infrastructure on [Modal.com](https://modal.com) using the [LightOnOCR-2-1B](https://huggingface.co/lightonai/LightOnOCR-2-1B) model. Provides async job processing for PDFs with parallel page processing across GPU containers.

## Architecture

```
┌─────────────┐     ┌──────────────────────────────────────────────────────┐
│   Client    │     │                    Modal                             │
│             │     │  ┌─────────────┐    ┌─────────────────────────────┐  │
│  POST /submit────►│  │ Web App     │    │  OCR Workers (A10G GPU)     │  │
│             │     │  │ (FastAPI)   │    │                             │  │
│  GET /status◄────►│  │             │───►│  Batch 1: pages 1-10        │  │
│             │     │  │             │    │  Batch 2: pages 11-20       │  │
│  GET /results◄───►│  │             │    │  Batch N: pages ...         │  │
│             │     │  └──────┬──────┘    └──────────────┬──────────────┘  │
└─────────────┘     │         │                          │                 │
                    │         ▼                          ▼                 │
                    │  ┌─────────────────────────────────────────────────┐ │
                    │  │              Modal Volumes                      │ │
                    │  │  hf-cache: model weights                        │ │
                    │  │  ocr-storage: PDFs + results                    │ │
                    │  └─────────────────────────────────────────────────┘ │
                    └──────────────────────────────────────────────────────┘
```

## Setup

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) package manager
- Modal account ([modal.com](https://modal.com))

### Installation

```bash
# Clone and install dependencies
cd ocr-modal
uv sync

# Authenticate with Modal (first time)
uv run modal token new
```

## Deployment

### Development (with hot-reload)

```bash
cd src && uv run modal serve -m ocr_modal.web
```

### Production

```bash
cd src && uv run modal deploy -m ocr_modal.web
```

The deployment will output your endpoint URL:
- Dev: `https://<workspace>--lightonocr-fastapi-app-dev.modal.run`
- Prod: `https://<workspace>--lightonocr-fastapi-app.modal.run`

## API Usage

### Submit a PDF

```bash
curl -X POST "https://<your-endpoint>/submit" \
  -F "file=@document.pdf"

# Response: {"job_id": "abc-123", "status": "pending"}
```

### Poll Status

```bash
curl "https://<your-endpoint>/status/{job_id}"

# Response: {"job_id": "abc-123", "status": "processing", "total_pages": 20, "processed_pages": 10}
```

Statuses: `pending`, `processing`, `completed`, `failed`

### List Results

```bash
curl "https://<your-endpoint>/results/{job_id}"

# Response: {"job_id": "abc-123", "files": ["page_0001.txt", "page_0002.txt", ...]}
```

### Download Result

```bash
curl "https://<your-endpoint>/results/{job_id}/page_0001.txt" -o page_0001.txt
```

### Delete Job

```bash
curl -X DELETE "https://<your-endpoint>/results/{job_id}"
```

## Configuration

### GPU Selection

Edit `src/ocr_modal/ocr.py`:

```python
@app.cls(
    gpu="A10G",  # Options: "T4", "L4", "A10G", "A100"
    ...
)
```

### Batch Size

Edit `src/ocr_modal/jobs.py`:

```python
def process_pdf_job(job_id: str, batch_size: int = 10) -> dict:
    # batch_size = pages processed per GPU container
```

### Authentication

To enable Modal proxy auth, edit `src/ocr_modal/web.py`:

```python
@modal.asgi_app(requires_proxy_auth=True)
```

Then include headers in requests:
```bash
curl -H "Modal-Key: <key>" -H "Modal-Secret: <secret>" ...
```

## Project Structure

```
ocr-modal/
├── pyproject.toml
├── src/ocr_modal/
│   ├── __init__.py
│   ├── app.py          # Modal app, volumes, images
│   ├── ocr.py          # GPU worker class
│   ├── jobs.py         # Job orchestration
│   ├── storage.py      # Volume utilities
│   └── web.py          # FastAPI endpoints
└── tests/
    └── test_ocr.py
```

## Cost Estimation

| Component | Cost |
|-----------|------|
| A10G GPU | ~$1.10/hr |
| L4 GPU | ~$0.80/hr |
| Storage | $0.10/GB/month |

Example: 100-page PDF with batch_size=10
- 10 parallel containers × ~3 min each = ~$0.55

## Monitoring

```bash
# View logs
uv run modal app logs lightonocr

# Check volumes
uv run modal volume ls lightonocr-storage
```

## License

MIT
