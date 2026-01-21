"""OCR worker class for GPU-based processing."""

import modal
from pathlib import Path
import tempfile

from .app import app, image, hf_cache, ocr_storage, CACHE_DIR, STORAGE_DIR, MODEL_ID


@app.cls(
    gpu="A10G",
    image=image,
    volumes={CACHE_DIR: hf_cache, STORAGE_DIR: ocr_storage},
    timeout=60 * 30,  # 30 min max per batch
)
class OCRWorker:
    @modal.enter()
    def load_model(self):
        """Load model once per container lifecycle."""
        import torch
        from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

        self.device = "cuda"
        self.dtype = torch.bfloat16

        self.model = LightOnOcrForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.processor = LightOnOcrProcessor.from_pretrained(MODEL_ID)

    @modal.method()
    def process_batch(
        self,
        job_id: str,
        page_indices: list[int],
        dpi: int = 200,
        max_new_tokens: int = 4096,
    ) -> dict[int, str]:
        """
        Process a batch of pages from a PDF stored in the volume.
        Returns dict mapping page_index -> ocr_text.
        """
        import torch
        import pypdfium2 as pdfium
        from PIL import Image

        pdf_path = Path(STORAGE_DIR) / job_id / "input.pdf"
        results_dir = Path(STORAGE_DIR) / job_id / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        pdf = pdfium.PdfDocument(str(pdf_path))
        scale = dpi / 72.0
        results = {}

        try:
            for page_idx in page_indices:
                if page_idx >= len(pdf):
                    continue

                page = pdf[page_idx]
                pil_image = page.render(scale=scale).to_pil()

                # Resize to max 1540px longest dimension (per model card recommendation)
                max_dim = 1540
                w, h = pil_image.size
                if max(w, h) > max_dim:
                    ratio = max_dim / max(w, h)
                    pil_image = pil_image.resize(
                        (int(w * ratio), int(h * ratio)),
                        resample=Image.LANCZOS,
                    )

                # Save temp image for processor
                with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as f:
                    pil_image.save(f.name, format="PNG")
                    messages = [
                        {"role": "user", "content": [{"type": "image", "path": f.name}]}
                    ]

                    inputs = self.processor.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    inputs = {
                        k: (
                            v.to(device=self.device, dtype=self.dtype)
                            if v.is_floating_point()
                            else v.to(self.device)
                        )
                        for k, v in inputs.items()
                    }

                    output_ids = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=0.2,
                        top_p=0.9,
                    )
                    generated = output_ids[0, inputs["input_ids"].shape[1] :]
                    text = self.processor.decode(generated, skip_special_tokens=True)

                # Write result to volume
                page_num = page_idx + 1  # 1-indexed for filenames
                result_file = results_dir / f"page_{page_num:04d}.txt"
                result_file.write_text(text)

                results[page_idx] = text
        finally:
            pdf.close()

        # Commit volume changes once at end of batch
        ocr_storage.commit()

        return results
