import base64
import io
import modal

app = modal.App("scholia-visual-retriever")

MODEL_ID = "vidore/colqwen2.5-v0.2"
HF_CACHE_DIR = "/cache/huggingface"

hf_volume = modal.Volume.from_name("scholia-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        "transformers>=4.49.0",
        "colpali-engine>=0.3.8",
        "pillow",
        "fastapi[standard]",
        "hf_transfer",
    )
    .env({
        "HF_HOME": HF_CACHE_DIR,
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
    })
)


@app.cls(
    image=image,
    gpu="L4",
    volumes={HF_CACHE_DIR: hf_volume},
    scaledown_window=120,  # Scale to zero after 2 min idle
    timeout=300,
)
class VisualEmbedder:
    @modal.enter()
    def load_model(self):
        import torch
        from colpali_engine.models import ColQwen2_5, ColQwen2_5Processor

        self.device = "cuda"
        self.model = ColQwen2_5.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
        ).eval()
        self.processor = ColQwen2_5Processor.from_pretrained(MODEL_ID)
        hf_volume.commit()  # Persist downloaded weights to the Volume

    @modal.asgi_app()
    def web_app(self):
        import torch
        from fastapi import FastAPI
        from PIL import Image
        from pydantic import BaseModel

        web = FastAPI(title="Scholia Visual Embedder")

        class QueryRequest(BaseModel):
            queries: list[str]

        class PagesRequest(BaseModel):
            images_b64: list[str]  # Base64-encoded PNG/JPEG page images

        @web.get("/health")
        def health():
            return {"status": "ok", "model": MODEL_ID}

        @web.post("/embed-query")
        def embed_query(req: QueryRequest):
            batch = self.processor.process_queries(req.queries).to(self.device)
            with torch.no_grad():
                embs = self.model(**batch)
            # Each query -> list[list[float]] (n_tokens x 128)
            vectors = [e.float().cpu().tolist() for e in embs]
            return {"vectors": vectors}

        @web.post("/embed-pages")
        def embed_pages(req: PagesRequest):
            images = [
                Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                for b64 in req.images_b64
            ]
            # Process in small batches so L4 VRAM stays comfortable
            vectors = []
            batch_size = 4
            for i in range(0, len(images), batch_size):
                chunk = images[i : i + batch_size]
                batch = self.processor.process_images(chunk).to(self.device)
                with torch.no_grad():
                    embs = self.model(**batch)
                vectors.extend(e.float().cpu().tolist() for e in embs)
            return {"vectors": vectors}

        return web