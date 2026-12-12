# Scholia

**Scholia** is a local-first, dual-branch multimodal Retrieval-Augmented Generation (RAG) system built for dense technical PDFs—research papers, slide decks, equations, multi-panel plots, tables, and scanned/handwritten lab notes.

Instead of relying solely on OCR text extraction, Scholia indexes every document through two complementary branches (**Hybrid Dense + BM25 Text** and **ColModernVBERT Late-Interaction Page Vision**), fuses top pages via Reciprocal Rank Fusion (RRF), and feeds both parent-expanded text passages and high-resolution page images directly to a Vision-Language Model (VLM) with strict citation verification and abstention guardrails.

---

## Architecture

![Scholia End-to-End Architecture](docs/scholia_full_pipeline.jpg)

### 1. Offline Dual-Branch Ingestion (`run_ingest.py`)
Every PDF passes through a 4-stage, crash-safe pipeline keyed by a byte-level `SHA-256[:16]` document hash (`doc_id`), ensuring renamed copies deduplicate automatically and partial runs resume cleanly via atomic JSON writes (`.tmp` → `os.replace`):

1. **Structural Parse & Page Rendering (`ingest/parse.py`, `ingest/render.py`)**
   - **Docling** runs selective OCR (`RapidOCR` on scanned pages, native extraction otherwise) to extract reading-order elements (`section_header`, `text`, `table` in Markdown, and `figure` crops at `2.0x` scale with normalized top-left bounding boxes).
   - **PyMuPDF** rasterizes every page to 1-based PNGs (`150 DPI`) in `data/pages/<doc_id>/pNNN.png`, also capturing page aspect ratios for automatic slide-deck detection (`width > height`).
2. **VLM Figure Summarization (`ingest/vision.py`)**
   - Filters trivial/decorative graphics (logos, dividers, tiny boxes) unless captioned, then sends technical figure crops (resized up to `1600px`) to `nvidia/nemotron-3.5-super-vl-120b-a12b` to generate dense, retrieval-ready visual descriptions (axes, linear vs. log scales, legend symbols, values, and layouts), cached incrementally in `vision.json`.
3. **Branch A — Vision-Enriched Hybrid Text Indexing (`ingest/chunk.py`, `ingest/embed.py`, `ingest/index.py`)**
   - Builds parent-child chunks (`~320` target child tokens, `50`-token overlap, up to `950`-token parent context), compacts Markdown tables, attaches VLM figure descriptions + OCR text, applies slide-boundary flushing, and flags bibliography sections (`is_references=True`).
   - Embeds with **`BAAI/bge-base-en-v1.5`** (`768d` cosine) and **`Qdrant/bm25`** (`IDF` sparse) and upserts with deterministic `UUIDv5` IDs into Qdrant `text_chunks`.
4. **Branch B — Late-Interaction Visual Page Indexing (`ingest/visual_index.py`)**
   - Encodes full rasterized page PNGs using **`Qdrant/colmodernvbert`** (FastEmbed ONNX, `128d` patch multivectors) and upserts into Qdrant `pages_visual` with a `MAX_SIM` comparator—capturing handwritten tables, diagrams, and plot structure even when OCR struggles.

### 2. Online Dual-Branch Query & Grounded Synthesis (`ask.py` → `query/answer.py`)
1. **Dual-Branch Retrieval:** Runs Hybrid Text search (`fetch_k=20` dense + sparse → RRF → `rerank_pool=12`) and Visual MaxSim page search (`visual_top_k=5`). Executes sequentially on local disk Qdrant to prevent file-lock contention, and switches automatically to parallel `ThreadPoolExecutor` when `QDRANT_URL` is configured.
2. **Cross-Encoder Reranking & Parent Expansion (`query/rerank.py`, `query/context.py`):** Reranks the 12 text candidates down to `top_k=5` and expands each hit to its parent section window for clean, numbered Context Blocks.
3. **Dual-Branch Page RRF (`query/multimodal.py`):** Fuses page ranks from Top-5 text hits and Top-5 visual MaxSim hits to select up to `max_visual_pages=3` page PNGs, encoded as JPEGs (`IMAGE_MAX_SIDE=1600`, `quality=85`).
4. **Grounded VLM Generation & Guardrails (`query/multimodal.py`, `query/answer.py`):**
   - Prompts `nvidia/nemotron-3.5-super-vl-120b-a12b` with both Context Blocks and attached Page Images under visual-priority, quote-first, near-miss abstention, and document-error reporting rules. Includes a `--text-only` fallback using Pydantic `GroundedAnswer` structured output.
   - Normalizes page labels (`"Page 5"` / `"p. 5"` → `"5"`), snaps citations to retrieved text sources or attached MaxSim pages (including multi-page spans), applies an attached-page attribution fallback for non-refusal visual answers, and enforces clean abstention on refusal markers or missing evidence.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Document Parsing & Rendering** | Docling (`RapidOCR`, `2.0x` figure crops), PyMuPDF (`150 DPI` page PNGs) |
| **Embeddings & Reranking** | `BAAI/bge-base-en-v1.5` (dense), `Qdrant/bm25` (sparse), `Qdrant/colmodernvbert` (MaxSim ONNX), Cross-Encoder Reranker |
| **Vector Store & Caching** | Qdrant (`text_chunks` + `pages_visual`, local disk or Qdrant Cloud), SHA-256 atomic JSON disk cache |
| **Generation & Providers** | NVIDIA NIM (`nvidia/nemotron-3.5-super-vl-120b-a12b`), Google Gemini support (`core/llm.py` with `FORCE_IPV4`) |
| **Orchestration & CLI** | Python, LangChain Core, Pydantic, `run_ingest.py`, `ask.py` |

---

## Repository Structure

```text
Scholia/
├── run_ingest.py           # Unified 4-stage dual-branch ingestion entry point
├── ask.py                  # Interactive terminal Q&A + one-shot CLI
├── core/
│   └── llm.py              # Provider router (NVIDIA NIM / Gemini) + IPv4 enforcement
├── ingest/
│   ├── cache.py            # SHA-256 deduplication, paths, atomic JSON writes
│   ├── render.py           # PyMuPDF 150 DPI page rasterizer
│   ├── parse.py            # Docling layout, selective OCR, tables & figure crops
│   ├── vision.py           # VLM figure crop filter & summarizer (vision.json)
│   ├── chunk.py            # Parent-child chunker, table compactor, UUIDv5 IDs
│   ├── embed.py            # BGE-base dense + BM25 sparse encoders
│   ├── index.py            # Qdrant `text_chunks` client, filters & search
│   └── visual_index.py     # ColModernVBERT encoder & Qdrant `pages_visual` MaxSim
├── query/
│   ├── hybrid.py           # Dense + BM25 Reciprocal Rank Fusion
│   ├── rerank.py           # Cross-encoder reranker
│   ├── context.py          # Parent-text context assembler
│   ├── multimodal.py       # Dual-branch page RRF, JPEG encoding & VLM prompting
│   ├── schemas.py          # Pydantic `GroundedAnswer` schema (text-only mode)
│   └── answer.py           # End-to-end orchestration, citation verify & abstention
├── eval/                   # Benchmark suite & automated ablation/judge harness
├── docs/                   # Architecture diagrams
└── data/                   # pdfs/, cache/, pages/, figures/, qdrant/
```

---

## Setup Guidelines (CPU vs. GPU)

VLM synthesis and figure summarization run via cloud APIs (NVIDIA NIM / Gemini), while local document parsing (**Docling + RapidOCR**), dense embeddings (**BGE-base**), visual page indexing (**ColModernVBERT**), and **cross-encoder reranking** execute on your local processor.

### 1. Create Virtual Environment
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
```

### 2. Choose Your Hardware / Processor Setup

#### Option A: CPU Setup (Default — Works on Any Machine)
No GPU required. Suitable for standard laptops and local development (uses `onnxruntime` and CPU PyTorch):
```bash
pip install -r requirements.txt
```
- Uses default `--visual-batch-size 2` during ingestion and keeps `do_formula_enrichment=False` in Docling to maintain responsive CPU runtime.
- Local models are cached as process-level singletons, so cold-start model loading only occurs once per CLI/app session.

#### Option B: NVIDIA GPU Setup (CUDA — Recommended for Fast Ingestion & Low Latency)
Recommended if you have an NVIDIA GPU (6–8 GB+ VRAM) with up-to-date CUDA drivers. Significantly accelerates Docling OCR/layout parsing, `ColModernVBERT` page encoding, `BGE-base` embeddings, and cross-encoder reranking:

1. **Install base dependencies, then swap CPU runtimes for CUDA builds** (`fastembed`/`onnxruntime` CPU packages conflict with GPU builds and must be removed first):
   ```bash
   pip install -r requirements.txt
   pip uninstall -y fastembed onnxruntime
   pip install --upgrade torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
   pip install -U fastembed-gpu "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27"
   ```
   *(On NVIDIA driver 580+ / CUDA 13, you can install the latest `onnxruntime-gpu` without the `<1.27` upper pin.)*

2. **Verify CUDA & ONNX Runtime GPU detection:**
   ```bash
   python -c "import torch, onnxruntime as ort; print('Torch CUDA:', torch.cuda.is_available(), '| ORT:', ort.get_available_providers())"
   ```
   Confirm `Torch CUDA: True` and `'CUDAExecutionProvider'` appear in the output.

3. **Enable GPU execution in pipeline config:**
   - **Visual Index (`ingest/visual_index.py`):** Pass `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]` to `LateInteractionMultimodalEmbedding`, and run ingestion with a higher batch size (e.g., `--visual-batch-size 8`).
   - **Docling Parser (`ingest/parse.py`):** Configure `AcceleratorOptions(device=AcceleratorDevice.AUTO)` and `RapidOcrOptions(backend="onnxruntime")`; optionally enable `do_formula_enrichment=True` for native LaTeX formula extraction.
   - **Dense Embedder & Reranker (`ingest/embed.py`, `query/rerank.py`):** PyTorch automatically targets `cuda` when available (explicitly setting `device="cuda"` and larger embedding batch sizes such as `batch_size=64` further speeds up indexing; `Qdrant/bm25` and `PyMuPDF` stay on CPU).

> **Non-NVIDIA GPUs:** On Apple Silicon (`macOS`), use `device="mps"` for PyTorch/Docling and `CoreMLExecutionProvider` for ONNX. On Windows AMD/Intel GPUs, use `onnxruntime-directml` with `DmlExecutionProvider` for visual indexing while keeping PyTorch on CPU.

### 3. Configure `.env`
Create a `.env` file in the project root:
```ini
LLM_PROVIDER=nvidia
NVIDIA_API_KEY=your_nvidia_nim_key
VLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
VISION_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
FORCE_IPV4=true

# Optional: redirect Hugging Face / FastEmbed caches to a secondary drive
# HF_HOME=D:/huggingface_cache
# FASTEMBED_CACHE_PATH=D:/huggingface_cache/fastembed

# Optional: switch from local data/qdrant to Qdrant Cloud
# QDRANT_URL=[https://your-cluster.qdrant.io](https://your-cluster.qdrant.io)
# QDRANT_API_KEY=your_qdrant_key
```

---

## Usage

### Ingest Documents
Place PDFs in `data/pdfs/` and run the unified dual-branch indexer (safe to re-run—cached PDFs are skipped automatically):
```bash
python run_ingest.py                              # ingest all PDFs in data/pdfs/
python run_ingest.py --pdf data/pdfs/doc.pdf      # ingest a single PDF
python run_ingest.py --visual-batch-size 8        # higher batch size for GPU
python run_ingest.py --skip-vision                # skip VLM figure summaries
python run_ingest.py --force                      # force full re-parse & re-index
```

### Query Documents
```bash
python ask.py                                     # interactive CLI loop
python ask.py "What is one gain length l_g?"      # one-shot query
python ask.py --doc notes01.pdf                   # scope to a single PDF
python ask.py --text-only                         # disable visual branch & VLM
```
Interactive commands: `/docs` (list indexed PDFs), `/doc <filename|all>` (filter scope), `/mm` (multimodal mode), `/text` (text-only mode), `exit`.

---

## Evaluation

<!-- TODO: Insert Stage 1 (6-mode retrieval ablation) and Stage 2 (end-to-end correctness, faithfulness, citation, abstention, and latency) benchmark tables from eval/run_eval.py here. -->

*Benchmark results and retrieval ablation tables to be added after final verification.*

---

## Known Failure Points & Engineering Trade-offs

1. **Dense Multi-Panel Scientific Plots (Full-Page Vision Ceiling):**
   - *Failure Mode:* On ultra-dense academic figures (e.g., 12-panel grids on a single page, small open vs. filled scatter markers, or tight multi-curve crossings), full-page JPEG rendering (`1600px`) can still lose fine-grained discriminability, causing occasional misread panel counts or swapped adjacent bins.
   - *Trade-off / Next Step:* Increasing `IMAGE_MAX_SIDE` from `1280` → `1600` improved diagram readability (e.g., dashed virtual boxes and fine labels), but true sub-pixel accuracy on crowded figures requires attaching targeted high-res figure crops alongside full pages.
2. **False Abstentions on Trick or Error-Containing Documents:**
   - *Failure Mode:* Aggressive near-miss abstention rules can backfire when a document itself contains an error or omission (e.g., a lecture slide titled *"Checking for Stack Full"* that mistakenly displays `isempty` code)—the model may see the missing logic and set `abstained: true` even while describing what is visibly on the slide.
   - *Mitigation:* Added an explicit **Document Errors & Discrepancies** rule in `MULTIMODAL_SYSTEM_PROMPT` instructing the VLM to report what is visibly present with `abstained: false`.
3. **Local Disk Qdrant File-Lock Contention:**
   - *Failure Mode:* Local embedded Qdrant (`data/qdrant`) holds an exclusive OS file lock; querying `text_chunks` and `pages_visual` concurrently across threads (or running `run_ingest.py` while `ask.py` is open) triggers `PermissionError` / lock failures on Windows.
   - *Mitigation:* `query/answer.py` runs text and visual retrieval sequentially on local disk and automatically enables `ThreadPoolExecutor` parallelism when `QDRANT_URL` is set. Close `ask.py` before running `run_ingest.py` locally.
4. **VLM Citation Formatting Drift & Empty-Citation Drops:**
   - *Failure Mode:* VLMs occasionally format `page_label` as `"p. 5"` or `"Page 5"` instead of `"5"`, or omit `citations` when answering purely from an attached visual page—causing strict exact-match verifiers to wipe valid answers into `"Insufficient evidence"`.
   - *Mitigation:* Normalized page labels via regex in `_verify_multimodal_citations()`, whitelisted both text chunks and MaxSim-attached pages, and added a top attached-page attribution fallback for confident non-refusal answers.
5. **CPU Reranking & Cold-Start Latency:**
   - *Failure Mode:* Loading `BGE-base`, `BM25`, `ColModernVBERT` (ONNX), and the cross-encoder reranker on CPU adds a one-time cold-start load on the first query, and CPU cross-encoder reranking (`rerank_pool=12`) accounts for a large share of warm retrieval latency. Additionally, some networks hit long IPv6 stalls against cloud LLM endpoints.
   - *Mitigation:* Models are cached as process-level singletons (amortized in interactive CLI/UI sessions), `rerank_pool` is tuned to `12`, `FORCE_IPV4=true` bypasses IPv6 connection timeouts, and switching to the NVIDIA GPU setup removes the CPU reranking bottleneck.
6. **Formula Enrichment & Handwritten OCR Limitations:**
   - *Failure Mode:* Docling's formula enrichment is disabled (`do_formula_enrichment=False`) by default because it is prohibitively slow on CPU, and OCR alone frequently drops superscripts, Greek symbols, or handwritten lab table digits.
   - *Mitigation:* `ingest/parse.py` falls back to `item.orig` text for formula blocks (and formula enrichment can be enabled on GPU), while the visual ColModernVBERT + VLM page-image branch gives the generator direct visual access to raw equations and handwriting.