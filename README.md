# Scholia — Dual-Branch Multimodal RAG

**Scholia** is a local-first, dual-branch Multimodal Retrieval-Augmented Generation (RAG) system built for complex technical PDFs—research papers, lecture slides, mathematical equations, tables, multi-panel scientific plots, diagrams, and scanned or handwritten notes.

Conventional text-only RAG pipelines lose critical evidence whenever key facts live inside charts, diagrams, or noisy OCR regions. Scholia pairs **Hybrid Dense + Sparse Text Retrieval** with **ColModernVBERT Late-Interaction Visual Retrieval**, fuses top pages via Reciprocal Rank Fusion (RRF), and feeds both parent-expanded text passages and high-resolution page images directly to a Vision-Language Model (VLM) with strict citation verification and abstention guardrails.

---

## Architecture

![Scholia End-to-End Architecture](docs/scholia_full_architecture.png)

Scholia separates processing into two modular pipelines:
1. **Offline Dual-Branch Ingestion (`run_ingest.py`):** Parses, renders, summarizes figures, chunks, and indexes textual and visual representations into Qdrant with byte-level deduplication.
2. **Online Dual-Branch Retrieval & Synthesis (`ask.py` → `query/answer.py`):** Retrieves candidate text chunks and visual pages, reranks and fuses evidence, synthesizes grounded answers via VLM, and verifies citations and abstentions.

---

### 1. Offline Dual-Branch Ingestion (`run_ingest.py`)

Every PDF is keyed by a byte-level content hash (`SHA-256[:16]` in `ingest/cache.py`), so renamed duplicate copies deduplicate automatically and interrupted runs resume cleanly via atomic JSON writes (`.tmp` → `os.replace`).

#### Stage 1 — Structural Parsing & Page Rendering
* **Docling + Selective RapidOCR (`ingest/parse.py`):** Extracts reading-order `section_header`, `text`, `table` (Markdown), and `figure` crops (`images_scale=2.0`) with normalized top-left bounding boxes. Uses native PDF text when available, selective RapidOCR on scanned content, and an `item.orig` fallback for formula blocks while `do_formula_enrichment=False`. Saves lightweight `docling.json` (`ImageRefMode.PLACEHOLDER`) and canonical `doc.json`.
* **PyMuPDF (`ingest/render.py`):** Rasterizes every page at `150 DPI` to 1-based PNGs (`data/pages/<doc_id>/pNNN.png`) and records page dimensions for automatic slide-deck detection (`width > height`).

#### Stage 2 — VLM Figure Summarization (`ingest/vision.py`)
* Filters trivial or decorative crops (`<90px`, bounding-box area `<0.015`, or extreme aspect ratio `>18`) unless captioned.
* Resizes selected technical figure crops up to `1600px` and queries **`nvidia/nemotron-3.5-super-vl-120b-a12b`** to generate dense, retrieval-oriented summaries (axes, linear vs. log scales, legends, marker styles, printed counts, and diagram structure) or `SKIP` decorative graphics. Cached incrementally in `vision.json`.

#### Stage 3 — Branch A: Vision-Enriched Hybrid Text Indexing (`ingest/chunk.py`, `embed.py`, `index.py`)
* **Parent-Child Chunking:** Builds child chunks (`~320` target tokens, `380` max, `50`-token overlap) linked to expanded parent section windows (up to `950` tokens), compacts Markdown tables with caption pairing, attaches VLM figure descriptions + OCR labels, applies slide-boundary flushing (`>=140` tokens), and flags bibliography sections (`is_references=True`).
* **Hybrid Vectors:** Indexes deterministic `UUIDv5` points in Qdrant's **`text_chunks`** collection (`batch_size=64`):

| Representation | Model | Spec & Purpose |
| :--- | :--- | :--- |
| **Dense embeddings** | `BAAI/bge-base-en-v1.5` | `768d` Cosine — semantic retrieval |
| **Sparse embeddings** | `Qdrant/bm25` | `Modifier.IDF` — exact lexical & symbol matching |

#### Stage 4 — Branch B: Late-Interaction Visual Page Indexing (`ingest/visual_index.py`)
* Encodes every rasterized full-page PNG directly with **`Qdrant/colmodernvbert`** via FastEmbed ONNX (`batch_size=2`) into `128`-dimensional patch-level multivectors.
* Upserts deterministic `UUIDv5` page points into Qdrant's **`pages_visual`** collection using the **`MAX_SIM`** comparator—capturing plots, schematics, equations, and handwritten tables even when OCR degrades.

---

### 2. Online Dual-Branch Query Pipeline (`ask.py` → `query/answer.py`)

Each query runs through both retrieval branches (sequentially on local disk Qdrant to prevent file-lock contention; automatically parallelized via `ThreadPoolExecutor` when `QDRANT_URL` is configured):

1. **Hybrid Text Retrieval (`query/hybrid.py`):** Queries `text_chunks` with BGE dense (`fetch_k=20`, official query prefix) and BM25 sparse (`fetch_k=20`), fusing results via Reciprocal Rank Fusion (RRF) into a `rerank_pool=12` candidate set.
2. **Cross-Encoder Reranking & Parent Expansion (`query/rerank.py`, `query/context.py`):** Reranks the 12 candidates down to `top_k=5` and expands each chunk into its parent section window to form numbered Context Blocks.
3. **Visual MaxSim Retrieval (`ingest/visual_index.py`):** Encodes the user's text query into **token-level 128-dimensional multivectors** using `ColModernVBERT` and scores them against the **patch-level page multivectors** in `pages_visual` via `MAX_SIM`, returning `visual_top_k=5` pages.
4. **Dual-Branch Page Fusion (`query/multimodal.py`):** Fuses page ranks from the Top-5 text hits and Top-5 visual MaxSim hits via RRF, selects up to `3` page PNGs, and encodes them as JPEGs (`IMAGE_MAX_SIDE=1600`, `quality=85`).
5. **Multimodal VLM Synthesis (`query/multimodal.py`, `core/llm.py`):** Sends both Context Blocks and the attached Page Images to **`nvidia/nemotron-3.5-super-vl-120b-a12b`** under visual-priority, dense-plot inspection, quote-first grounding, near-miss abstention, and document-error reporting rules. A `--text-only` fallback uses Pydantic `GroundedAnswer` structured output.
6. **Citation Verification & Abstention Guardrails (`query/answer.py`):**
   * Normalizes page labels (`"Page 5"`, `"p. 5"` → `"5"`) and snaps citations against retrieved text chunks and MaxSim-attached pages (including multi-page spans).
   * Applies an attached-page attribution fallback for valid non-refusal visual answers with omitted citations, and enforces refusal-marker consistency checks so unsupported claims cleanly abstain.

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Document Parsing & Rendering** | Docling (`RapidOCR`, `2.0x` figure crops), PyMuPDF (`150 DPI` PNGs) |
| **Embeddings & Reranking** | `BAAI/bge-base-en-v1.5` (dense), `Qdrant/bm25` (sparse), `Qdrant/colmodernvbert` (FastEmbed ONNX), Cross-Encoder Reranker |
| **Vector Store & Caching** | Qdrant (`text_chunks` + `pages_visual`, local disk or Qdrant Cloud), SHA-256 atomic JSON disk cache |
| **Generation & Providers** | NVIDIA NIM (`nvidia/nemotron-3.5-super-vl-120b-a12b`), Google Gemini support (`core/llm.py`, `FORCE_IPV4`) |
| **Orchestration & Schemas** | Python, LangChain Core, Pydantic |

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
├── eval/
│   ├── questions.jsonl     # 33-question curated multimodal benchmark suite
│   └── run_eval.py         # Stage 1 retrieval ablation + Stage 2 multimodal judge
├── docs/
│   ├── scholia_full_architecture.png
│   ├── scholia_ingestion_flowchart.png
│   └── scholia_query_flowchart.png
└── data/
    ├── pdfs/
    ├── cache/
    ├── pages/
    ├── figures/
    └── qdrant/
```

---

## Setup & Installation

### 1. Clone & Create Virtual Environment
```bash
git clone [https://github.com/](https://github.com/)<username>/Scholia.git
cd Scholia
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

### 2. Install Dependencies (CPU vs. GPU)

VLM synthesis and figure summarization run via cloud APIs (NVIDIA NIM / Gemini), while Docling, `BGE-base`, `ColModernVBERT`, and the cross-encoder reranker run locally.

#### Option A: CPU Setup (Default — Works on Any Machine)
```bash
pip install -r requirements.txt
```
> **Intel / AMD Integrated GPUs on Windows:** Use the default **CPU setup**. `onnxruntime-directml` is currently incompatible with `Qdrant/colmodernvbert` (triggers a `DmlExecutionProvider` runtime exception on dynamic ONNX `Reshape` nodes).

#### Option B: NVIDIA GPU Setup (CUDA — Optional Acceleration)
On machines with an NVIDIA GPU (6–8 GB+ VRAM), swap the CPU ONNX/FastEmbed packages for CUDA builds:
```bash
pip install -r requirements.txt
pip uninstall -y fastembed onnxruntime
pip install --upgrade torch torchvision --index-url [https://download.pytorch.org/whl/cu124](https://download.pytorch.org/whl/cu124)
pip install -U fastembed-gpu "onnxruntime-gpu[cuda,cudnn]>=1.24.4,<1.27"
```
Verify GPU visibility:
```bash
python -c "import torch, onnxruntime as ort; print('Torch CUDA:', torch.cuda.is_available(), '| ORT:', ort.get_available_providers())"
```
To enable CUDA execution in the pipeline, configure `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]` in `ingest/visual_index.py`, `AcceleratorOptions(device=AcceleratorDevice.AUTO)` in `ingest/parse.py`, and run ingestion with a higher visual batch size (e.g., `--visual-batch-size 8`).

### 3. Configure `.env`
Create a `.env` file in the project root:
```ini
LLM_PROVIDER=nvidia
NVIDIA_API_KEY=your_nvidia_nim_api_key
VLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
VISION_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
FORCE_IPV4=true

# Optional: redirect Hugging Face / FastEmbed model caches
# HF_HOME=D:/huggingface_cache
# FASTEMBED_CACHE_PATH=D:/huggingface_cache/fastembed

# Optional: use Qdrant Cloud instead of local data/qdrant
# QDRANT_URL=[https://your-cluster.qdrant.io](https://your-cluster.qdrant.io)
# QDRANT_API_KEY=your_qdrant_api_key
```

---

## Usage

### Ingest Documents
Place PDFs inside `data/pdfs/` and run the unified dual-branch pipeline (safe to re-run—cached PDFs are skipped automatically):
```bash
python run_ingest.py                              # ingest all PDFs in data/pdfs/
python run_ingest.py --pdf data/pdfs/document.pdf # ingest a single PDF
python run_ingest.py --visual-batch-size 8        # larger ONNX batch size (GPU)
python run_ingest.py --skip-vision                # skip VLM figure summaries
python run_ingest.py --force                      # force complete reprocessing
```
*(When using local disk Qdrant, close `ask.py` before running `run_ingest.py` to avoid file-lock conflicts.)*

### Query Documents
```bash
python ask.py                                     # interactive CLI loop
python ask.py "What is one gain length l_g?"      # one-shot query
python ask.py --doc notes01.pdf                   # scope to one PDF
python ask.py --text-only                         # disable visual branch & VLM
```

| Interactive Command | Description |
| :--- | :--- |
| `/docs` | List all indexed PDFs |
| `/doc <filename>` | Restrict queries to a specific PDF |
| `/doc all` | Search across all indexed PDFs |
| `/mm` | Enable multimodal mode (default) |
| `/text` | Switch to text-only mode |
| `exit` | Exit the CLI |

---

## Evaluation & Benchmark Results

Scholia was evaluated on a curated **33-question technical PDF benchmark** (`eval/questions.jsonl`: **30 answerable** questions spanning text, tables, and scientific figures + **3 unanswerable** controls). These initial results reflect the current 5-PDF technical corpus and will be expanded across additional domains.

### Stage 1 — Retrieval Ablation (30 Answerable Questions)

| Retrieval Mode | Doc Hit@5 | Any Page Hit@5 | Page Recall@5 | MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| Dense (`BGE-base`) | 100% | 96.7% | 88.9% | 0.861 |
| Sparse (`BM25`) | 100% | 100% | 93.9% | 0.918 |
| Hybrid (RRF) | 100% | 96.7% | 90.0% | 0.851 |
| Hybrid + Rerank | 100% | 100% | **97.8%** | 0.923 |
| Visual (`ColModernVBERT`) | 100% | 100% | 93.9% | **0.933** |
| Dual-Branch (Text + Visual) | 100% | 100% | 95.6% | 0.876 |

* All six retrieval modes achieved **100% Document Hit@5**.
* **Hybrid + Rerank** led on Page Recall@5 (**97.8%**), while **Visual MaxSim** led on MRR@5 (**0.933**), confirming strong complementarity between text and visual branches.

### Stage 2 — End-to-End Generation Evaluation (`nemotron-3.5-super-vl-120b-a12b`)

| Metric | Result |
| :--- | :---: |
| Answer Correctness | **81.7%** |
| Faithfulness | **90.0%** |
| Citation Page Hit | **96.7%** |
| Citation Page Recall | **89.4%** |
| Structured Output Clean Parse | **100%** |
| Unanswerable Recall (`N=3`) | **100%** |
| Abstention Precision | **75.0%** |

#### Performance by Question Modality

| Modality | Questions | Correctness | Faithfulness |
| :--- | :---: | :---: | :---: |
| Text | 12 | 91.7% | 100% |
| Tables | 8 | 93.8% | 100% |
| Figures | 10 | 60.0% | 70.0% |

#### Latency Breakdown (CPU Local Models + NVIDIA NIM API)

| Component | Median (p50) |
| :--- | :---: |
| Hybrid + Visual Retrieval | 1.52 s |
| Visual Retrieval (`ColModernVBERT`) | 1.35 s |
| Cross-Encoder Reranking (CPU) | 4.63 s |
| VLM Generation (API) | 8.42 s |
| **Total Pipeline** | **15.05 s** |

### Evaluation Caveats
* **Visual Retrieval > Visual Reasoning:** Even when `ColModernVBERT` lands the exact target page in Top-3, the VLM can still misread dense multi-panel astrophysics plots, open vs. filled markers, histogram bin counts, or tight curve crossings.
* **Judge & Sample-Size Bias:** The same Nemotron 120B-VL model was used for generation and automated judging, which can introduce correlated grading bias; additionally, `N=3` unanswerable controls is too small to generalize abstention precision without a larger test set.

---

## Known Failure Points & Engineering Trade-offs

1. **Dense Multi-Panel Scientific Plots (Full-Page Vision Ceiling)**
   * *Failure Mode:* Full-page JPEG rendering (`1600px`) can still lose sub-pixel discriminability on 12-panel grids, tiny marker fill states, or crowded curve intersections, causing lower correctness on figure questions (`60.0%`) than on text (`91.7%`) or tables (`93.8%`).
   * *Current Mitigation:* Bumped `IMAGE_MAX_SIDE` to `1600px` (`quality=85`), combined VLM figure summaries with raw page images, and added explicit dense-plot reading rules.
   * *Planned Improvement:* Attach targeted high-resolution Docling figure crops alongside full page images at query time.
2. **False Abstentions on Error-Containing Documents**
   * *Failure Mode:* Strict near-miss abstention prompts can cause the VLM to abstain when a slide/page itself contains an error or omission (e.g., a slide titled *"Checking for Stack Full"* displaying `isempty` code).
   * *Current Mitigation:* Added an explicit **Document Errors & Discrepancies** rule in `MULTIMODAL_SYSTEM_PROMPT` so visible document mistakes are reported directly with `abstained: false`.
3. **Local Disk Qdrant File-Lock Contention**
   * *Failure Mode:* Embedded local Qdrant (`data/qdrant`) holds an exclusive OS file lock; concurrent multi-threaded queries or simultaneous ingestion + querying trigger lock errors on Windows.
   * *Current Mitigation:* Runs text and visual retrieval sequentially on local disk and automatically enables `ThreadPoolExecutor` parallelism when `QDRANT_URL` is configured.
4. **VLM Citation Formatting Drift & Empty Visual Citations**
   * *Failure Mode:* VLMs occasionally output `"Page 5"` / `"p. 5"` instead of `"5"` or omit citations when answering purely from an attached visual page.
   * *Current Mitigation:* Regex page-label normalization, snapping against both text chunks and MaxSim-attached pages, top attached-page attribution fallback, and refusal-marker consistency checks in `query/answer.py`.
5. **CPU Reranking & Cold-Start Latency**
   * *Failure Mode:* Loading local embedding, visual, and reranking models incurs a one-time cold start, and CPU cross-encoder reranking accounts for `4.63 s` of median query latency; some networks also hit IPv6 stalls on cloud APIs.
   * *Current Mitigation:* Process-level singleton model caching, tuned `rerank_pool=12`, and `FORCE_IPV4=true` in `core/llm.py`.
6. **Formula Enrichment & Handwritten OCR Limits**
   * *Failure Mode:* Docling formula enrichment is disabled on CPU (`do_formula_enrichment=False`), and OCR frequently drops Greek symbols, superscripts, or handwritten lab table digits.
   * *Current Mitigation:* `item.orig` formula fallback during parsing, plus direct visual page retrieval (`ColModernVBERT`) and raw page-image inspection by the VLM.

---

## Roadmap

- [ ] Expand the evaluation benchmark across additional PDFs, domains, and an independent cross-family judge.
- [ ] Attach targeted high-resolution figure crops alongside full pages to improve dense multi-panel figure accuracy.
- [ ] Wire built-in automatic CUDA device routing (`ingest/visual_index.py`, `ingest/parse.py`, `ingest/embed.py`, `query/rerank.py`).
- [ ] Add a parser abstraction layer to benchmark Docling against LlamaParse.
- [ ] Benchmark Qdrant Cloud deployment alongside local disk Qdrant.
- [ ] Build a Streamlit web interface (`app.py`) with PDF upload, interactive page citations, and visual evidence previews.