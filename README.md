# Scholia — Dual-Branch Multimodal RAG

**Scholia** is a local-first, dual-branch Multimodal Retrieval-Augmented Generation (RAG) system engineered for complex technical PDFs—research papers, lecture slides, mathematical derivations, dense tables, multi-panel scientific plots, diagrams, and scanned or handwritten notes.

Conventional text-only RAG pipelines fail when key evidence resides inside plots, schematics, equations, or degraded OCR regions. Scholia pairs **Hybrid Dense + Sparse Text Retrieval** with **Late-Interaction Visual Page Retrieval (ColModernVBERT / ColQwen2.5)**, fuses both branches via Reciprocal Rank Fusion (RRF), and passes parent-expanded text passages alongside high-resolution page images to a Vision-Language Model (VLM) protected by strict citation verification and abstention guardrails.

### Key Highlights
* **99.0% Page Hit@5 & 0.949 MRR@5 (103/104 hits)** across a 10-PDF, 120-question multimodal benchmark spanning research papers, lecture slides, and handwritten notes—with **100% Document Hit@5** across all 9 evaluated retrieval modes.
* **True Dual-Branch Complementarity:** Visual late-interaction retrieval achieves **1.000 Page Hit@5** on tables and figures, while upgrading the text reranker to `Qwen3-Reranker-0.6B` lifts `hybrid+rerank` MRR from **0.871 → 0.919** (`+0.128` on tables, `+0.255` on handwritten notes) at **5× lower latency** (`6.25 s → 1.25 s`).
* **Local-First with Optional GPU Offloading:** Runs out of the box on CPU (`BGE-base`, `BM25`, `ColModernVBERT`, `bge-reranker-base`) with zero external vector or GPU dependencies, while supporting an optional decoupled HTTP GPU inference endpoint (`VISUAL_EMBED_URL`) for `ColQwen2.5` and `Qwen3-Reranker-0.6B` with automatic local CPU fallback.
* **Grounded Citations & Guardrails:** Enforces quote-first evidence extraction, regex page-label normalization, citation snapping against both text chunks and attached MaxSim pages, and refusal-marker consistency checks (**96.7% citation page hit**, **100% clean structured parse**).

---

## Architecture

![Scholia End-to-End Architecture](docs/full_pipeline.png)

Scholia separates processing into two modular pipelines:
1. **Offline Dual-Branch Ingestion (`run_ingest.py`):** Parses structure, rasterizes pages, generates retrieval-oriented figure summaries, builds parent-child text chunks, and indexes textual and visual multivector representations into Qdrant with byte-level deduplication.
2. **Online Dual-Branch Retrieval & Synthesis (`ask.py` → `query/answer.py`):** Runs hybrid text retrieval + reranking alongside visual MaxSim page search, fuses page evidence via RRF, synthesizes grounded answers with a VLM, and validates citations and abstentions.

---

### 1. Offline Dual-Branch Ingestion (`run_ingest.py`)

Every PDF is keyed by a byte-level content hash (`SHA-256[:16]` in `ingest/cache.py`), ensuring renamed duplicates deduplicate automatically and interrupted ingestion resumes cleanly via atomic JSON writes (`.tmp` → `os.replace`).

#### Stage 1 — Structural Parsing & Page Rendering
* **Docling + Selective RapidOCR (`ingest/parse.py`):** Extracts reading-order `section_header`, `text`, `table` (Markdown), and `figure` crops (`images_scale=2.0`) with normalized top-left bounding boxes. Uses native PDF text where present, selective RapidOCR on scanned pages, and an `item.orig` fallback for formula blocks while `do_formula_enrichment=False`. Saves lightweight `docling.json` (`ImageRefMode.PLACEHOLDER`) and canonical `doc.json`.
* **PyMuPDF (`ingest/render.py`):** Rasterizes every page at `150 DPI` to 1-based PNGs (`data/pages/<doc_id>/pNNN.png`) and records page dimensions for automatic slide-deck detection (`width > height`).

#### Stage 2 — VLM Figure Summarization (`ingest/vision.py`)
* Filters trivial or decorative crops (`<90 px`, bounding-box area `<0.015`, or extreme aspect ratio `>18`) unless captioned.
* Resizes selected technical figures up to `1600 px` and queries **`nvidia/nemotron-3.5-super-vl-120b-a12b`** to produce dense, retrieval-oriented descriptions (axes, linear vs. log scales, legends, marker styles, printed counts, and diagram structure) or `SKIP` decorative graphics. Cached incrementally in `vision.json`.

#### Stage 3 — Branch A: Vision-Enriched Hybrid Text Indexing (`ingest/chunk.py`, `embed.py`, `index.py`)
* **Parent-Child Chunking:** Constructs child chunks (`~320` target tokens, `380` max, `50`-token overlap) linked to parent section windows (up to `950` tokens), compacts Markdown tables with caption pairing, attaches VLM figure summaries + OCR labels, applies slide-boundary flushing (`>=140` tokens), and flags bibliography sections (`is_references=True`).
* **Hybrid Vectors:** Upserts deterministic `UUIDv5` points into Qdrant's **`text_chunks`** collection (`batch_size=64`):

| Representation | Model | Spec & Purpose |
| :--- | :--- | :--- |
| **Dense embeddings** | `BAAI/bge-base-en-v1.5` | `768d` Cosine — semantic retrieval |
| **Sparse embeddings** | `Qdrant/bm25` | `Modifier.IDF` — exact lexical, acronym & symbol matching |

#### Stage 4 — Branch B: Late-Interaction Visual Page Indexing (`ingest/visual_index.py`)
* Encodes every rasterized full-page PNG into `128`-dimensional patch-level multivectors using **`Qdrant/colmodernvbert`** (local FastEmbed ONNX, default) or **`vidore/colqwen2.5-v0.2`** (optional GPU inference endpoint via `VISUAL_EMBED_URL`).
* Upserts deterministic `UUIDv5` page points into Qdrant's **`pages_visual`** collection using the **`MAX_SIM`** comparator—capturing charts, schematics, equations, and handwritten tables even when OCR degrades.

---

### 2. Online Dual-Branch Query Pipeline (`ask.py` → `query/answer.py`)

Each query executes through both retrieval branches (sequentially on embedded local Qdrant to prevent file-lock contention; automatically parallelized via `ThreadPoolExecutor` when `QDRANT_URL` is configured):

1. **Hybrid Text Retrieval (`query/hybrid.py`):** Queries `text_chunks` with BGE dense (`fetch_k=20`, official query prefix) and BM25 sparse (`fetch_k=20`), fusing candidates via Reciprocal Rank Fusion (RRF) into a **`rerank_pool=12`** pool.
2. **Reranking & Parent Expansion (`query/rerank.py`, `query/context.py`):** Reranks the 12 candidates down to **`top_k=5`** using local `BAAI/bge-reranker-base` (default CPU) or remote GPU `Qwen/Qwen3-Reranker-0.6B` (when `VISUAL_EMBED_URL` is set), then expands each chunk into its parent section window to form numbered Context Blocks.
3. **Visual MaxSim Retrieval (`ingest/visual_index.py`):** Encodes the text query into **token-level 128-dimensional multivectors** and scores them against patch-level page multivectors in `pages_visual` via `MAX_SIM`, returning **`visual_top_k=5`** pages.
4. **Dual-Branch Page Fusion (`query/multimodal.py`):** Fuses page ranks from Top-5 text hits and Top-5 visual MaxSim hits via RRF, selects up to **`3`** page PNGs, and encodes them as JPEGs (`IMAGE_MAX_SIDE=1600`, `quality=85`).
5. **Multimodal VLM Synthesis (`query/multimodal.py`, `core/llm.py`):** Sends both Context Blocks and the attached Page Images to **`nvidia/nemotron-3.5-super-vl-120b-a12b`** under visual-priority, dense-plot inspection, quote-first grounding, near-miss abstention, and document-error reporting rules. A `--text-only` mode falls back to Pydantic `GroundedAnswer` structured output.
6. **Citation Verification & Abstention Guardrails (`query/answer.py`):**
   * Normalizes page labels (`"Page 5"`, `"p. 5"` → `"5"`) and snaps citations against retrieved text chunks and MaxSim-attached pages (including multi-page spans).
   * Applies an attached-page attribution fallback for valid non-refusal visual answers with omitted citations, and enforces refusal-marker consistency checks so unsupported claims cleanly abstain.

---

## Tech Stack

| Layer | Default Local Stack (CPU-Ready) | Optional GPU-Accelerated Stack |
| :--- | :--- | :--- |
| **Parsing & Rendering** | Docling (`RapidOCR`, `2.0×` figure crops), PyMuPDF (`150 DPI`) | Docling CUDA (`AcceleratorDevice.AUTO`), PyMuPDF |
| **Text Retrieval** | `BAAI/bge-base-en-v1.5` (`768d`), `Qdrant/bm25` (IDF) | Same (local hybrid RRF in `~140 ms`) |
| **Visual Retrieval** | `Qdrant/colmodernvbert` (FastEmbed ONNX, `128d` MaxSim) | `vidore/colqwen2.5-v0.2` (`128d` MaxSim via `VISUAL_EMBED_URL`) |
| **Reranking** | `BAAI/bge-reranker-base` (local cross-encoder) | `Qwen/Qwen3-Reranker-0.6B` (via `VISUAL_EMBED_URL`, CPU fallback) |
| **Vector Store & Cache** | Qdrant (`text_chunks` + `pages_visual`, local disk or Cloud), SHA-256 atomic JSON cache | Same |
| **VLM & Providers** | NVIDIA NIM (`nvidia/nemotron-3.5-super-vl-120b-a12b`), Gemini support (`core/llm.py`, `FORCE_IPV4`) | Same |
| **Orchestration** | Python, LangChain Core, Pydantic | Same |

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
│   └── visual_index.py     # Late-interaction visual encoder & Qdrant `pages_visual` MaxSim
├── query/
│   ├── hybrid.py           # Dense + BM25 Reciprocal Rank Fusion (`fetch_k=20 -> 12`)
│   ├── rerank.py           # Reranker (`12 -> 5`) with optional GPU endpoint + CPU fallback
│   ├── context.py          # Parent-text context assembler
│   ├── multimodal.py       # Dual-branch page RRF, JPEG encoding & VLM prompting
│   ├── schemas.py          # Pydantic `GroundedAnswer` schema (text-only mode)
│   └── answer.py           # End-to-end orchestration, citation verify & abstention
├── eval/
│   ├── questions.jsonl     # 33-question curated multimodal end-to-end suite (5 PDFs)
│   ├── questions_120.jsonl # 120-question expanded benchmark (104 answerable, 10 PDFs)
│   └── run_eval.py         # 9-stage retrieval ablation + multimodal generation judge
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

VLM synthesis and figure summarization run via cloud APIs (NVIDIA NIM / Gemini), while Docling, `BGE-base`, `ColModernVBERT`, and `bge-reranker-base` run locally out of the box.

#### Option A: CPU Setup (Default — Works on Any Machine)
```bash
pip install -r requirements.txt
```
> **Intel / AMD Integrated GPUs on Windows:** Use the default **CPU setup**. `onnxruntime-directml` is currently incompatible with `Qdrant/colmodernvbert` (triggers a `DmlExecutionProvider` runtime exception on dynamic ONNX `Reshape` nodes).

#### Option B: NVIDIA GPU Setup (CUDA — Optional Local Acceleration)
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
To enable local CUDA execution in the pipeline, configure `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]` in `ingest/visual_index.py`, `AcceleratorOptions(device=AcceleratorDevice.AUTO)` in `ingest/parse.py`, and run ingestion with a higher visual batch size (e.g., `--visual-batch-size 8`).

### 3. Configure `.env`
Create a `.env` file in the project root:
```ini
LLM_PROVIDER=nvidia
NVIDIA_API_KEY=your_nvidia_nim_api_key
VLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
VISION_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
FORCE_IPV4=true

# Optional: remote GPU inference server (ColQwen2.5 + Qwen3-Reranker-0.6B)
# Leave blank to run 100% locally on CPU (ColModernVBERT + bge-reranker-base)
VISUAL_EMBED_URL=

# Optional: redirect Hugging Face / FastEmbed model caches
# HF_HOME=D:/huggingface_cache
# FASTEMBED_CACHE_PATH=D:/huggingface_cache/fastembed

# Optional: use Qdrant Cloud instead of local data/qdrant
# QDRANT_URL=[https://your-cluster.qdrant.io](https://your-cluster.qdrant.io)
# QDRANT_API_KEY=your_qdrant_api_key
```

> **Note on Visual Index Consistency:** Both `ColModernVBERT` and `ColQwen2.5` produce `128`-dimensional multivectors, but their embedding spaces are distinct. Always ingest (`run_ingest.py`) and query (`ask.py`) a given `pages_visual` collection using the same visual model (re-run with `--force` if switching models).

---

## Usage

### Ingest Documents
Place PDFs inside `data/pdfs/` and run the unified dual-branch pipeline (safe to re-run—cached PDFs are skipped automatically):
```bash
python run_ingest.py                              # ingest all PDFs in data/pdfs/
python run_ingest.py --pdf data/pdfs/document.pdf # ingest a single PDF
python run_ingest.py --visual-batch-size 8        # larger batch size (GPU)
python run_ingest.py --skip-vision                # skip VLM figure summaries
python run_ingest.py --force                      # force complete reprocessing
```
*(When using embedded local disk Qdrant, close `ask.py` before running `run_ingest.py` to avoid OS file-lock conflicts.)*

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

Scholia is evaluated in two stages: a **120-question expanded retrieval ablation** (`eval/questions_120.jsonl`: **104 answerable** questions + 16 unanswerable controls across **10 PDFs** spanning research papers, lecture slides, and handwritten notes) and an **end-to-end multimodal generation benchmark** (`eval/questions.jsonl`: 33 curated questions).

### Stage 1 — 9-Stage Retrieval Ablation (`eval/questions_120.jsonl`, 104 Answerable Questions)

Evaluated using the standardized `fetch_k=20 → rerank_pool=12 → top_k=5` text funnel (`BGE-base` + `BM25` + `bge-reranker-base`) paired with `ColQwen2.5` visual MaxSim (`visual_top_k=5`).

| Stage / Mode | Doc Hit@5 | Hit@1 | Any Page Hit@5 | Page Recall@5 | MRR@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 1.000 | 0.788 | 0.962 | 0.925 | 0.853 | 134.6 |
| `sparse` | 1.000 | 0.788 | 0.962 | 0.936 | 0.855 | 36.3 |
| `hybrid` | 1.000 | 0.788 | 0.971 | 0.941 | 0.863 | 139.7 |
| `dense+rerank` | 1.000 | 0.779 | 0.981 | 0.954 | 0.871 | 6056.4 |
| `hybrid+rerank` | 1.000 | 0.779 | 0.981 | 0.966 | 0.871 | 6246.2 |
| `visual` | 1.000 | **0.913** | **0.990** | **0.982** | 0.946 | 1361.5 |
| `dense+visual` | 1.000 | 0.894 | **0.990** | **0.982** | 0.930 | 1364.7 |
| `hybrid+visual` | 1.000 | 0.894 | **0.990** | **0.982** | 0.934 | 1361.7 |
| **`dual-branch`** | **1.000** | **0.913** | **0.990** | **0.982** | **0.949** | 6249.8 |

#### Retrieval by Modality (`MRR@5 / Page Hit@5`)

| Stage / Mode | Text (`MRR / Hit@5`) | Table (`MRR / Hit@5`) | Figure (`MRR / Hit@5`) |
| :--- | :---: | :---: | :---: |
| `dense` | 0.820 / 0.958 | 0.828 / 0.958 | 0.922 / 0.969 |
| `sparse` | 0.861 / 0.938 | 0.751 / 0.958 | 0.923 / 1.000 |
| `hybrid` | 0.832 / 0.938 | 0.796 / 1.000 | 0.961 / 1.000 |
| `dense+rerank` | 0.880 / 0.958 | 0.812 / 1.000 | 0.901 / 1.000 |
| `hybrid+rerank` | 0.880 / 0.958 | 0.810 / 1.000 | 0.901 / 1.000 |
| `visual` | **0.929** / **0.979** | **0.958** / **1.000** | 0.964 / **1.000** |
| `dense+visual` | 0.903 / **0.979** | 0.948 / **1.000** | 0.958 / **1.000** |
| `hybrid+visual` | 0.896 / **0.979** | 0.951 / **1.000** | **0.979** / **1.000** |
| **`dual-branch`** | 0.924 / **0.979** | **0.958** / **1.000** | **0.979** / **1.000** |

#### Retrieval by Scope (`MRR@5 / Page Hit@5 / Doc Hit@5`)

| Stage / Mode | Doc-Scoped (`MRR / Hit@5`) | All-Corpus (`MRR / Hit@5 / Doc@5`) |
| :--- | :---: | :---: |
| `dense` | 0.909 / 0.976 | 0.817 / 0.952 / 1.000 |
| `sparse` | 0.863 / 1.000 | 0.850 / 0.936 / 1.000 |
| `hybrid` | 0.881 / 1.000 | 0.852 / 0.952 / 1.000 |
| `dense+rerank` | 0.892 / 1.000 | 0.857 / 0.968 / 1.000 |
| `hybrid+rerank` | 0.892 / 1.000 | 0.856 / 0.968 / 1.000 |
| `visual` | 0.963 / 1.000 | **0.935** / **0.984** / **1.000** |
| `dense+visual` | 0.959 / 1.000 | 0.911 / **0.984** / **1.000** |
| `hybrid+visual` | 0.963 / 1.000 | 0.915 / **0.984** / **1.000** |
| **`dual-branch`** | **0.976** / **1.000** | 0.931 / **0.984** / **1.000** |

#### Retrieval by PDF (`MRR@5 / Page Hit@5`)

| PDF | N | `hybrid` | `hybrid+rerank` | `visual` | `dual-branch` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `handwritten01.pdf` | 10 | 0.543 / 0.900 | 0.595 / 0.900 | 0.750 / 0.900 | 0.750 / 0.900 |
| `handwritten02.pdf` | 9 | 0.944 / 1.000 | 0.944 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `notes01.pdf` | 9 | 0.676 / 0.889 | 0.639 / 1.000 | 0.944 / 1.000 | 0.889 / 1.000 |
| `notes02.pdf` | 12 | 0.958 / 1.000 | 0.958 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `notes03.pdf` | 14 | 0.929 / 1.000 | 0.929 / 1.000 | 0.946 / 1.000 | 0.964 / 1.000 |
| `notes04.pdf` | 9 | 0.889 / 1.000 | 0.889 / 1.000 | 0.852 / 1.000 | 0.852 / 1.000 |
| `notes05.pdf` | 10 | 0.950 / 1.000 | 0.950 / 1.000 | 0.950 / 1.000 | 1.000 / 1.000 |
| `notes06.pdf` | 9 | 0.889 / 0.889 | 0.889 / 0.889 | 1.000 / 1.000 | 1.000 / 1.000 |
| `notes07.pdf` | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `research01.pdf` | 17 | 0.868 / 1.000 | 0.902 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

* **Single `dual-branch` Miss (1 / 104):** `q001` (`text`, `all-corpus`, expected `handwritten01.pdf` p. 8) retrieved the right document (`handwritten01.pdf` p. 3, p. 2, p. 5) but missed the exact handwritten target page.
* **Why Dual-Branch Wins:** `dual-branch` achieves the highest overall **MRR@5 (0.949)**, **Doc-Scoped MRR@5 (0.976)**, **Figure MRR@5 (0.979)**, and **Table MRR@5 (0.958)** while preserving full parent-expanded text chunks alongside raw page images for VLM synthesis.

#### Reranker Ablation: `bge-reranker-base` (CPU) vs. `Qwen3-Reranker-0.6B` (GPU)

Replacing the 512-token CPU cross-encoder with GPU-accelerated **`Qwen/Qwen3-Reranker-0.6B`** on the same 104-question benchmark eliminates table/figure truncation penalties and cuts text-branch reranking latency by **5×**:

| `hybrid+rerank` Metric | `bge-reranker-base` (CPU) | `Qwen3-Reranker-0.6B` (GPU) | Delta |
| :--- | :---: | :---: | :---: |
| **Overall MRR@5** | 0.871 | **0.919** | **+0.048** |
| **Hit@1** | 0.779 | **0.865** | **+0.086** |
| **Table MRR@5** | 0.810 | **0.938** | **+0.128** |
| **Figure MRR@5** | 0.901 | **0.945** | **+0.044** |
| **`handwritten01.pdf` MRR@5** | 0.595 | **0.850** | **+0.255** |
| **Avg Latency** | 6,246.2 ms | **1,247.4 ms** | **5.0× faster** |

---

### Stage 2 — End-to-End Generation Evaluation (`nemotron-3.5-super-vl-120b-a12b`)

Evaluated on the curated **33-question end-to-end multimodal suite** (`eval/questions.jsonl`: 30 answerable questions across text, tables, and scientific figures + 3 unanswerable controls):

| Metric | Result |
| :--- | :---: |
| Answer Correctness | **81.7%** |
| Faithfulness | **90.0%** |
| Citation Page Hit | **96.7%** |
| Citation Page Recall | **89.4%** |
| Structured Output Clean Parse | **100%** |
| Unanswerable Recall (`N=3`) | **100%** |
| Abstention Precision | **75.0%** |

#### Generation Performance by Modality

| Modality | Questions | Correctness | Faithfulness |
| :--- | :---: | :---: | :---: |
| Text | 12 | 91.7% | 100% |
| Tables | 8 | 93.8% | 100% |
| Figures | 10 | 60.0% | 70.0% |

#### End-to-End Latency Breakdown (Default CPU Local Stack + NVIDIA NIM API)

| Component | Median (p50) |
| :--- | :---: |
| Hybrid + Visual Retrieval (CPU) | 1.52 s |
| Visual Retrieval (`ColModernVBERT`, CPU) | 1.35 s |
| Cross-Encoder Reranking (`bge-reranker-base`, CPU) | 4.63 s |
| VLM Generation (NVIDIA NIM API) | 8.42 s |
| **Total Pipeline (CPU)** | **15.05 s** |

### Evaluation Caveats
* **Visual Retrieval > Visual Reasoning:** Even when visual MaxSim lands the exact target page in Top-3 (`100%` Figure Page Hit@5), the VLM can still misread dense multi-panel plots, open vs. filled markers, histogram bin counts, or tight curve intersections.
* **Judge & Sample-Size Bias (Stage 2):** The same Nemotron 120B-VL model was used for both generation and automated judging on the 33-question Stage 2 suite, which can introduce correlated grading bias; running Stage 2 across the full 120-question suite (16 unanswerable controls) with an independent judge model is planned next.

---

## Known Failure Points & Engineering Trade-offs

1. **Dense Multi-Panel Scientific Plots (Full-Page Vision Ceiling)**
   * *Failure Mode:* Full-page JPEG rendering (`1600 px`) can lose sub-pixel discriminability on multi-panel grids, tiny marker fill states, or crowded curve intersections, yielding lower generation accuracy on figure questions (`60.0%`) than text (`91.7%`) or tables (`93.8%`).
   * *Current Mitigation:* `IMAGE_MAX_SIDE=1600` (`quality=85`), VLM figure summaries paired with raw page images, and explicit dense-plot inspection rules in the system prompt.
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
5. **CPU Reranking Bottleneck & Context Truncation**
   * *Failure Mode:* Local CPU `bge-reranker-base` adds `~4.6–6.2 s` per query and truncates long tables/figure summaries at 512 tokens; some networks also hit IPv6 stalls on cloud APIs.
   * *Current Mitigation:* Process-level singleton caching, tuned `20 → 12 → 5` funnel, `FORCE_IPV4=true` in `core/llm.py`, and optional GPU offloading to `Qwen3-Reranker-0.6B` (`1.25 s` avg, `+0.128` Table MRR).
6. **Formula Enrichment & Handwritten OCR Limits**
   * *Failure Mode:* Docling formula enrichment is disabled on CPU (`do_formula_enrichment=False`), and OCR frequently drops Greek symbols, superscripts, or handwritten lab values.
   * *Current Mitigation:* `item.orig` formula fallback during parsing, backed by direct late-interaction visual page retrieval (`0.990` Page Hit@5) and raw page-image inspection by the VLM.

---

## Roadmap

- [ ] Run Stage 2 end-to-end generation evaluation across the full 120-question suite using an independent cross-family judge.
- [ ] Attach targeted high-resolution figure crops alongside full pages to improve dense multi-panel figure accuracy.
- [ ] Re-tune dual-branch RRF weights for the stronger `Qwen3-Reranker-0.6B` text branch.
- [ ] Deploy a Streamlit web interface (`app.py`) backed by Qdrant Cloud and serverless GPU inference (e.g., Modal).