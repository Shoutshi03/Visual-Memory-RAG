# Visual-Memory-RAG

> OCR-free visual retrieval for slides, diagrams, screenshots, and document pages using ColPali/ColQwen2, late interaction, Byaldi, and Gradio.

Visual-Memory-RAG is a compact multimodal Retrieval-Augmented Generation foundation for searching directly over visual documents. Instead of converting every page into OCR text or relying on generated captions, it encodes the visual content of images and document pages with a ColPali-family model and retrieves the most relevant items from a natural-language query.

The prototype is designed for experiments involving **visual memory**, **multimodal search**, **document understanding**, and **image-grounded question answering**. It includes a real Byaldi-backed retrieval path, a Gradio interface, a command-line indexer, example images, and a deterministic mock mode for testing the user experience without downloading a large checkpoint.

## Contents

- [Visual-Memory-RAG](#visual-memory-rag)
  - [Contents](#contents)
  - [Why this project](#why-this-project)
  - [Core concepts](#core-concepts)
    - [ColPali and ColQwen2](#colpali-and-colqwen2)
    - [Late interaction](#late-interaction)
  - [Architecture](#architecture)
    - [Component responsibilities](#component-responsibilities)
  - [Features](#features)
  - [Requirements](#requirements)
  - [Installation](#installation)
  - [Quick start](#quick-start)
  - [Indexing a corpus](#indexing-a-corpus)
  - [Running the Gradio application](#running-the-gradio-application)
  - [Mock mode](#mock-mode)
  - [How retrieval works](#how-retrieval-works)
  - [Visual region highlighting](#visual-region-highlighting)
  - [Configuration reference](#configuration-reference)
  - [Testing and validation](#testing-and-validation)
  - [Performance and hardware](#performance-and-hardware)
  - [Limitations and research considerations](#limitations-and-research-considerations)
  - [Troubleshooting](#troubleshooting)
    - [The application cannot import Byaldi](#the-application-cannot-import-byaldi)
    - [Model loading fails or runs out of memory](#model-loading-fails-or-runs-out-of-memory)
    - [PDF indexing fails](#pdf-indexing-fails)
    - [Results are returned but the gallery is empty](#results-are-returned-but-the-gallery-is-empty)
    - [The highlighted box is labeled heuristic](#the-highlighted-box-is-labeled-heuristic)
  - [Extending the prototype](#extending-the-prototype)
  - [License and references](#license-and-references)
  - [Acknowledgements](#acknowledgements)

## Why this project

Traditional document RAG pipelines usually follow a sequence such as PDF parsing, OCR, text chunking, embedding, vector search, and answer generation. This approach is useful for text-heavy material, but it can lose information that is primarily visual: chart layouts, spatial relationships, diagrams, typography, colors, tables, screenshots, and non-selectable text.

Visual-Memory-RAG explores a different path. The original page or image remains the retrieval unit, and the query is matched against visual representations of that page. This makes the system suitable for corpora where the answer depends on the page as an image rather than on a clean OCR transcript.

The current repository is intentionally small. It is a working foundation for prototyping rather than a production-scale vector database or a complete answer-generation stack. A future version can add a multimodal answer model after retrieval while preserving the original image as the primary evidence source.

## Core concepts

### ColPali and ColQwen2

ColPali-family models represent a visual document using multiple embeddings rather than one single vector. The representation retains finer-grained information about different visual regions or patches. The repository supports model checkpoints exposed through Byaldi, including ColQwen2 checkpoints such as `vidore/colqwen2-v1.0` and compatible ColPali-family models.

### Late interaction

Late interaction delays the detailed query-document matching step until after the query and document have been encoded. At a high level, a text query produces several query vectors and each image produces several document or patch vectors. The system compares these sets of vectors and aggregates the strongest local matches into a document-level score.

```mermaid
flowchart LR
    Q[Text query] --> QE[Query encoder]
    I[Image or document page] --> DE[Visual document encoder]
    QE --> QV[Query token vectors]
    DE --> DV[Document patch vectors]
    QV --> MI[MaxSim / late-interaction matching]
    DV --> MI
    MI --> S[Document relevance score]
    S --> R[Ranked visual results]
```

This is different from a single-vector cosine-similarity pipeline. The exact implementation details, tensor shapes, and score scaling depend on the selected checkpoint and the underlying `colpali-engine`/Byaldi version.

## Architecture

The application has four main stages: corpus ingestion, multimodal indexing, query-time retrieval, and visual explanation.

```mermaid
flowchart TB
    subgraph Corpus[Visual corpus]
        IMG[PNG / JPG / WEBP / TIFF / BMP]
        PDF[PDF pages]
    end

    subgraph Indexing[Indexing pipeline]
        ING[Input discovery]
        ENC[ColPali or ColQwen2 encoder]
        PATCH[Multi-vector patch embeddings]
        STORE[Byaldi persisted index]
    end

    subgraph Query[Query pipeline]
        USER[User question]
        QENC[Query encoding]
        SEARCH[Late-interaction search]
        RANK[Top-k ranking]
    end

    subgraph UI[Gradio application]
        GAL[Ranked result gallery]
        BOX[Annotated best result]
        STAT[Status and scores]
    end

    IMG --> ING
    PDF --> ING
    ING --> ENC
    ENC --> PATCH
    PATCH --> STORE
    USER --> QENC
    QENC --> SEARCH
    STORE --> SEARCH
    SEARCH --> RANK
    RANK --> GAL
    RANK --> BOX
    RANK --> STAT
```

At query time, Byaldi returns ranked result objects containing fields such as `doc_id`, `page_num`, `score`, and optional metadata. The application resolves an image path when available, displays the ranked items in a Gradio gallery, and sends the best result to the explanation layer.

### Component responsibilities

| Component | Responsibility |
|---|---|
| `src/config.py` | Hardware profiling (CUDA, VRAM, Poppler) and central system configuration. |
| `src/memory.py` | Visual memory catalog, perceptual hashing (dHash) deduplication, multi-turn history, and session export. |
| `src/generator.py` | Grounded multimodal answer generation synthesizing insights with explicit document citations (`[Doc #1]`). |
| `src/explain.py` | Attention heatmaps (saliency), high-resolution focus zoom crops, and precision bounding boxes. |
| `src/retrieval.py` | Late-interaction multi-vector search (Byaldi/ColPali), collection filtering, score thresholding, and latency stats. |
| `app.py` | Full-featured Gradio Studio with 5 interactive tabs (Search & Q&A, Memory Explorer, Live Ingestion, History/Export, Diagnostics). |
| `scripts/index.py` | CLI corpus indexing with collection tagging and memory synchronization. |
| `Guide.txt` | Complete production roadmap: distributed vector DBs (Qdrant/Vespa), VLM streaming, LoRA fine-tuning, and Docker/FastAPI serving. |
| `tests/` | Comprehensive test suites (`test_visual_rag_system.py`, `run_smoke.py`). |

## Features

The prototype supports the following workflow:

| Capability | Included behavior |
|---|---|
| Visual indexing | Indexes image folders and PDF inputs through Byaldi. |
| Multimodal retrieval | Searches visual documents with a text query using ColPali-family checkpoints. |
| Late interaction | Delegates multi-vector matching and ranking to Byaldi. |
| Gradio UI | Provides a question field, top-k selector, ranked gallery, annotation output, and status panel. |
| Region visualization | Displays a bounding-box annotation when metadata contains a compatible box; otherwise shows a labeled heuristic region. |
| Offline UI validation | Provides `--mock` mode with deterministic filename-based matching and generated demo images. |
| Persistent indexes | Stores Byaldi indexes below the configured index root, normally `.byaldi/`. |

## Requirements

The recommended environment is Python 3.10 or 3.11. A CUDA-compatible GPU is strongly recommended for practical indexing and query latency with multi-billion-parameter vision-language checkpoints. CPU execution may be useful for functional checks, but it is generally not the preferred environment for a real corpus.

For PDF input, install Poppler. On Ubuntu or Debian:

```bash
sudo apt-get update
sudo apt-get install -y poppler-utils
```

The Python dependencies are listed in `requirements.txt` and include Byaldi, Transformers, PyTorch, Gradio, Pillow, `pdf2image`, and NumPy.

## Installation

Clone the repository and create an isolated environment:

```bash
git clone https://github.com/<your-account>/visual-memory-rag.git
cd visual-memory-rag
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

For GPU use, install a PyTorch build that matches the local CUDA runtime before installing the remaining requirements. The exact command depends on the CUDA version and operating system; use the official [PyTorch installation selector][4] rather than copying a potentially incompatible command.

The first real run may download the selected model checkpoint from Hugging Face. Ensure that the environment has network access and enough local storage for model weights and the generated index.

## Quick start

The fastest way to verify the interface is to use the included mock mode. This mode does not download ColQwen2 or perform semantic retrieval; it exists for UI and integration testing.

```bash
python examples/create_demo_images.py
python app.py --mock
```

Open the local URL printed by Gradio, enter a query such as:

```text
Which diagram shows the data flow?
```

The application will display a ranked gallery and an annotated image. In mock mode, ranking is deterministic and based on terms found in image filenames, so it should not be used as a retrieval-quality benchmark.

## Indexing a corpus

Place images in a directory or point the indexer to an existing corpus. The supported image extensions include PNG, JPG, JPEG, WEBP, BMP, TIFF, and TIF. PDF input is also supported through the Byaldi document-loading path.

To create a real ColQwen2 index:

```bash
python scripts/index.py \
  --input data/images \
  --index-name demo \
  --model vidore/colqwen2-v1.0 \
  --overwrite
```

To index a different corpus:

```bash
python scripts/index.py \
  --input /path/to/visual-corpus \
  --index-name handbook \
  --index-root .byaldi \
  --model vidore/colqwen2-v1.0 \
  --overwrite
```

The index name is used below the selected index root. Avoid reusing an index name for a corpus with a different model unless you deliberately pass `--overwrite` and rebuild it.

For a ColPali-family checkpoint supported by the installed Byaldi version, replace the `--model` value with the appropriate Hugging Face model identifier. Check the checkpoint card and the Byaldi release notes before changing models because compatibility and memory requirements vary.

## Running the Gradio application

After indexing, load the persisted index and launch the application:

```bash
python app.py \
  --index-name demo \
  --index-root .byaldi \
  --model vidore/colqwen2-v1.0
```

The interface contains a natural-language question field, a top-k slider, a search button, a ranked gallery, an annotated best-result view, and a status area containing result counts and scores.

To expose the application through a temporary Gradio share URL, use:

```bash
python app.py --index-name demo --share
```

Do not use public sharing for sensitive documents without reviewing the deployment and access implications of the selected Gradio configuration.

## Mock mode

Mock mode is useful when the goal is to verify packaging, imports, UI wiring, or basic result rendering without model weights or GPU access.

```bash
python scripts/index.py --input data/images --index-name mock-demo --mock
python app.py --mock --index-name mock-demo
```

In the current implementation, `app.py --mock` automatically indexes `data/images` in memory. The CLI mock indexer is included for parity with the real indexing command and for future extensions.

Mock mode has deliberate limitations:

| Mock behavior | Meaning |
|---|---|
| Filename token overlap | A simple deterministic score, not semantic similarity. |
| Central annotation | A visual placeholder, not a model-derived explanation. |
| No checkpoint download | Suitable for smoke tests and demos only. |

## How retrieval works

The real path is intentionally thin because Byaldi owns the model loading, multi-vector encoding, index construction, and late-interaction search logic.

```mermaid
sequenceDiagram
    participant U as User
    participant G as Gradio UI
    participant R as VisualRetriever
    participant B as Byaldi
    participant I as Persisted index

    U->>G: Enter a natural-language question
    G->>R: search(query, k)
    R->>B: search(query, k)
    B->>B: Encode query into multiple vectors
    B->>I: Compare against indexed document vectors
    I-->>B: Candidate document vectors
    B->>B: Aggregate late-interaction scores
    B-->>R: Ranked result objects
    R-->>G: Normalized SearchResult objects
    G-->>U: Gallery, scores, and visual annotation
```

A typical Byaldi result contains a zero-based `doc_id`, a one-based `page_num`, a numeric `score`, optional metadata, and optionally a base64 representation when the index was configured to store the collection. This project sets `store_collection_with_index=False` by default to avoid unnecessarily increasing index storage. The application therefore attempts to resolve a filesystem path from metadata and displays the image when that path exists.

## Visual region highlighting

The repository distinguishes between **retrieval evidence** and **explanation evidence**. A high document-level retrieval score identifies a relevant page or image, but it does not automatically provide a trustworthy bounding box for the exact answer region.

The explanation module follows this policy:

1. If compatible metadata contains a four-value bounding box under `bbox` or `box`, the box is used.
2. If no box is available, the application displays a central region labeled as a heuristic fallback.
3. The fallback is intentionally explicit and must not be treated as a ground-truth patch attribution.

```mermaid
flowchart TD
    RES[Top-ranked result] --> META{Compatible bbox metadata?}
    META -->|Yes| BOX[Use supplied bounding box]
    META -->|No| FALLBACK[Use labeled heuristic region]
    BOX --> OUT[AnnotatedImage output]
    FALLBACK --> OUT
    OUT --> USER[User reviews visual evidence]
```

This design keeps the interface useful across Byaldi and `colpali-engine` versions whose public APIs may expose different levels of patch-level information. For research evaluation, replace the fallback with a checkpoint-specific patch-scoring implementation, human annotations, or a validated explanation method.

## Configuration reference

The main application accepts the following command-line arguments:

| Argument | Default | Description |
|---|---|---|
| `--index-name` | `demo` | Name of the Byaldi index to load, or the in-memory mock collection name. |
| `--index-root` | `.byaldi` | Directory containing persisted Byaldi indexes. |
| `--model` | `vidore/colqwen2-v1.0` | Hugging Face model identifier used during real indexing and loading. |
| `--mock` | Disabled | Runs without loading a model and uses deterministic mock retrieval. |
| `--share` | Disabled | Requests a temporary Gradio share URL. |

The indexer accepts:

| Argument | Default | Description |
|---|---|---|
| `--input` | Required | Directory or supported visual document path to index. |
| `--index-name` | `demo` | Output index name. |
| `--index-root` | `.byaldi` | Output index root. |
| `--model` | `vidore/colqwen2-v1.0` | Model checkpoint used for indexing. |
| `--overwrite` | Disabled | Rebuild an existing index with the same name. |
| `--mock` | Disabled | Skips model loading for a local mock workflow. |

## Testing and validation

The repository includes a smoke test that creates a temporary image, runs mock retrieval, and verifies that annotation returns an image of the expected size.

Run it without installing `pytest`:

```bash
python tests/run_smoke.py
```

The expected output is:

```text
smoke ok
```

You can also validate Python syntax for the main source files:

```bash
python -m compileall -q app.py src scripts
```

If `pytest` is installed, the test module can be executed through the standard test runner:

```bash
python -m pytest -q
```

## Performance and hardware

ColPali-family checkpoints are large multimodal models. Querying and especially indexing a substantial corpus is substantially more practical on a CUDA-capable GPU than on a CPU. Runtime depends on the checkpoint, image dimensions, corpus size, storage speed, GPU memory, and the installed PyTorch and Transformers versions.

For a first experiment, use a small corpus and confirm the full flow before indexing a large archive. Keep the index and model cache on fast local storage when possible. Measure retrieval quality with a query set and labeled relevant pages rather than inferring quality from latency alone.

## Limitations and research considerations

The project is a prototype and has several intentional limitations. Byaldi's public result interface provides ranked document information, but patch-level coordinates are not guaranteed across all versions. The visual box fallback is therefore only a UI aid. It should not be reported as a verified model explanation.

The current application retrieves images but does not generate a final natural-language answer from the visual evidence. A production RAG system would typically add a multimodal generation stage that receives the top-ranked image or page together with the user query.

Index compatibility is model- and version-dependent. Rebuild indexes when changing checkpoints, and pin dependencies for reproducible experiments. Before commercial deployment, review the licenses of the code, model checkpoints, datasets, and any document corpus.

The default application also assumes that a local result path can be resolved for gallery rendering. If an index is configured to store embedded document data instead, adapt `src/retrieval.py` and the UI layer to decode and display that representation.

## Troubleshooting

### The application cannot import Byaldi

Activate the virtual environment and reinstall the dependencies:

```bash
source .venv/bin/activate
pip install --upgrade -r requirements.txt
```

### Model loading fails or runs out of memory

Try a smaller compatible checkpoint, reduce the corpus size, verify that PyTorch sees the intended GPU, and avoid indexing duplicate copies of the same documents. CPU execution can validate the code path but may be slow and memory-intensive.

### PDF indexing fails

Install Poppler and verify that `pdfinfo` is available:

```bash
pdfinfo -v
```

Then rerun the indexer from the activated virtual environment.

### Results are returned but the gallery is empty

The index may contain result metadata without a resolvable local path. Inspect the metadata returned by Byaldi and adapt the path resolution logic in `src/retrieval.py`. If the index was created elsewhere, ensure that the original document files are available at the expected paths.

### The highlighted box is labeled heuristic

This is expected when no compatible bounding-box metadata is available. The label is intentional: the current public retrieval result does not guarantee a patch-level explanation. Use the top-ranked image as evidence, but do not interpret the fallback rectangle as a validated attribution.

## Extending the prototype

A natural next step is to add a multimodal answer-generation stage. The retrieved images could be passed to a vision-language model together with the original question, while the UI preserves the source image, retrieval score, and provenance.

Other useful extensions include a proper multi-vector database backend, batch indexing with progress reporting, document metadata filters, query history, user-provided relevance feedback, human bounding-box annotation, evaluation scripts for Recall@k and MRR, and a checkpoint-specific patch heatmap implementation.

A possible production-oriented evolution is:

```mermaid
flowchart LR
    INGEST[Ingestion service] --> IDX[Multi-vector index]
    IDX --> API[Retrieval API]
    API --> RERANK[Optional reranker]
    RERANK --> VLM[Multimodal answer model]
    API --> PROV[Evidence and provenance store]
    VLM --> RESP[Grounded response]
    PROV --> RESP
    RESP --> CLIENT[Web or chat client]
```

## License and references

The source code in this repository is provided under the MIT License. Third-party model checkpoints and libraries retain their own licenses and usage conditions.

The implementation and terminology are based on the following resources:

[1]: https://github.com/AnswerDotAI/byaldi "Byaldi: late-interaction multimodal retrieval wrapper"
[2]: https://github.com/illuin-tech/colpali "ColPali implementation and colpali-engine"
[3]: https://huggingface.co/vidore/colqwen2-v1.0 "ColQwen2 v1.0 model checkpoint"
[4]: https://pytorch.org/get-started/locally/ "Official PyTorch installation selector"
[5]: https://gradio.app/docs/gradio/annotatedimage "Gradio AnnotatedImage documentation"
[6]: https://gradio.app/docs/gradio/gallery "Gradio Gallery documentation"

## Acknowledgements

This prototype builds on the open-source multimodal retrieval ecosystem around ColPali, ColQwen2, `colpali-engine`, Byaldi, Hugging Face Transformers, PyTorch, Pillow, and Gradio. The project is intended as an experimental starting point for visual-memory systems and OCR-free document retrieval.
