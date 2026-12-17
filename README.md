# Leap Vision

A vision pipeline for generating accessible course materials from engineering lecture notes, handouts, and images.

The pipeline uses **GLM-OCR** for text and mathematical transcription, and **Gemma 3 12B** for instructional diagram descriptions and mathematical notation consistency checks.

## Supported Inputs

- **Board notes:** PDF files in `data/raw/boardnotes/`
- **Handouts:** PDF files in `data/raw/handouts/`
- **Images:** PNG files in `data/raw/images/`

PDFs are processed page by page. PNG images are processed individually.

## Setup

Requires Python 3.10+ and [Ollama](https://ollama.com/).

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Download the models:

```bash
ollama pull glm-ocr
ollama pull gemma3:12b
```

Ensure the Ollama server is running before executing the scripts.

## Usage

Place input files in the corresponding `data/raw/` directories.

For board notes:

```bash
python src/boardnotes_pipeline.py
```

For handouts and images:

```bash
python src/handouts_images_pipeline.py
```

The scripts use project-relative paths. Processing limits, model settings, and optional OCR-context comparisons can be configured near the top of each script.

## Outputs

Results are saved under `data/output/`, organized by source document.

Each processed document includes:

- `page_N_transcription.md` — Text and mathematical equations in Markdown/LaTeX.
- `page_N_diagrams_with_context.md` — Instructional diagram descriptions.
- `page_N_combined.md` — Combined transcription and descriptions.
- `complete_notes.md` — Combined output across pages.
- `consistency_review.md` — Potential mathematical notation inconsistencies.
- `run_metadata.json` — Processing metadata.

**Generated materials should be reviewed against the source documents before use.**