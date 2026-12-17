from pathlib import Path
import hashlib
import json
import time

import pymupdf
from ollama import chat

# ---------------- CONFIGURATION ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = PROJECT_ROOT / "data/raw/boardnotes"
OUTPUT_ROOT = PROJECT_ROOT / "data/output/glm_gemma_hybrid_v2"
# Specialized OCR model for text and mathematical transcription.
OCR_MODEL = 'glm-ocr'
# Vision-language model for accessible diagram descriptions.
VISION_MODEL = 'gemma3:12b'
# Reviews notation consistency; does not verify against source images.
REVIEW_MODEL = 'gemma3:12b'
RENDER_SCALE = 2.0
MAX_PDFS = None    # None = all PDFs
MAX_PAGES = None   # None = all pages
SKIP_COMPLETED = True

# Set to True to compare diagram descriptions with and without OCR context.
# Each variant has a separate cache/output file.
# Enable to generate both image-only and OCR-assisted descriptions.
COMPARE_CONTEXT = False
USE_TRANSCRIPTION_CONTEXT = True  # Used when COMPARE_CONTEXT = False

OCR_OPTIONS = {'temperature': 0, 'num_predict': 1800, 'repeat_penalty': 1.15}
VISION_OPTIONS = {'temperature': 0, 'num_ctx': 8192, 'num_predict': 1500, 'repeat_penalty': 1.15}
REVIEW_OPTIONS = {'temperature': 0, 'num_ctx': 8192, 'num_predict': 1200, 'repeat_penalty': 1.15}
# Non-overlapping batches; distant pages may not be compared.
REVIEW_BATCH_SIZE = 3

SYMBOL_HINTS = r'''Potential symbols include Cartesian unit vectors \hat{i}, \hat{j}, \hat{k},
Greek letters, dot products, vector arrows, matrices, subscripts and superscripts.
These are hints, NOT a list of symbols that must appear. Never add unsupported notation.'''

OCR_PROMPT = r'''Transcribe the visible handwritten and printed text and mathematical expressions
on this ONE page of technical lecture notes. Return Markdown with LaTeX equations.
Preserve exact mathematical notation, vector arrows, dot products, subscripts,
superscripts, roots, signs, fractions, matrices, and original reading order.
Do not solve, derive, explain, invent, or complete equations. Mark unreadable
content [UNCLEAR]. Do not transcribe diagram-only labels as standalone equations.
Keep variable formatting and labelling consistent where the image supports it.
Contextual vocabulary hints (do not force these symbols):
SYMBOL_HINTS
Return ONLY the transcription in Markdown.'''.replace('SYMBOL_HINTS', SYMBOL_HINTS)

DIAGRAM_PROMPT = '''You are describing instructional diagrams for accessibility.
Inspect the image, not just any accompanying transcription. Identify each meaningful
visual (diagrams, graphs, schematics, charts, flowcharts, geometry, etc.).
For each visual, provide a concise alt text and a detailed description of
visible shapes, axes, labels, directions, spatial relationships and annotations.
Do not assume the topic is forces. Do not invent values, labels, or relationships.
When a detail is unclear, say so. Do not repeat the page transcription.
Return Markdown with headings "Diagram 1", "Diagram 2", etc. If no instructional
visuals are present, return "No instructional diagrams identified."'''

REVIEW_PROMPT = r'''You are reviewing OCR transcriptions of technical lecture notes.
Identify POTENTIAL OCR errors, not opportunities to standardize correct notation.

CHECK 1: WITHIN-PAGE
- Compare symbols within the same derivation, including subscripts/superscripts,
  vector marks, unit vectors, operators, and matrix dimensions.
- Flag contradictions with nearby definitions only when there is concrete evidence.

CHECK 2: CROSS-PAGE
- Compare repeated equations, symbols, labels, and numerical values across pages.
- Distinguish possible OCR errors from intentional changes of examples or notation.

PRIORITIZATION RULES:
HIGH: suspected symbol substitutions, missing/extra vector components,
conflicting subscripts/superscripts, inconsistent notation in the same derivation.
MEDIUM: conflicting values in repeated equations, unexpected dimension changes,
different notation for what appears to be the same quantity.
DO NOT FLAG: identical repeated values, standard unit conventions, intentional
2D/3D transitions, or purely stylistic differences.

For each issue quote the suspicious expression exactly, identify the page(s),
explain the concrete reason for concern, assign HIGH or MEDIUM priority, and say
what to check in the source image. Do not invent errors or silently correct text.
You only have OCR text, NOT the original images: no correction is verified.
Return Markdown organized as: Within-page inconsistencies; Cross-page
inconsistencies; Potential OCR errors; Image verification checklist.
If there are no supported issues, state that explicitly.

TRANSCRIPTIONS:
'''


def fingerprint(*parts) -> str:
    payload = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]


def call_model(model: str, prompt: str, output_path: Path,
               image_path: Path | None = None, options: dict | None = None) -> str:
    """Cache by model, prompt, options and image bytes; save output and metadata."""
    options = options or {}
    image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest() if image_path else None
    key = fingerprint(model, prompt, options, image_hash)
    meta_path = output_path.with_suffix(output_path.suffix + '.meta.json')

    if SKIP_COMPLETED and output_path.exists() and meta_path.exists():
        try:
            metadata = json.loads(meta_path.read_text(encoding='utf-8'))
            if metadata.get('cache_key') == key and output_path.stat().st_size > 0:
                print(f'    cached: {output_path.name}', flush=True)
                return output_path.read_text(encoding='utf-8')
        except (OSError, ValueError):
            pass

    message = {'role': 'user', 'content': prompt}
    if image_path is not None:
        message['images'] = [str(image_path)]
    print(f'    generating {output_path.name} with {model} ...', flush=True)
    start = time.perf_counter()
    response = chat(model=model, messages=[message], options=options)
    content = response.message.content or ''
    if not content.strip():
        raise ValueError(f'Empty response from {model}')
    elapsed = time.perf_counter() - start
    output_path.write_text(content, encoding='utf-8')
    meta_path.write_text(json.dumps({
        'cache_key': key, 'model': model, 'options': options,
        'elapsed_seconds': round(elapsed, 2), 'image': str(image_path) if image_path else None,
        'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest()
    }, indent=2), encoding='utf-8')
    print(f'    done in {elapsed:.1f}s', flush=True)
    return content


def render_pages(pdf_path: Path, out: Path) -> list[Path]:
    images = []
    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, 1):
            if MAX_PAGES is not None and idx > MAX_PAGES:
                break
            target = out / f'page_{idx}.png'
            # Always rerender: a changed source PDF or render scale must not
            # leave stale page images in the inference cache.
            pix = page.get_pixmap(matrix=pymupdf.Matrix(RENDER_SCALE, RENDER_SCALE), alpha=False)
            pix.save(target)
            images.append(target)
    return images


def diagram_prompt(transcription: str, use_context: bool) -> str:
    if not use_context:
        return DIAGRAM_PROMPT
    return (DIAGRAM_PROMPT + '\n\nOCR TRANSCRIPTION (context only; may contain errors):\n'
            'Do not copy its equations or trust it over the visible image.\n'
            + transcription[:7000])


def combine_page(page_number: int, transcription: str, diagrams: str) -> str:
    return (f'# Page {page_number}\n\n## Transcription\n\n{transcription.strip()}\n\n'
            f'## Diagram descriptions\n\n{diagrams.strip()}\n')


def review_document(out: Path, pages: list[tuple[int, str]]) -> None:
    if not pages:
        return
    reports = []
    for start in range(0, len(pages), REVIEW_BATCH_SIZE):
        batch = pages[start:start + REVIEW_BATCH_SIZE]
        snippets = '\n\n'.join(f'=== PAGE {n} ===\n{text[:9000]}' for n, text in batch)
        prompt = REVIEW_PROMPT + snippets
        path = out / f'consistency_batch_{start // REVIEW_BATCH_SIZE + 1}.md'
        try:
            report = call_model(REVIEW_MODEL, prompt, path, options=REVIEW_OPTIONS)
            reports.append(f'## Batch {start // REVIEW_BATCH_SIZE + 1}\n\n{report}')
        except Exception as exc:
            reports.append(f'## Batch {start // REVIEW_BATCH_SIZE + 1}\n\nReview failed: {exc}')
    (out / 'consistency_review.md').write_text('\n\n---\n\n'.join(reports), encoding='utf-8')


def process_pdf(pdf_path: Path) -> None:
    out = OUTPUT_ROOT / pdf_path.stem
    out.mkdir(parents=True, exist_ok=True)
    images = render_pages(pdf_path, out)
    completed = []
    transcriptions = []
    for number, image_path in enumerate(images, 1):
        print(f'  Page {number}/{len(images)}', flush=True)
        prefix = f'page_{number}'
        try:
            transcription = call_model(OCR_MODEL, OCR_PROMPT,
                out / f'{prefix}_transcription.md', image_path, OCR_OPTIONS)
            transcriptions.append((number, transcription))

            variants = [False, True] if COMPARE_CONTEXT else [USE_TRANSCRIPTION_CONTEXT]
            diagram_results = {}
            for use_context in variants:
                label = 'with_context' if use_context else 'no_context'
                diagram_results[label] = call_model(
                    VISION_MODEL, diagram_prompt(transcription, use_context),
                    out / f'{prefix}_diagrams_{label}.md', image_path, VISION_OPTIONS)

            selected_label = 'with_context' if USE_TRANSCRIPTION_CONTEXT else 'no_context'
            selected = diagram_results[selected_label]
            combined = combine_page(number, transcription, selected)
            (out / f'{prefix}_combined.md').write_text(combined, encoding='utf-8')
            completed.append(combined)
        except Exception as exc:
            print(f'    ERROR page {number}: {exc}', flush=True)
            (out / f'{prefix}_error.txt').write_text(str(exc), encoding='utf-8')

    (out / 'complete_notes.md').write_text('\n\n---\n\n'.join(completed), encoding='utf-8')
    review_document(out, transcriptions)
    metadata = {
        'source_pdf': str(pdf_path), 'ocr_model': OCR_MODEL,
        'diagram_model': VISION_MODEL, 'review_model': REVIEW_MODEL,
        'pages_total': len(images), 'pages_completed': len(completed),
        'compare_context': COMPARE_CONTEXT,
        'selected_context_variant': USE_TRANSCRIPTION_CONTEXT,
        'consistency_scope': f'nonoverlapping batches of {REVIEW_BATCH_SIZE} pages',
        'note': 'Consistency reports are text-only suggestions, not verified corrections.'
    }
    (out / 'run_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'  Saved {len(completed)}/{len(images)} pages to {out}', flush=True)


def main() -> None:
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f'PDF input directory not found: {INPUT_DIR}')
    pdfs = sorted(INPUT_DIR.glob('*.pdf'))
    if MAX_PDFS is not None:
        pdfs = pdfs[:MAX_PDFS]
    if not pdfs:
        print(f'No PDFs found in {INPUT_DIR}')
        return
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for index, pdf in enumerate(pdfs, 1):
        print(f'PDF {index}/{len(pdfs)}: {pdf.name}', flush=True)
        try:
            process_pdf(pdf)
        except Exception as exc:
            print(f'  ERROR PDF {pdf.name}: {exc}', flush=True)


if __name__ == '__main__':
    main()
