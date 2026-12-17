# Document Parser API

**A multi-strategy OCR and structured data extraction service for certificates of analysis.**

Document Parser API transforms certificate images into machine-readable text and structured records through a Python REST service. It combines computer vision, local Tesseract OCR, heuristic candidate scoring, and domain-specific pattern matching to reduce repetitive transcription and support downstream document workflows.

Built for printed certificate layouts with German and English text. This is a rule-based OCR prototype rather than a general-purpose document understanding model or a certified quality-control system.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-REST%20API-20232A?logo=flask&logoColor=white) ![Tesseract](https://img.shields.io/badge/Tesseract-OCR-287D67) ![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)

[Product overview](#product-overview) · [OCR pipeline](#ocr-pipeline) · [Field extraction](#certificate-field-extraction) · [Architecture](#architecture) · [API reference](#api-reference) · [Getting started](#getting-started) · [Roadmap](#roadmap)

---

## Product overview

Manufacturing and laboratory certificates often arrive as scans or images, with identifiers, dates, specifications and test results embedded in printed layouts. Extracting these values manually is repetitive and susceptible to transcription errors.

This project explores an automated workflow for making those documents searchable, structured and easier to integrate with other applications.

![Complete document processing workflow: upload, validation, OCR, raw or structured output, and optional export](assets/portfolio/product-workflow.svg)

| Capability | Implementation |
| --- | --- |
| Single document parsing | Upload an image and receive a structured certificate record with the selected OCR text. |
| Batch parsing | Process up to 10 uploaded files sequentially with per-file results. |
| Raw OCR | Return the selected text without domain-specific field extraction. |
| Image enhancement | Generate multiple contrast, grayscale, thresholded and edge-enhanced variants. |
| Candidate ranking | Rank OCR attempts using certificate-specific text heuristics. |
| Structured extraction | Map recognized information to a certificate schema and test-result rows. |
| Export | Convert client-submitted records into JSON, CSV or Excel files. |
| API exploration | Included Postman collection and self-describing API endpoint. |

> **Data integrity:** The current parser may substitute predefined expected test values when OCR does not identify a measurement. These values are not marked as inferred in the response. Treat the output as a draft requiring review, not as verified laboratory results or a basis for compliance or product release decisions.

## OCR pipeline

A single OCR configuration may not work equally well across scanned images, low-contrast documents, and different text arrangements. Instead, the parser generates image variants, evaluates multiple Tesseract configurations, and selects the best-scoring text.

![Multi-strategy OCR pipeline showing five input variants, five page segmentation configurations, heuristic ranking and candidate selection](assets/portfolio/ocr-pipeline.svg)

### Image preprocessing

| Variant | Processing |
| --- | --- |
| Original | Pass the original image to OCR without altering it. |
| Contrast and sharpening | Pillow contrast enhancement, sharpening and unsharp masking; save at 300 DPI metadata. |
| Grayscale and resize | Grayscale conversion, contrast enhancement, and 2× Lanczos resampling; save at 600 DPI metadata. |
| Adaptive contrast and threshold | OpenCV grayscale, CLAHE, bilateral filtering, morphological closing and Otsu thresholding. |
| Edge enhancement | Canny edges blended with the grayscale image. |

The original and up to four enhanced variants each run through five named OCR configurations using the German and English language models (`deu+eng`).

This produces **up to 25 OCR attempts per image** when all variants and configurations succeed. The number of successful attempts is included in the response; it is not a quality score.

### Candidate selection

The scoring function evaluates:

- Text length and expected German certificate keywords.
- Date and decimal patterns.
- Recognizable certificate numbers and product-code patterns.
- A penalty for a high proportion of garbled characters.

The highest-scoring candidate is chosen for processing. This is a domain-specific ranking heuristic, **not** a statistically calibrated confidence metric or a measured OCR accuracy percentage. The current implementation selects one candidate rather than combining fields across candidates.

## Certificate field extraction

After OCR, regular expressions and a typed Python dataclass transform the selected text into a structured certificate record.

![Illustrative certificate image and mapped JSON fields, with a warning about predefined test-value substitution](assets/portfolio/certificate-extraction.svg)

The illustration uses synthetic data; it is not a real certificate or a measured parser response.

### Certificate data model

| Field group | Response fields |
| --- | --- |
| Identification | `certificate_number`, `product`, `product_number` |
| Traceability | `batch_number`, `customer_order_number`, `customer_order_number_2` |
| Dates | `manufacturing_date`, `expiry_date` |
| Specification | `specification`, `version` |
| Test results | `summary`, `detailed_table`, `headers` within `test_results` |

Metadata fields can be null. The current first-match logic does not reliably populate the second customer-order number, and `version` has no implemented extraction pattern.

### Domain-specific test parameters

The parser contains predefined definitions for these certificate test types:

| Parameter | German label / name | Unit |
| --- | --- | --- |
| Refractive index | Brechungsindex | Dimensionless |
| Density | Dichte | g/ml |
| MIT | MIT | % |
| BIT | BIT | % |
| Appearance | Äußeres / Aussehen | Qualitative |

The test definitions include configured specification ranges, expected results and method identifiers specific to the original document template. They are accessible through `GET /api/test-parameters`. They are **not universal product specifications**.

The parser builds both a summary and a detailed table with the following columns:

`Parameter` · `Specification` · `Result` · `Unit` · `Method`

**Current limitation:** Numeric extraction prefers the first value in the predefined range, which may select a specification bound rather than a measured result. Missing, unrecognized, or out-of-range results may be replaced with expected values. This behavior must be corrected before relying on the structured output for real certificate decisions.

## Architecture

The application is a single Flask service. It invokes the local Tesseract engine, processes temporary image files, and returns JSON responses or downloadable exports without a database, task queue, or external OCR service.

![System architecture showing client, Flask API, parsing routes, export routes, OCR engine, serialization and temporary storage](assets/portfolio/system-architecture.svg)

### Main components

| Component | Responsibility |
| --- | --- |
| Flask routes | Upload handling, request validation, endpoint responses and errors. |
| `AdvancedDocumentParser` | Image enhancement, OCR execution, candidate scoring and structured extraction. |
| `CertificateData` | Dataclass defining certificate metadata and test results. |
| Pillow / OpenCV / NumPy | Image transformations and enhancement. |
| pytesseract / Tesseract | Local text recognition with German and English models. |
| pandas / openpyxl | CSV flattening and Excel workbook generation. |
| Temporary files | Intermediate images and export artifacts. |

### Engineering decisions

- **Local OCR engine.** Text recognition runs without a paid cloud OCR or LLM API. The service still requires sufficient local CPU and memory.
- **Multi-pass processing.** Preprocessing and segmentation variants provide different recognition candidates rather than relying on one image transformation.
- **Domain-aware ranking.** Certificate keywords and patterns influence candidate selection, reducing dependence on raw text length alone.
- **Structured response contract.** A dataclass organizes metadata and results for programmatic consumers.
- **Batch and export separation.** Batch uploads return per-file outcomes, while the export endpoint accepts submitted records independently of OCR processing.

## API reference

Base URL for local development: `http://localhost:5000`

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/api` | API discovery and endpoint descriptions. |
| GET | `/api/health` | Service status, timestamp and version. |
| GET | `/api/supported-formats` | Advertised extensions and upload limits. |
| GET | `/api/test-parameters` | Configured domain-specific parameter definitions. |
| POST | `/api/parse` | Parse one document; multipart field `file`. |
| POST | `/api/parse/batch` | Parse up to ten documents; repeated multipart field `files`. |
| POST | `/api/ocr-text` | Extract selected raw OCR text; multipart field `file`. |
| POST | `/api/export/<format>` | Download submitted data as `json`, `csv`, or `excel`. |

### Single document

```bash
curl -X POST \
  -F "file=@certificate.jpg" \
  http://localhost:5000/api/parse
```

The response contains `success`, `message`, and a `data` object with `file_path`, `best_ocr_text`, `all_ocr_attempts`, `parsed_data` and `processing_timestamp`. The internal temporary file path is currently returned even though the uploaded file is normally removed.

### Batch processing

```bash
curl -X POST \
  -F "files=@certificate-1.jpg" \
  -F "files=@certificate-2.jpg" \
  http://localhost:5000/api/parse/batch
```

The response includes a results array, `total_files` and `successful_parses`. Inspect individual results: a successful batch response does not mean every document was parsed successfully or accurately.

### Raw OCR text

```bash
curl -X POST \
  -F "file=@certificate.jpg" \
  http://localhost:5000/api/ocr-text
```

Returns the selected `ocr_text` and `strategies_used` without populating certificate fields.

### Export structured data

JSON export preserves the submitted payload. CSV and Excel expect an object with a top-level `parsed_data` property, or an array of such objects. For example:

```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{"parsed_data":{"certificate_number":"123456","product":"Sample Product","test_results":{"summary":{}}}}' \
  http://localhost:5000/api/export/csv \
  -o certificates.csv
```

| Format | Output |
| --- | --- |
| JSON | The submitted payload as a JSON download. |
| CSV | One flattened row per record, combining metadata and test summary. |
| Excel | Basic information and, when available, separate detailed test-result sheets. |

For real parsed responses, submit the inner `data` object from single parsing or each successful batch result's `data` object. Review or correct all values before export.

Import the [Postman collection](Document%20Parser%20API.postman_collection.json) for interactive requests. Its batch field is correctly named `files`; use the structured payload above for CSV/Excel rather than its generic example body.

### Upload and error behavior

- Image extensions: PNG, JPG, JPEG, TIFF and BMP.
- PDF is included in the extension allowlist, but the code does not implement PDF rasterization or multi-page extraction. Convert PDFs to images before uploading.
- Flask is configured for a **16 MB total request limit**, not 16 MB per file in a batch.
- Invalid or missing uploads typically return 400; oversized single-parse requests return 413; processing exceptions generally return 500.
- OCR failures can also yield empty text or incomplete/fallback records without an error status; do not equate HTTP 200 with accurate extraction.

## Technology stack

| Area | Technology |
| --- | --- |
| Language | Python |
| REST service | Flask, Flask-CORS, Werkzeug |
| OCR | Tesseract, pytesseract |
| Computer vision | OpenCV, Pillow, NumPy |
| Extraction | Python regular expressions and dataclasses |
| Export | pandas, openpyxl, JSON |
| API exploration | Postman, curl |

## Getting started

### Prerequisites

- A Python 3 environment compatible with the dependencies (Python 3.10+ is a practical starting point; no pinned Python version is declared).
- Tesseract installed and accessible on the system PATH.
- German and English Tesseract language data. Verify both with `tesseract --list-langs`.

On Debian or Ubuntu:

```bash
sudo apt-get install tesseract-ocr tesseract-ocr-deu tesseract-ocr-eng
```

On macOS, install Tesseract and its language data through Homebrew. On Windows, install the Tesseract executable, add the language packs, and set the executable path if necessary.

### Run locally

```bash
git clone https://github.com/dot-create/ocr.git
cd ocr
python -m venv .venv
source .venv/bin/activate
pip install flask flask-cors pillow pytesseract opencv-python numpy pandas openpyxl
python api.py --host localhost --port 5000
```

Windows PowerShell activation: `.venv\Scripts\Activate.ps1`.

Check the local API:

```bash
curl http://localhost:5000/api/health
```

### Deployment note

The WSGI entry point is `api:app`, not `app:app`. The built-in development server is intended for local use. Before deployment, address the reliability and access-control items below, configure environment-driven settings, and use a production WSGI server.

## Project status and roadmap

**Source-reviewed prototype.** The repository includes the core OCR implementation, REST endpoints and Postman collection. No accuracy benchmark, automated test suite, or production workload measurement is present. This documentation was checked against source code; full OCR execution was not performed.

| Priority | Improvement |
| --- | --- |
| Critical | Remove default expected-result substitution; preserve missing and out-of-range values, distinguish specifications from actual measurements, and report provenance and review status. |
| High | Validate decoded file content and dimensions, cap OCR runtime and resource use, and reject empty or failed OCR responses appropriately. |
| High | Restrict access and CORS for deployment; remove hardcoded configuration, internal paths and sensitive document values from responses/logs. |
| High | Ensure temporary files are cleaned up on every success/failure path, including exports. |
| High | Build a labeled synthetic or consented fixture set and measure field-level accuracy, missing-field and false-extraction rates. |
| Next | Add actual PDF rendering, reliable multi-page handling, flexible template configuration and more robust table extraction. |
| Next | Pin dependencies and create unit, integration, batch and export tests. |

## Repository structure

```text
ocr/
├── api.py
├── Document Parser API.postman_collection.json
├── assets/
│   └── portfolio/
│       ├── product-workflow.svg
│       ├── ocr-pipeline.svg
│       ├── certificate-extraction.svg
│       └── system-architecture.svg
└── README.md
```

No explicit license file is currently included. Review usage permissions before redistribution.

---

**Project showcase — Ahmad Raza** · [GitHub profile](https://github.com/dot-create)

*All diagrams are explanatory illustrations based on the implementation, not screenshots, real certificate records, or benchmark results.*
