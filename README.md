# Multimodal Submission Integrity Engine
Multimodal integrity checking for the Unstop AI/ML assessment.

## Setup
Python 3.10 or 3.11 recommended. Install FFmpeg on PATH (macOS: `brew install ffmpeg`; Ubuntu: `sudo apt install ffmpeg`). From repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --input_dir sample_submissions --output_dir reports
python evaluate.py --reports reports
python -m pytest -q
```
Windows activation: `.venv\Scripts\activate`. First full run downloads MiniLM and Whisper tiny.en weights; internet access is needed. Sample media is already included.

## Methodology and assumptions
PDF blocks retain page numbers; DOCX paragraphs retain paragraph indices; Whisper produces timestamped speech segments. Shared normalized sentences of at least eight words appearing in five or more files are removed before joining nearby units into 100-word windows with 15-word overlap. Source ranges are preserved. This may remove widely copied substantive text or miss modified prompts. Short ASR segments now share context. Scanned PDFs and DOCX tables are not supported. English is assumed.

MiniLM produces 384-dimensional normalized vectors. NumPy dot products are cosine similarity. Default threshold 0.55 was selected on the included synthetic development dataset; independent validation is pending. Override with --threshold. Self-matches are excluded by filename. Percentage is approximate weighted coverage of query chunks with at least one match; it is not a probability of misconduct. Each chunk contributes once even with multiple matches. Overlap weighting counts only newly introduced words; attribution remains approximate. External matching uses a synthetic local reference, not live web search. AI indicator = 100 × clipped (1 − coefficient of variation of sentence lengths); fewer than three sentences returns null. It is uncalibrated and may flag regular human writing; the schema field is retained for compatibility. Risk is HIGH for peer/external coverage >=50%, MEDIUM for nonzero coverage, LOW otherwise. AI alone does not determine risk. Errors and template-only submissions have unknown risk. Matrix stores maximum raw cosine before threshold; blank means unavailable or self-match; consult status in summary.csv. No direction of copying is inferred.

## Scaling to 10,000 submissions
Use object storage for immutable uploads and a database for submission IDs, status and chunk metadata. Queue extraction, ASR, embedding and reporting as separate idempotent tasks; use bounded concurrency, retries, dead-letter queues and content hashes. CPU workers handle PDF/DOCX; GPU workers batch ASR and embedding. Index only within authorized challenge partitions. Build an HNSW index after ingestion, retrieve top candidates and rerank exact cosine with self-exclusion; oversample candidates to avoid missing peers. Use a versioned index snapshot for consistent batch reports. At 20 chunks per submission, 200k × 384 × 4 bytes = 307.2 MB raw vectors, excluding graph and metadata. Flat all-pairs search entails 40 billion chunk comparisons; ANN reduces work at a recall cost. Measure ANN recall against a flat subset. If 2,000 videos average 30 seconds, total audio is 16.7 hours; at hypothetical 5x real-time a GPU needs about 3.3 GPU-hours before overhead. Actual throughput and cost require benchmarking; multiply measured worker-hours by provider rates, plus storage and egress. Monitor queue lag, p95 latency, failures and recall. Limit evidence output per document in production and retain full evidence in paginated storage. Encrypt data and enforce retention and reviewer access.

## Evaluation
See EVALUATION.md for the latest recorded run in GitHub Codespaces (Ubuntu 24.04), using MiniLM, Whisper tiny.en and a threshold of 0.65. The default pipeline threshold remains 0.55; the evaluation explicitly overrides it.

The dataset contains 14 submissions, of which 12 produced extractable text. The corrected manifest identifies five exact-copy PDF/DOCX pairs. The recorded evaluation yielded TP=5, FP=0, FN=0 and TN=61 (66 pairs), with precision, recall and F1 of 100%. All 13 unit tests passed in the recorded run.

These results are provisional: unverified video relationships are treated as negatives by the evaluator. They do not establish independent accuracy, paraphrase detection, cross-modal duplication detection, external matching or AI authorship accuracy.

Reproduce the recorded evaluation from the repository root:

```sh
python main.py --input_dir ./sample_submissions --output_dir ./reports_final --threshold 0.65
python evaluate.py --reports reports_final
python -m pytest -q
```

## AI assistance disclosure
ChatGPT was used for development assistance, including generating substantial implementation code, synthetic samples, tests and documentation, as well as debugging and refinement. The candidate ran the installation, unit tests and neural evaluation locally and supplied the results. This assistance extends beyond boilerplate and debugging; eligibility under the assessment rules should be confirmed before submission.

## Simple terminal menu
Run `python main.py`. Choose 1 for a personal PDF/DOCX/MP4, 2 for two files, 3 for a folder, 4 for sample data, 5 for sample evaluation, 6 to exit. Personal reports go to personal_reports; sample reports go to reports. Use distinct filenames. Single-file peer score is null (N/A). External score only covers the local TXT corpus; add authorized reference texts to references/. Use a fresh output directory for each independent evaluation to avoid stale reports.

## Code walkthrough
- main.py: menu, orchestration, score assembly.
- step_01_extract.py: file parsing, locations, overlapping word windows.
- step_02_compare.py: embeddings, template filtering, cosine matching and AI heuristic.
- step_03_report.py: JSON, Markdown and CSV output.

Start with the runner, then follow the numbered processing modules (01 → 02 → 03). The runner keeps its required assignment filename. The default backend requires MiniLM and Whisper downloads. `--lexical` is diagnostic only.

## Repository layout

The entry point is `main.py`. The numbered modules follow processing order. `evaluate.py` measures performance against the included ground truth. Diagnostic results are recorded in EVALUATION.md.

### Assignment-compatible command

The main entry point is `main.py`. The small `run_integrity_check.py` wrapper preserves the required evaluator command:

```bash
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```
