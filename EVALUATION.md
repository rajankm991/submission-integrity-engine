# Evaluation

## Setup and scope

The pipeline was executed in GitHub Codespaces (Ubuntu 24.04) using MiniLM embeddings, Whisper tiny.en, FFmpeg and a peer similarity threshold of 0.65. The current dataset contains 14 submissions: six PDFs (including one empty file), five DOCX files and three MP4 clips.

Twelve documents produced extractable text. `broken.pdf` and `hindi_dialogue.mp4` were excluded from pairwise evaluation. The corrected manifest identifies five exact-copy PDF/DOCX pairs. Video relationships remain unverified.

## Measured results

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.65 | 5 | 0 | 0 | 61 | 100% | 100% | 100% |

The evaluator considered 66 unordered pairs among 12 valid documents. All five labelled positive pairs were detected. No labelled positive pairs were left unevaluated. These results are provisional because the evaluator treats unlabelled pairs, including those involving two videos, as negatives. They are not evidence of general plagiarism detection accuracy or held-out performance.

## Confusion matrix at 0.65

| Actual / predicted | Positive | Negative |
|---|---:|---:|
| Positive | 5 | 0 |
| Negative | 0 | 61 |

## Observed pipeline behavior

- All five PDF/DOCX duplicate pairs received 100% peer similarity coverage and HIGH risk.
- `english.mp4` and `hindi.mp4` received 0% peer similarity and LOW risk. Their ground-truth relationships are unverified, so these outputs do not establish correct negative classifications.
- `broken.pdf` and `hindi_dialogue.mp4` received UNKNOWN risk.
- All valid documents received 0% external similarity against the current local reference corpus. External detection accuracy was not established by this run.
- All 13 unit tests passed in 0.58 seconds.

## Failure analysis and trade-offs

1. **Empty PDF:** `broken.pdf` could not be opened. The pipeline logged a warning and continued processing other files. This is expected graceful handling, not successful extraction. Scanned PDFs would require an OCR fallback.
2. **Video transcription:** `hindi_dialogue.mp4` produced no extractable text. The English-only Whisper model is a limitation for Hindi speech. A multilingual model or English-language test clips, together with manually verified transcripts, would improve validation. The cause of this particular extraction failure has not been independently isolated.
3. **Incomplete benchmark coverage:** The current manifest verifies exact duplicates, but does not establish paraphrase detection, cross-modal duplication, benign-template handling or AI authorship accuracy. Additional independently labelled examples and explicit exclusion of unknown labels are needed.

MiniLM provides compact 384-dimensional embeddings and is suitable for CPU-based semantic matching. NumPy cosine similarity is simple and exact for small datasets but exhaustive comparisons become expensive as the number of chunks grows. An approximate nearest-neighbor index such as HNSW could improve production scalability. Lower thresholds may improve recall while increasing false positives on related topics. Threshold selection requires a separate validation dataset.

Peer similarity percentage represents matched word coverage, not proof of plagiarism. AI likelihood is an uncalibrated heuristic, and external similarity is limited to the local reference corpus.

## Reproduce

From the repository root, after installing the requirements and FFmpeg:

```sh
python main.py --input_dir ./sample_submissions --output_dir ./reports_final --threshold 0.65
python evaluate.py --reports reports_final
python -m pytest -q
```

Inspect the generated JSON and Markdown audit reports and aggregate similarity matrix for matching passages and source locations.

## Conclusion

The current run demonstrates exact-copy detection, batch processing and graceful handling of unreadable inputs. The reported metrics describe the current manifest-based evaluation only. Cross-modal, paraphrase, external-reference and AI detection performance require further labelled validation.
