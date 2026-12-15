# Evaluation

## Setup and scope
Actual neural runs reported by the candidate on macOS, Python 3.12.4, MiniLM and Whisper tiny.en. All 13 unit tests passed (1.90 seconds, five SWIG deprecation warnings). The mandatory CLI also ran successfully. The unchanged synthetic dataset contains 14 submissions; broken.pdf and hindi_dialogue.mp4 were excluded as expected, leaving 12 valid documents and 66 unordered pairs (6 positive, 60 negative).

## Measured results

| Implementation / threshold | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original / 0.80 | 1 | 0 | 5 | 60 | 100% | 16.67% | 28.57% |
| Updated / 0.80 | 3 | 0 | 3 | 60 | 100% | 50% | 66.67% |
| Updated / 0.65 | 3 | 0 | 3 | 60 | 100% | 50% | 66.67% |
| Updated / 0.60 | 5 | 0 | 1 | 60 | 100% | 83.33% | 90.91% |
| Updated / 0.55 | 6 | 0 | 0 | 60 | 100% | 100% | 100% |

The original implementation also returned identical results at 0.75, 0.70 and 0.65. The updated default is 0.55 because it recovered all six labelled pairs without false positives in this development set. This is threshold tuning on the same dataset, not held-out validation. No claim of general 100% accuracy is made.

## Confusion matrix at 0.55

| Actual / predicted | Positive | Negative |
|---|---:|---:|
| Positive | 6 | 0 |
| Negative | 0 | 60 |

## Failure cases and trade-offs
- d2.docx vs d1.docx and d1.pdf: paraphrases scored 0.646069, below 0.65 and 0.80; detected at 0.60.
- d2.docx vs english.mp4: cross-modal paraphrase scored 0.565166, missed at 0.60 and detected at 0.55. ASR errors and paraphrasing can reduce cosine scores.
- Lower thresholds can flag independent answers on the same topic. Shared sentence removal can suppress genuine copying or miss modified templates. Independent same-topic negatives and new paraphrases are needed to validate the cutoff.
- Peer percentage is matched word coverage, not cosine or proof of copying. AI likelihood is an uncalibrated heuristic; AI classification accuracy was not validated. External matching covers only the local corpus; d4.docx matched the sample reference.
- Broken PDF and silent MP4 are reported as unknown, not clean submissions.

## Reproduce

```sh
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
python evaluate.py --reports reports
python -m pytest -q
```

Inspect matrix.csv, extracted_text, compared_passages and raw_peer_cosine in JSON reports. The release changes the default cutoff and documentation, not the extraction or matching algorithm used in the reported 0.55 run. Independent validation and assessment AI-use eligibility remain pending.
