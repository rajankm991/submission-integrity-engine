"""Evaluate peer matches against the unchanged sample manifest."""
import argparse
import itertools
import json
from pathlib import Path


def evaluate(folder):
    manifest = json.loads((Path(__file__).parent / 'sample_submissions/dataset_manifest.json').read_text())
    reports = {}
    for path in Path(folder).glob('*.json'):
        report = json.loads(path.read_text())
        if 'document_id' in report:
            reports[report['document_id']] = report
    if not reports:
        raise ValueError('No document reports found')
    valid = {name for name in reports if reports[name]['status'] == 'OK'}
    truth = {tuple(sorted(pair)) for pair in manifest['positive_pairs']}
    possible = set(itertools.combinations(sorted(valid), 2))
    expected = truth & possible
    predicted = set()
    for name in valid:
        for hit in reports[name]['peer_matches']:
            pair = tuple(sorted((name, hit['matched_file'])))
            if pair in possible:
                predicted.add(pair)
    tp = len(predicted & expected)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    tn = len(possible - predicted - expected)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    missed = []
    for a, b in sorted(expected - predicted):
        missed.append({'pair': [a, b], 'raw_cosine': reports[a].get('raw_peer_cosine', {}).get(b)})
    return dict(valid_documents=len(valid), excluded=sorted(set(reports)-valid),
                expected_positive_pairs=len(truth), unevaluated_positive_pairs=sorted(truth-possible),
                TP=tp, FP=fp, FN=fn, TN=tn, precision=precision, recall=recall,
                F1=2*precision*recall/(precision+recall) if precision+recall else 0,
                false_negatives=missed, false_positives=sorted(predicted-expected))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', default='reports')
    args = parser.parse_args()
    print(json.dumps(evaluate(args.reports), indent=2))
