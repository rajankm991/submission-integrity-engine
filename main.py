"""Main pipeline and beginner-friendly interactive menu."""
import argparse
from pathlib import Path
import subprocess
import sys

from step_01_extract import extract, contextual_chunks, transcribe
from step_02_compare import load_encoder, embed, remove_shared_units, raw_best, matches, ai_indicator
from step_03_report import write_report, write_csv

SUPPORTED = {'.pdf', '.docx', '.mp4'}
ROOT = Path(__file__).resolve().parent


def run(args):
    # 1. Load documents. A broken file must not stop the entire batch.
    paths = getattr(args, 'files', None) or sorted(Path(args.input_dir).iterdir())
    supported_paths = []
    for path in paths:
        path = Path(path)
        if path.suffix.lower() in SUPPORTED:
            supported_paths.append(path)
    paths = supported_paths
    if len({p.name for p in paths}) != len(paths):
        raise ValueError('Choose files with distinct filenames.')
    if not paths:
        raise ValueError('No supported files found.')
    if not 0 <= args.threshold <= 1:
        raise ValueError('Threshold must be between 0 and 1.')
    encoder = load_encoder(args.lexical)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    documents, errors, rows, references = {}, {}, [], []
    extracted = {}
    for path in paths:
        try:
            if args.lexical and path.suffix.lower() == '.mp4':
                raise ValueError('Video not evaluated in lexical smoke mode')
            units = extract(path, transcribe)
            parts = list(contextual_chunks(units))
            if not parts:
                raise ValueError('No extractable text')
            documents[path.name] = ' '.join(text for text, _ in units)
            extracted[path.name] = units
        except Exception as error:
            errors[path.name] = str(error)
            print(f'Warning: {path.name}: {error}')

    # 2. Remove common templates and load the local external reference corpus.
    cleaned = remove_shared_units(extracted)
    for name, units in cleaned.items():
        for part in contextual_chunks(units):
            part['file'] = name
            rows.append(part)
    for path in sorted(Path(args.reference_dir).glob('*.txt')):
        try:
            for part in contextual_chunks(extract(path, transcribe)):
                part['file'] = 'reference/' + path.name
                references.append(part)
        except Exception as error:
            print(f'Warning: reference {path.name}: {error}')
    all_rows = rows + references
    vectors = embed([row['text'] for row in all_rows], encoder) if all_rows else []
    names = sorted(set(documents) | set(errors))
    eligible = {row['file'] for row in rows}
    summary, matrix = [], []

    # 3. Compare each document with peers and external references separately.
    for name in names:
        indices = []
        query = []
        for i, row in enumerate(rows):
            if row['file'] == name:
                indices.append(i)
                query.append(row)
        query_vectors = vectors[indices] if indices else []
        peer, hits = matches(query, rows, query_vectors, vectors[:len(rows)], args.threshold)
        external, external_hits = matches(query, references, query_vectors,
                                          vectors[len(rows):], args.threshold)
        peer = peer if query and len(eligible - {name}) else None
        external = external if query and references else None
        available = [score for score in (peer, external) if score is not None]
        if not available:
            risk = 'UNKNOWN'
        elif max(available) >= 50:
            risk = 'HIGH'
        elif max(available) > 0:
            risk = 'MEDIUM'
        else:
            risk = 'LOW'
        raw_scores = {}
        for other in names:
            if other == name:
                continue
            other_indices = [i for i, row in enumerate(rows) if row['file'] == other]
            raw_scores[other] = raw_best(query_vectors, vectors[other_indices] if other_indices else [])
        # 4. Keep AI estimation separate: it is not evidence of copying.
        report = {
            'document_id': name,
            'status': 'ERROR' if name in errors else ('OK' if query else 'NO_NON_TEMPLATE_TEXT'),
            'total_integrity_risk': risk,
            'scores': {'peer_similarity_percentage': peer,
                       'external_similarity_percentage': external,
                       'ai_generated_probability': ai_indicator(documents[name]) if query else None},
            'peer_matches': hits,
            'raw_peer_cosine': raw_scores,
            'threshold': args.threshold,
            'extracted_text': documents.get(name),
            'compared_passages': query,
            'multimodal_matches': [hit for hit in hits if name.endswith('.mp4') != hit['matched_file'].endswith('.mp4')],
            'external_matches': external_hits,
            'explanations': errors.get(name, 'Scores are approximate matched word coverage. '
                                       'Null means unavailable. AI indicator is uncalibrated. Human review required.'),
            'backend': 'lexical smoke test' if args.lexical else 'MiniLM',
        }
        # 5. Save exact passages and source locations for human verification.
        write_report(output, report)
        summary.append([name, report['status'], peer, external, report['scores']['ai_generated_probability']])
        matrix_row = [name]
        for other in names:
            matrix_row.append(raw_scores.get(other))
        matrix.append(matrix_row)
        print(f'{name}: peer={peer}, external={external}, risk={risk}')
    write_csv(output / 'summary.csv', ['document_id', 'status', 'peer_similarity_percentage',
                                      'external_similarity_percentage', 'ai_generated_probability'], summary)
    write_csv(output / 'matrix.csv', ['document_id'] + names, matrix)
    print(f'Reports saved to {output.resolve()}')


def menu():
    while True:
        print('\nAI PLAGIARISM CHECKER\n1. Check my own file\n2. Compare two files\n'
              '3. Check complete folder\n4. Run sample dataset\n5. Run evaluation\n6. Exit')
        choice = input('Enter choice: ').strip()
        if choice == '6':
            return
        try:
            args = parser().parse_args([])
            if choice in ('1', '2'):
                args.files = []
                for i in range(int(choice)):
                    path = input(f'File {i+1} path: ').strip().strip(chr(34)).strip(chr(39))
                    args.files.append(Path(path).expanduser())
                args.output_dir = str(ROOT / 'personal_reports')
            elif choice == '3':
                args.input_dir = input('Folder path: ').strip().strip(chr(34)).strip(chr(39))
                args.output_dir = str(ROOT / 'personal_reports')
            elif choice == '5':
                subprocess.run([sys.executable, str(ROOT / 'evaluate.py'), '--reports', str(ROOT / 'reports')], cwd=ROOT, check=True)
                continue
            elif choice != '4':
                print('Choose 1 to 6.')
                continue
            run(args)
        except Exception as error:
            print(f'Unable to complete: {error}')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input_dir', default=str(ROOT / 'sample_submissions'))
    p.add_argument('--output_dir', default=str(ROOT / 'reports'))
    p.add_argument('--reference_dir', default=str(ROOT / 'references'))
    p.add_argument('--threshold', type=float, default=.55, help="Cosine cutoff (sample-calibrated default: 0.55)")
    p.add_argument('--lexical', action='store_true', help='Diagnostic only; skips videos')
    return p


if __name__ == '__main__':
    if len(sys.argv) == 1:
        menu()
    else:
        run(parser().parse_args())
