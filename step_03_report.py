"""Save evidence and scores in readable files."""
import csv
import json

def write_report(output, report):
    name = report['document_id']
    (output / (name + '.json')).write_text(json.dumps(report, indent=2), encoding='utf8')
    lines = [f'# {name}', f"Status: {report['status']}; risk: {report['total_integrity_risk']}",
             report['explanations']]
    for key, value in report['scores'].items():
        lines.append(f"- {key}: {value if value is not None else 'N/A'}")
    lines.append('## Raw peer cosine (before threshold)')
    for other, score in report.get('raw_peer_cosine', {}).items():
        lines.append(f'- {other}: {score}')
    for label, hits in [('Peer', report['peer_matches']), ('External', report['external_matches'])]:
        for hit in hits:
            lines.extend([f"## {label}: {hit['matched_file']} ({hit['similarity_score']})",
                          f"Location: {hit['location']}", f"Query: {hit['query_passage']}",
                          f"Source: {hit['matched_passage']}"])
    (output / (name + '.md')).write_text('\n\n'.join(lines), encoding='utf8')


def write_csv(path, header, rows):
    with path.open('w', newline='', encoding='utf8') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
