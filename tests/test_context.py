import numpy as np
from step_01_extract import contextual_chunks, extract
from step_02_compare import remove_shared_units, raw_best
from pathlib import Path


def test_video_context():
    parts = list(contextual_chunks([('first sentence', {'timestamp': '0 - 2 seconds'}), ('second sentence', {'timestamp': '2 - 4 seconds'})]))
    assert len(parts) == 1
    assert parts[0]['text'] == 'first sentence second sentence'
    assert parts[0]['location']['timestamp'] == '0 - 4 seconds'


def test_actual_sample_prompt_removal():
    documents = {}
    for path in Path('sample_submissions').glob('*'):
        if path.suffix in ('.pdf', '.docx') and path.stat().st_size:
            documents[path.name] = extract(path, None)
    cleaned = remove_shared_units(documents)
    for units in cleaned.values():
        assert 'Assess the proposed initiative' not in ' '.join(text for text, _ in units)
        assert units


def test_raw_below_threshold():
    assert raw_best(np.array([[1., 0.]]), np.array([[.6, .8]])) == .6


def test_context_overlap():
    parts = list(contextual_chunks([('word '*200, {'page': 1})]))
    assert sum(part['weight'] for part in parts) == 200
