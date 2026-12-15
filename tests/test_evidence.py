from pathlib import Path
import numpy as np
import pytest
from step_01_extract import extract, chunks
from step_02_compare import matches


def test_cross_modal_evidence():
    # Controlled vectors test matching and citations, not actual ASR accuracy.
    pdf = {'file': 'a.pdf', 'text': 'same words', 'location': {'page': 2}, 'weight': 2}
    video = {'file': 'b.mp4', 'text': 'same words', 'location': {'timestamp': '0 - 5 seconds'}, 'weight': 2}
    vectors = np.array([[1., 0.]])
    score, hits = matches([pdf], [video], vectors, vectors, .8)
    assert score == 100
    assert hits[0]['location']['query_page'] == 2
    assert hits[0]['location']['matched_timestamp'] == '0 - 5 seconds'


def test_broken_pdf():
    with pytest.raises(Exception):
        extract(Path('sample_submissions/broken.pdf'), None)


def test_external_evidence():
    query = {'file': 'a.pdf', 'text': 'same words', 'location': {'page': 1}, 'weight': 2}
    source = dict(query, file='reference/a.txt')
    vectors = np.array([[1., 0.]])
    score, hits = matches([query], [source], vectors, vectors, .8)
    assert score == 100 and hits[0]['matched_file'] == 'reference/a.txt'
