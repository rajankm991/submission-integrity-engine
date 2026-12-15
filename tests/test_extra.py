from step_01_extract import chunks, extract
from pathlib import Path
import pytest

def test_overlap_weight():
    parts = list(chunks([(' '.join(['word'] * 200), {'page': 1})]))
    assert sum(p['weight'] for p in parts) == 200

def test_silent_video():
    import shutil
    if not shutil.which('ffmpeg'):
        pytest.skip('FFmpeg unavailable')
    with pytest.raises(ValueError, match='Silent audio'):
        extract(Path('sample_submissions/silent.mp4'), lambda _: [])
