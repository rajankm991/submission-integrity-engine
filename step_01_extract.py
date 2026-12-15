"""Read files and preserve evidence locations."""
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np


def extract(path, transcribe):
    """Return (text, location) pairs. Errors are handled by the runner."""
    suffix = path.suffix.lower()
    if suffix == '.pdf':
        import pymupdf
        with pymupdf.open(path) as doc:
            units = []
            for i, page in enumerate(doc):
                for block in page.get_text('blocks'):
                    if block[6] == 0:
                        units.append((block[4], {'page': i + 1}))
            return units
    if suffix == '.docx':
        from docx import Document
        doc = Document(path)
        # Word page numbers depend on layout; paragraph numbers are stable.
        units = []
        for i, paragraph in enumerate(doc.paragraphs):
            if paragraph.text.strip():
                units.append((paragraph.text, {'paragraph': i + 1}))
        return units
    if suffix == '.mp4':
        with tempfile.TemporaryDirectory() as tmp:
            wav = str(Path(tmp) / 'audio.wav')
            # Convert video audio to the mono 16 kHz format used by ASR.
            result = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(path),
                            '-vn', '-ac', '1', '-ar', '16000', wav],
                           check=False, capture_output=True, timeout=120)
            if result.returncode:
                raise ValueError('Silent audio, missing audio track or unreadable video: '
                                 + result.stderr.decode(errors='replace').strip())
            with wave.open(wav) as audio:
                samples = np.frombuffer(audio.readframes(audio.getnframes()),
                                        dtype='<i2').astype(float)
            if not len(samples) or np.sqrt(np.mean(samples ** 2)) < 10:
                raise ValueError('Silent audio')
            return transcribe(wav)
    if suffix == '.txt':
        return [(path.read_text(encoding='utf8'), {'paragraph': 1})]
    raise ValueError('Unsupported format')


def chunks(units, size=100, overlap=15):
    """Split text into overlapping word windows without losing locations."""
    if not 0 <= overlap < size:
        raise ValueError('Overlap must be smaller than chunk size')
    for text, location in units:
        words = re.sub(r'\s+', ' ', text).strip().split()
        for start in range(0, len(words), size - overlap):
            part = words[start:start + size]
            if part:
                # Count only new words after the first window.
                weight = len(part) if start == 0 else len(part) - overlap
                yield {'text': ' '.join(part), 'location': location, 'weight': weight}
            if start + size >= len(words):
                break


# Load Whisper only when the first video needs transcription.
_whisper_model = None

def transcribe(wav):
    global _whisper_model
    if _whisper_model is None:
        import whisper
        _whisper_model = whisper.load_model('tiny.en', device='cpu')
    result = _whisper_model.transcribe(wav, fp16=False, language='en')
    units = []
    for segment in result['segments']:
        if segment.get('no_speech_prob', 0) < 0.8:
            timestamp = f"{segment['start']:.2f} - {segment['end']:.2f} seconds"
            units.append((segment['text'], {'timestamp': timestamp}))
    return units


def contextual_chunks(units, size=100, overlap=15):
    """Combine nearby text after removing shared prompts; retain source ranges."""
    words = []
    locations = []
    for text, location in units:
        for word in text.split():
            words.append(word)
            locations.append(location)
    for start in range(0, len(words), size - overlap):
        end = min(start + size, len(words))
        location = dict(locations[start])
        last = locations[end - 1]
        for key in last:
            if last[key] != location.get(key):
                location[key + '_end'] = last[key]
        if 'timestamp_end' in location:
            location['timestamp'] = location['timestamp'].split(' - ')[0] + ' - ' + location.pop('timestamp_end').split(' - ')[-1]
        yield {'text': ' '.join(words[start:end]), 'location': location,
               'weight': end - start - (overlap if start else 0)}
        if end == len(words):
            break
