"""Step 2: Compare text and estimate AI-writing regularity."""
import numpy as np
import re


def load_encoder(lexical=False):
    """Load the text model once per run. None means diagnostic mode."""
    if lexical:
        return None
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def embed(texts, encoder):
    """Turn each text into a unit-length vector."""
    if encoder is None:
        from sklearn.feature_extraction.text import HashingVectorizer
        vectorizer = HashingVectorizer(n_features=4096, alternate_sign=False,
                                      ngram_range=(1, 2), norm='l2')
        return vectorizer.transform(texts).toarray().astype('float32')
    return encoder.encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def filter_templates(rows, minimum=5):
    """Discount exact chunks shared by five or more distinct files."""
    owners = {}
    for row in rows:
        key = re.sub(r'\W+', ' ', row['text'].lower()).strip()
        if key not in owners:
            owners[key] = set()
        owners[key].add(row['file'])
    kept = []
    for row in rows:
        key = re.sub(r'\W+', ' ', row['text'].lower()).strip()
        if len(owners[key]) < minimum:
            kept.append(row)
    return kept


def matches(query, sources, query_vectors, source_vectors, threshold):
    """Return matched word coverage and the evidence for every match."""
    hits = []
    covered = 0
    total = sum(row['weight'] for row in query)
    for row, vector in zip(query, query_vectors):
        if not sources:
            continue
        scores = source_vectors @ vector  # cosine for normalized vectors
        found = False
        for index, source in enumerate(sources):
            # Never compare a document with itself.
            if source['file'] == row['file'] or scores[index] < threshold:
                continue
            found = True
            location = {}
            for key, value in row['location'].items():
                location['query_' + key] = value
            for key, value in source['location'].items():
                location['matched_' + key] = value
            hits.append({
                'matched_file': source['file'],
                'similarity_score': round(float(np.clip(scores[index], -1, 1)), 4),
                'query_passage': row['text'],
                'matched_passage': source['text'],
                'location': location,
            })
        # Count a query chunk only once, even if many sources match.
        if found:
            covered += row['weight']
    percentage = round(100 * covered / total, 2) if total else 0
    return percentage, hits


def ai_indicator(text):
    # Regular sentence lengths are only a weak AI-writing signal.
    lengths = []
    for sentence in re.split(r'[.!?]+', text):
        if sentence.strip():
            lengths.append(len(sentence.split()))
    if len(lengths) < 3:
        return None
    variation = np.std(lengths) / max(np.mean(lengths), 1)
    return round(float(100 * np.clip(1 - variation, 0, 1)),2)



def remove_shared_units(documents, minimum=5):
    """Remove shared long blocks or sentences before joining context windows."""
    owners = {}
    pieces = {}
    for name, units in documents.items():
        pieces[name] = []
        for text, location in units:
            # Keep punctuation in evidence; normalize only the lookup key.
            for sentence in re.split(r'(?<=[.!?])\s+', text.strip()):
                key = re.sub(r'\W+', ' ', sentence.lower()).strip()
                if not key:
                    continue
                pieces[name].append((sentence, location, key))
                if len(key.split()) >= 8:
                    owners.setdefault(key, set()).add(name)
    cleaned = {}
    for name, units in pieces.items():
        cleaned[name] = []
        for text, location, key in units:
            if len(owners.get(key, set())) < minimum:
                cleaned[name].append((text, location))
    return cleaned


def raw_best(query_vectors, source_vectors):
    """Maximum cosine before applying the detection threshold."""
    if len(query_vectors) == 0 or len(source_vectors) == 0:
        return None
    return round(float(np.clip(np.max(query_vectors @ source_vectors.T), -1, 1)), 6)
