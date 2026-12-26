"""Synthetic transcript edits and evaluation in surviving-original coordinates.

The edit metadata is for evaluation only; alignment must receive only the
transcript, never origins, deleted indices or ground-truth spans.
"""
import random


# Independent of the page text and its ground-truth line boundaries.
_INSERT_WORDS = ('שלום', 'בית', 'ספר', 'אדם', 'היום', 'דרך', 'עולם', 'כתב',
                 'מים', 'ארץ', 'שנה', 'דבר', 'מקום', 'אור', 'זמן')


def _check_spans(spans, size, *, nonempty=False):
    if not spans:
        raise ValueError('Need at least one line')
    end = 0
    for start, stop in spans:
        if (not isinstance(start, int) or not isinstance(stop, int)
                or start != end or stop < start or stop > size
                or (nonempty and stop == start)):
            raise ValueError('Spans must be ordered, contiguous and cover the words')
        end = stop
    if end != size:
        raise ValueError('Spans must cover the words')


def edit(words, gt_spans, mode, seed):
    """Return a perturbed transcript and evaluation-only original indices.

    Insertions use internal gaps; deletions never remove a line's last word.
    Small pages or short lines can therefore receive fewer edits than requested.
    """
    if mode not in ('edges', 'insert', 'delete', 'mixed'):
        raise ValueError('Unknown stress mode')
    _check_spans(gt_spans, len(words), nonempty=True)
    rng = random.Random(seed)
    line_for = [line for line, (a, b) in enumerate(gt_spans) for _ in range(a, b)]
    remaining = [b - a for a, b in gt_spans]
    removed = set()
    if mode == 'edges':
        candidates = list(dict.fromkeys((0, 1, len(words) - 2, len(words) - 1)))
        candidates = [i for i in candidates if 0 <= i < len(words)]
    elif mode in ('delete', 'mixed'):
        candidates = list(range(1, len(words) - 1))
        rng.shuffle(candidates)
    else:
        candidates = []
    limit = len(candidates) if mode == 'edges' else round(len(words) * .15)
    for i in candidates:
        if len(removed) >= limit:
            break
        line = line_for[i]
        if remaining[line] > 1:
            removed.add(i)
            remaining[line] -= 1

    # Sample internal gaps of the surviving transcript, with replacement.
    survivors = [i for i in range(len(words)) if i not in removed]
    insertions = {}
    if mode in ('insert', 'mixed') and len(survivors) >= 2:
        for _ in range(round(len(words) * .15)):
            gap = rng.randrange(1, len(survivors))
            insertions.setdefault(gap, []).append(rng.choice(_INSERT_WORDS))
    transcript, origins = [], []
    for pos, i in enumerate(survivors):
        for word in insertions.get(pos, ()):
            transcript.append(word)
            origins.append(None)
        transcript.append(words[i])
        origins.append(i)
    return {'transcript': transcript, 'origins': origins, 'deleted': sorted(removed)}


def score(pred, gt_spans, origins):
    """Score assignments of surviving originals, ignoring inserted tokens.

    Predicted spans partition transcript positions. Boundary error is the
    difference in cumulative surviving-original counts at each line boundary.
    """
    if not gt_spans:
        raise ValueError('Need at least one line')
    size = gt_spans[-1][1]
    _check_spans(gt_spans, size, nonempty=True)
    _check_spans(pred, len(origins))
    if len(pred) != len(gt_spans):
        raise ValueError('Need one prediction per ground-truth line')
    surviving = [i for i in origins if i is not None]
    if any(not isinstance(i, int) or i < 0 or i >= size for i in surviving) or any(
            a >= b for a, b in zip(surviving, surviving[1:])):
        raise ValueError('Original indices must be unique, ordered and in range')
    target = [[i for i in surviving if a <= i < b] for a, b in gt_spans]
    assigned = [[i for i in origins[a:b] if i is not None] for a, b in pred]
    boundaries = [sum(len(line) for line in assigned[:i]) for i in range(1, len(pred))]
    expected = [sum(len(line) for line in target[:i]) for i in range(1, len(target))]
    return {
        'exact_spans': sum(a == b for a, b in zip(assigned, target)),
        'lines': len(gt_spans),
        'exact_boundaries': sum(a == b for a, b in zip(boundaries, expected)),
        'boundaries': len(expected),
        'boundary_abs_error_sum': sum(abs(a - b) for a, b in zip(boundaries, expected)),
        'correct_words': sum(len(set(a) & set(b)) for a, b in zip(assigned, target)),
        'words': len(surviving),
    }
