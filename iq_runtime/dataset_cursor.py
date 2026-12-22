"""Restore either a durable iterator state or the original document-count cursor.

The schema-10 trainer shuffled before skipping, then replayed docs_read on
every restore. Preserve that representation: shuffled iteration is not safely
replaced with an invented serialized state or an unshuffled stream.
"""
import copy


class CursorReplayMismatch(RuntimeError):
    """A verified cache differs from the candidate dataset implementation."""


def cursor_kind(cursor, vocab):
    if not isinstance(cursor, dict) or 'stream' not in cursor:
        raise RuntimeError('Missing dataset cursor')
    buffer = cursor.get('buffer')
    if not isinstance(buffer, list) or any(type(x) is not int or not 0 <= x < vocab for x in buffer):
        raise RuntimeError('Invalid dataset token buffer')
    if cursor['stream'] is None:
        if type(cursor.get('docs_read')) is not int or cursor['docs_read'] < 0:
            raise RuntimeError('Missing legacy document-count cursor')
        if set(cursor) != {'stream', 'docs_read', 'buffer'}:
            raise RuntimeError('Unexpected document-count cursor fields')
        return 'document_count'
    if not isinstance(cursor['stream'], dict) or set(cursor) != {'stream', 'buffer'}:
        raise RuntimeError('Invalid serialized dataset cursor')
    return 'iterator_state'


class CursorStream:
    def __init__(self, loader, meta, cursor, vocab, *, datasets_version=None):
        self.kind = cursor_kind(cursor, vocab)
        self.vocab = vocab
        if type(meta.get('skip_docs')) is not int or meta['skip_docs'] < 0:
            raise RuntimeError('Invalid dataset origin')
        self.origin = loader(meta['dataset'], meta['dataset_config'], split='train',
                             streaming=True, revision=meta['revision'])
        if self.kind == 'document_count':
            # Exact historical order: shuffle, initial skip, then consumed-doc skip.
            if ('shuffle_seed' in meta) != ('shuffle_buffer' in meta):
                raise RuntimeError('Incomplete legacy shuffle identity')
            if 'shuffle_seed' in meta:
                if (type(meta['shuffle_seed']) is not int or
                        type(meta['shuffle_buffer']) is not int or meta['shuffle_buffer'] <= 0):
                    raise RuntimeError('Invalid legacy shuffle identity')
                shuffle = dict(seed=meta['shuffle_seed'], buffer_size=meta['shuffle_buffer'])
                # Datasets 5.0 changed the default from one to ten input shards.
                # Make that policy explicit; older recorded versions keep their API.
                if datasets_version is not None and int(datasets_version.split('.')[0]) >= 5:
                    shuffle['max_buffer_input_shards'] = 10
                self.origin = self.origin.shuffle(**shuffle)
        self.origin = self.origin.skip(meta['skip_docs'])
        self.restore(cursor)

    def restore(self, cursor):
        if cursor_kind(cursor, self.vocab) != self.kind:
            raise RuntimeError('Dataset cursor representation changed')
        if self.kind == 'document_count':
            self.docs_read = cursor['docs_read']
            self.stream = self.origin.skip(self.docs_read) if self.docs_read else self.origin
        else:
            self.stream = self.origin
            self.stream.load_state_dict(copy.deepcopy(cursor['stream']))
        self.iterator = iter(self.stream)

    def next_document(self):
        row = next(self.iterator)
        if self.kind == 'document_count':
            self.docs_read += 1
        return row

    def snapshot(self, buffer):
        if self.kind == 'document_count':
            return {'stream': None, 'docs_read': self.docs_read, 'buffer': list(buffer)}
        return {'stream': copy.deepcopy(self.stream.state_dict()), 'buffer': list(buffer)}

    def advanced(self, before, after):
        if self.kind == 'document_count':
            return after['docs_read'] > before['docs_read']
        return before['stream'] != after['stream']


def prove_cursor(anchor, step, *, forward, backward, restore, replay, advanced, equal, limit=64, minimum_documents=1):
    """Prove a real document/iterator transition against immutable cached rows.

    Prefer an anchored forward replay. If the checkpoint has no sufficient
    future cache, walk backwards from its exact cursor and replay the preceding
    cached prefix up to the same anchor. Never accept buffer-only transitions.
    The caller verifies cache hashes, metadata, row shapes, and batch equality.
    """
    anchor = copy.deepcopy(anchor)
    if type(minimum_documents) is not int or minimum_documents < 1:
        raise ValueError("minimum_documents must be positive")

    def sufficient(before, after):
        if before.get("stream") is None and "docs_read" in before:
            return after["docs_read"] - before["docs_read"] >= minimum_documents
        return advanced(before, after)

    def run(rows, cursor, pos):
        start = copy.deepcopy(cursor)
        restore(cursor)
        for row in rows:
            if row['step'] != pos or not equal(row['before'], cursor):
                raise RuntimeError('Legacy dataset cursor chain differs')
            cursor = replay(row)
            if not equal(cursor, row['after']):
                raise CursorReplayMismatch(f'Legacy dataset cursor replay differs at row {pos}; no training writes')
            pos += 1
        return cursor, pos, advanced(start, cursor)

    try:
        pos, cursor, checked = step, anchor, 0
        while checked < limit:
            rows = forward(pos, cursor)
            if not rows:
                break
            subset = rows[:limit - checked]
            cursor, pos, changed = run(subset, cursor, pos)
            checked += len(subset)
            if sufficient(anchor, cursor):
                return {'rows': checked, 'direction': 'forward'}

        # An actual checkpoint may be the final committed row of its cache.
        # Look behind it rather than inventing future data or ignoring the gate.
        end, cursor, history = step, anchor, []
        while len(history) < limit and end > 0:
            rows = backward(end, cursor)
            if not rows:
                break
            subset = rows[-(limit - len(history)):]
            if subset[-1]['step'] != end - 1 or not equal(subset[-1]['after'], cursor):
                raise RuntimeError('Legacy dataset cache does not anchor at checkpoint')
            history = subset + history
            cursor, end = subset[0]['before'], subset[0]['step']
            if sufficient(cursor, anchor):
                final, final_step, changed = run(history, cursor, end)
                if final_step != step or not equal(final, anchor) or not changed or not sufficient(cursor, final):
                    raise RuntimeError('Legacy backward replay did not reproduce checkpoint')
                return {'rows': len(history), 'direction': 'backward'}
        raise RuntimeError('Legacy migration lacks a verified stream transition within cached rows; no training writes')
    finally:
        restore(anchor)
