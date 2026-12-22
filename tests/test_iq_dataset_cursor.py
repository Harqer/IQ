"""Offline regression tests for the real dataset cursor adapter (stdlib only)."""
import copy
import random
import unittest

from iq_runtime.dataset_cursor import CursorStream, cursor_kind, prove_cursor


class Stream:
    """Deterministic finite stand-in for datasets IterableDataset."""
    def __init__(self, values, calls):
        self.values, self.calls, self.index = list(values), calls, 0

    def shuffle(self, *, seed, buffer_size, max_buffer_input_shards=None):
        call=('shuffle', seed, buffer_size)
        self.calls.append(call if max_buffer_input_shards is None else call+(max_buffer_input_shards,))
        values = self.values[:]
        random.Random(seed).shuffle(values)
        return Stream(values, self.calls)

    def skip(self, n):
        self.calls.append(('skip', n))
        return Stream(self.values[n:], self.calls)

    def __iter__(self):
        while self.index < len(self.values):
            value = self.values[self.index]
            self.index += 1
            yield {'text': value}

    def state_dict(self):
        return {'index': self.index}

    def load_state_dict(self, state):
        self.index = state['index']


class CursorTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.meta = dict(dataset='fixture', dataset_config='tiny', revision='a'*40,
                         skip_docs=86, shuffle_seed=43, shuffle_buffer=512)
        self.docs = list(range(1200))
        self.donor = {'stream': None, 'docs_read': 458, 'buffer': [12, 15, 9]}

    def load(self, *args, **kwargs):
        self.assertEqual(kwargs, dict(split='train', streaming=True, revision='a'*40))
        return Stream(self.docs, self.calls)

    def test_original_shuffle_and_skip_order_and_restart(self):
        donor = copy.deepcopy(self.donor)
        src = CursorStream(self.load, self.meta, donor, 2000)
        self.assertEqual(self.calls, [('shuffle', 43, 512), ('skip', 86), ('skip', 458)])
        expected = self.docs[:]
        random.Random(43).shuffle(expected)
        self.assertEqual(src.next_document()['text'], expected[86+458])
        after = src.snapshot([99, 3])
        self.assertEqual(after, {'stream': None, 'docs_read': 459, 'buffer': [99, 3]})
        restarted = CursorStream(self.load, self.meta, after, 2000)
        self.assertEqual(restarted.next_document(), src.next_document())
        self.assertEqual(donor, self.donor)

    def test_new_version_passes_explicit_shard_policy(self):
        CursorStream(self.load,self.meta,self.donor,2000,datasets_version='5.2.0')
        self.assertEqual(self.calls[0],('shuffle',43,512,10))

    def test_serialized_cursor_retains_previous_unshuffled_contract(self):
        src = CursorStream(self.load, self.meta, {'stream': {'index': 9}, 'buffer': []}, 2000)
        self.assertEqual(self.calls, [('skip', 86)])
        self.assertEqual(src.next_document()['text'], 95)
        after = src.snapshot([])
        src.restore(after)
        self.assertEqual(src.next_document()['text'], 96)

    def test_malformed_cursor_rejected(self):
        bad = [{'stream': None, 'buffer': []},
               {'stream': None, 'docs_read': -1, 'buffer': []},
               {'stream': None, 'docs_read': True, 'buffer': []},
               {'stream': None, 'docs_read': 0, 'buffer': [2000]},
               {'stream': {}, 'buffer': ()}]
        for cursor in bad:
            with self.subTest(cursor=cursor), self.assertRaises(RuntimeError):
                cursor_kind(cursor, 2000)

    def test_incomplete_shuffle_identity_rejected(self):
        del self.meta['shuffle_seed']
        with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
            CursorStream(self.load, self.meta, self.donor, 2000)

    def proof(self, anchor_step, *, future=True, past=True, corrupt=False, buffer_only=False):
        initial = {'stream': None, 'docs_read': 450, 'buffer': []}
        producer = CursorStream(self.load, self.meta, initial, 2000)
        cursor = initial
        rows = []
        for step in range(1045, 1061):
            x = producer.next_document()['text'] if not buffer_only else 0
            after = producer.snapshot([x])
            rows.append(dict(step=step, before=cursor, after=after, token=x))
            cursor = after
        by_step = {r['step']:r for r in rows}
        anchor = copy.deepcopy(by_step[anchor_step]['before'])
        if corrupt:
            by_step[anchor_step]['token'] = -1
        reader = CursorStream(self.load, self.meta, anchor, 2000)

        def replay(row):
            x = reader.next_document()['text'] if not buffer_only else 0
            if x != row['token']:
                raise RuntimeError('row mismatch')
            return reader.snapshot([x])

        def forward(pos, cursor):
            if not future or pos not in by_step or by_step[pos]['before'] != cursor:
                return None
            return rows[pos-1045:]

        def backward(pos, cursor):
            if not past or pos-1 not in by_step or by_step[pos-1]['after'] != cursor:
                return None
            return rows[:pos-1045]

        def qualify():
            return prove_cursor(anchor, anchor_step, forward=forward, backward=backward,
                                restore=reader.restore, replay=replay, advanced=reader.advanced,
                                equal=lambda a,b:a==b)
        return qualify, reader, anchor

    def test_forward_proof_restores_checkpoint(self):
        qualify, reader, anchor = self.proof(1053)
        self.assertEqual(qualify()['direction'], 'forward')
        self.assertEqual(reader.snapshot(anchor['buffer']), anchor)

    def test_backward_proof_when_future_cache_missing(self):
        qualify, reader, anchor = self.proof(1053, future=False)
        self.assertEqual(qualify(), {'direction': 'backward', 'rows': 8})
        self.assertEqual(reader.snapshot(anchor['buffer']), anchor)

    def test_bad_row_fails_closed_and_restores_checkpoint(self):
        qualify, reader, anchor = self.proof(1053, corrupt=True)
        with self.assertRaisesRegex(RuntimeError, 'row mismatch'):
            qualify()
        self.assertEqual(reader.snapshot(anchor['buffer']), anchor)

    def test_minimum_document_evidence_cannot_be_satisfied_by_one_document(self):
        anchor={'stream':None,'docs_read':458,'buffer':[]}
        after={'stream':None,'docs_read':459,'buffer':[1]}
        rows=[{'step':1058,'before':anchor,'after':after}]
        with self.assertRaisesRegex(RuntimeError,'lacks a verified'):
            prove_cursor(anchor,1058,forward=lambda pos,c:rows if pos==1058 else None,
                         backward=lambda *args:None,restore=lambda cursor:None,
                         replay=lambda row:row['after'],advanced=lambda a,b:b['docs_read']>a['docs_read'],
                         equal=lambda a,b:a==b,minimum_documents=3)

    def test_no_evidence_fails_closed(self):
        for kwargs in ({'future':False,'past':False}, {'buffer_only':True}):
            qualify, reader, anchor = self.proof(1053, **kwargs)
            with self.assertRaisesRegex(RuntimeError, 'lacks a verified'):
                qualify()
            self.assertEqual(reader.snapshot(anchor['buffer']), anchor)


if __name__ == '__main__':
    unittest.main()
