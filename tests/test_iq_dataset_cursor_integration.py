"""Exercise actual Data, PyTorch cache tensors and local HF iterable semantics."""
import copy
import unittest
from unittest.mock import patch

from datasets import IterableDataset
from iq_runtime import training
from iq_runtime.dataset_cursor import CursorStream


def documents():
    for i in range(1600):
        yield {'text': (f'document {i} ' * 60)}


def sharded_documents(shards):
    for shard in shards:
        for i in range(200):
            yield {'text': f'shard {shard} document {i}'}


class Tokenizer:
    eos_token_id = 255

    def __len__(self):
        return 256

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False):
        result = {'input_ids': [ord(c) % 255 for c in text]}
        if return_offsets_mapping:
            result['offset_mapping'] = [(i, i+1) for i in range(len(text))]
        return result


class DataIntegrationTests(unittest.TestCase):
    def test_hf_5_multishard_policy_reproduces_historical_default(self):
        import datasets
        if int(datasets.__version__.split('.')[0]) < 5:
            self.skipTest('Multi-shard shuffle introduced in datasets 5.0')
        def load(*a, **kw):
            return IterableDataset.from_generator(sharded_documents, gen_kwargs={'shards': list(range(15))})
        meta = dict(dataset='fixture', dataset_config='tiny', revision='a'*40,
                    skip_docs=86, shuffle_seed=43, shuffle_buffer=512)
        cursor = {'stream':None, 'docs_read':458, 'buffer':[]}
        reader = CursorStream(load,meta,cursor,256,datasets_version=datasets.__version__)
        expected = iter(load().shuffle(seed=43,buffer_size=512).skip(86).skip(458))
        old = iter(load().shuffle(seed=43,buffer_size=512,max_buffer_input_shards=1).skip(86).skip(458))
        got = [reader.next_document() for _ in range(12)]
        self.assertEqual(got,[next(expected) for _ in range(12)])
        self.assertNotEqual(got,[next(old) for _ in range(12)])
        after = reader.snapshot([])
        resumed = CursorStream(load,meta,after,256,datasets_version=datasets.__version__)
        self.assertEqual(resumed.next_document(),reader.next_document())

    def test_legacy_cache_backward_proof_and_schema11_restart(self):
        blobs = {}
        meta = dict(dataset='fixture', dataset_config='tiny', revision='a'*40,
                    skip_docs=86, shuffle_seed=43, shuffle_buffer=512, seed=43,
                    start_step=230, start_lr=.0001, csa_rate=4)
        state = dict(schema=10, step=1045, migration=meta,
                     cursor={'stream':None, 'docs_read':458, 'buffer':[7]*6052})
        tok = Tokenizer()
        with patch('datasets.load_dataset', side_effect=lambda *a,**kw:IterableDataset.from_generator(documents)), \
             patch.object(training,'paths',side_effect=lambda:dict.fromkeys(blobs)), \
             patch.object(training,'get',side_effect=blobs.__getitem__), \
             patch.object(training,'put',side_effect=lambda p,b:blobs.__setitem__(p,b)):
            producer = training.Data(tok,state,1045,legacy=True)
            rows = producer.block(1045,1053,state['cursor'])
            donor = copy.deepcopy(state)
            donor.update(step=1053,cursor=rows[-1]['after'])
            self.assertGreater(donor['cursor']['docs_read'],458)
            original = copy.deepcopy(donor)
            verifier = training.Data(tok,donor,1053,legacy=True)
            events = []
            verifier.qualify_legacy_cursor(donor,1053,lambda name,**kw:events.append((name,kw)))
            self.assertEqual(events[0][0],'dataset.legacy_replay_verified')
            self.assertEqual(events[0][1]['direction'],'backward')
            self.assertEqual(verifier.cursor,original['cursor'])
            self.assertEqual(donor,original)
            new = dict(schema=11, step=0, cursor=copy.deepcopy(donor['cursor']),
                       migration=dict(meta,seed=43+1053,start_step=0),
                       datasets_version=verifier.version)
            data = training.Data(tok,new,0)
            block = data.block(0,4,new['cursor'])
            self.assertEqual(block[0]['before'],original['cursor'])
            new.update(step=4,cursor=block[-1]['after'])
            restarted = training.Data(tok,new,4)
            actual,after = data.row(4,512)
            expected,restored = restarted.row(4,512)
            training.validate_snapshot(actual,expected)
            self.assertEqual(after,restored)


if __name__ == '__main__':
    unittest.main()
