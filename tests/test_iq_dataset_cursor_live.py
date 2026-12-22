"""Opt-in public FineWeb document fingerprint from the verified donor diagnostic."""
import os
import unittest


@unittest.skipUnless(os.environ.get('IQ_RUN_LIVE_DATASET_TEST') == '1', 'requires the pinned public Hub data')
class FineWebDocumentTest(unittest.TestCase):
    def test_donor_row_1058_document_fingerprint(self):
        from datasets import load_dataset, __version__
        from transformers import AutoTokenizer
        from iq_runtime.config import DATASETS_PIN
        from iq_runtime.dataset_cursor import CursorStream
        self.assertEqual(__version__, DATASETS_PIN)
        tok = AutoTokenizer.from_pretrained(
            'unsloth/Meta-Llama-3.1-8B',
            revision='e9a141a2091ea561b96483212645a2a05e6f99fc', trust_remote_code=False)
        source = CursorStream(load_dataset, dict(
            dataset='HuggingFaceFW/fineweb-edu', dataset_config='sample-10BT',
            revision='87f09149ef4734204d70ed1d046ddc9ca3f2b8f9',
            skip_docs=86, shuffle_seed=43, shuffle_buffer=512),
            {'stream':None,'docs_read':458,'buffer':[]},len(tok),datasets_version=__version__)
        ids = tok(source.next_document()['text'],add_special_tokens=False)['input_ids']+[tok.eos_token_id]
        self.assertEqual(len(ids),652)
        self.assertEqual(ids[:20],[9480,12149,17882,15100,430,28362,14620,54350,1148,374,3967,439,279,4857,35498,11,902,19170,279,28362])
        self.assertEqual(ids[98:110],[86721,13,2435,2351,4228,311,4685,323,527,1511,311,8108])
        self.assertEqual(source.snapshot([])['docs_read'],459)


if __name__ == '__main__':
    unittest.main()
