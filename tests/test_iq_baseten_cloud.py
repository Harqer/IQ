"""Metadata-only tests. Do not allocate a model or download its weights."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from hashlib import sha256
from io import BytesIO

import yaml
from scripts import serve_iq_baseten as adapter


class TestBasetenCloud(unittest.TestCase):
    def test_pinned_inventory(self):
        path = adapter.ROOT / "deploy/baseten_iq/checkpoint.sha256"
        sums = adapter.parse_checksums(path.read_text())
        self.assertEqual(len(sums), 82)
        self.assertIn("model-global.safetensors", sums)
        with self.assertRaises(ValueError):
            adapter.parse_checksums(path.read_text() + "\n" + next(iter(sums.values())) + "  ../wrong.safetensors")
        with self.assertRaises(RuntimeError):
            adapter.validate_index(b"{}", sums)

    def test_config(self):
        cfg = {
            "model": {"vocab_size": 128256, "hidden_size": 4096, "num_hidden_layers": 80},
            "schedule": {"layers": [name for name, count in adapter.EXPECTED_LAYERS.items() for _ in range(count)]},
            "mamba3": {"mimo_rank": 4, "num_layers": 32},
            "moe_variant": "stable_latent",
            "stable_moe": {"num_experts": 32, "top_k": 8},
        }
        manifest = {"foundation": {"repo": "state-spaces/mamba3-mimo-1.5b", "revision": "bc6b5d0f7994fe4cb3478242e92da8daf9ee29ec"},
                    "recipient_config_fingerprint": "9cba3cfd5aded22306a1c3f52f9096b70c96fb18a87929daeafe7e4c47542611",
                    "calibration_mode": "weight_only"}
        adapter.validate_config(cfg, manifest)
        cfg["model"]["vocab_size"] = 154880
        with self.assertRaises(RuntimeError):
            adapter.validate_config(cfg, manifest)

    def test_download_hash_failure_is_atomic(self):
        class FS:
            def open(self, *args, **kwargs):
                return BytesIO(b"test")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model-global.safetensors"
            with self.assertRaises(RuntimeError):
                adapter.fetch_shard(FS(), path, "0" * 64)
            self.assertFalse(path.exists())
            self.assertFalse(path.with_suffix(".partial").exists())
            adapter.fetch_shard(FS(), path, sha256(b"test").hexdigest())
            self.assertEqual(path.read_bytes(), b"test")

    def test_cloud_contract(self):
        cfg = yaml.safe_load((adapter.ROOT / "deploy/baseten_iq/config.yaml").read_text())
        self.assertEqual(cfg["resources"]["accelerator"], "H200")
        self.assertTrue(cfg["resources"]["use_gpu"])
        self.assertEqual(cfg["docker_server"]["server_port"], 8000)
        self.assertEqual(cfg["runtime"]["predict_concurrency"], 1)
        self.assertNotIn("PORT", cfg["environment_variables"])
        self.assertEqual(cfg["secrets"], ["hf_access_token"])
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "Baseten cloud deployment required"):
                adapter.main()
