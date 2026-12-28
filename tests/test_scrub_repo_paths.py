import sys
import tempfile
import unittest
import json
import struct
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import scrub_repo_paths
import scrub_safetensors_metadata

MNT_VSIO = scrub_repo_paths.MNT_VSIO
MNT_MIXED = scrub_repo_paths.MNT_MIXED
REPO_MOUNT = scrub_repo_paths.REPO_MOUNT


class ScrubRepoPathsTests(unittest.TestCase):
    def test_manifest_entries_cannot_escape_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            (root / "tracked.py").write_text("pass\n")

            self.assertEqual(
                scrub_repo_paths.resolve_manifest_entry(root, "tracked.py"),
                root / "tracked.py",
            )
            with self.assertRaises(ValueError):
                scrub_repo_paths.resolve_manifest_entry(root, "../outside.py")

    def test_python_paths_use_repo_or_configured_external_root(self):
        source = (
            '"""example"""\n'
            "from __future__ import annotations\n"
            f'REPO_FILE = "{REPO_MOUNT}/assets/input.jsonl"\n'
            f'DATA_FILE = os.environ.get("DATA", "{MNT_VSIO}/assets/input.jsonl")\n'
        )

        updated, unresolved = scrub_repo_paths.scrub_python(
            source, Path("scripts/example.py")
        )

        self.assertFalse(unresolved)
        compile(updated, "example.py", "exec")
        self.assertLess(
            updated.index("from __future__ import annotations"),
            updated.index("from pathlib import Path"),
        )
        self.assertIn('Path(os.environ["MERNIK_DATA_ROOT"])', updated)

    def test_shell_scrubbing_handles_quotes_and_reports_unsafe_single_quotes(self):
        updated, unresolved = scrub_repo_paths.scrub_text(
            f'#!/bin/sh\ncat "{REPO_MOUNT}/data/input"\n',
            "shell",
            Path("scripts/run.sh"),
        )
        self.assertFalse(unresolved)
        self.assertIn('"${MERNIK_ROOT}/data/input"', updated)
        self.assertIn("MERNIK_ROOT=", updated)

        unchanged, unresolved = scrub_repo_paths.scrub_text(
            f"echo '{MNT_VSIO}/data/input'\n", "shell", Path("scripts/run.sh")
        )
        self.assertTrue(unresolved)
        self.assertIn(f"{MNT_VSIO}/data/input", unchanged)

    def test_metadata_paths_are_relative_or_external_configured(self):
        self.assertEqual(
            scrub_safetensors_metadata.scrub_metadata_value(
                f"{REPO_MOUNT}/data/input.json"
            ),
            "data/input.json",
        )
        self.assertEqual(
            scrub_safetensors_metadata.scrub_metadata_value(
                f"{MNT_VSIO}/data/input.json"
            ),
            "${MERNIK_DATA_ROOT}/data/input.json",
        )
        self.assertEqual(
            scrub_safetensors_metadata.scrub_metadata_value(
                f"{MNT_MIXED}/refs/reference.dat"
            ),
            "${MERNIK_MIXED_ROOT}/refs/reference.dat",
        )
        self.assertEqual(
            scrub_safetensors_metadata.scrub_metadata_value(
                "/" + "home/" + "sample-user/llama.cpp/build/bin/llama-quantize"
            ),
            "~/llama.cpp/build/bin/llama-quantize",
        )

    def test_safetensors_rewrite_preserves_tensor_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            header = {
                "weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "__metadata__": {"path": f"{REPO_MOUNT}/gnom/model"},
            }
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * ((-len(encoded)) % 8)
            payload = b"12345678"
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)

            old_header, old_start, old_size = scrub_safetensors_metadata.read_header(path)
            new_header = dict(old_header)
            new_header["__metadata__"] = {
                key: scrub_safetensors_metadata.scrub_metadata_value(value)
                for key, value in old_header["__metadata__"].items()
            }
            before = scrub_safetensors_metadata.tensor_signatures(
                path, old_header, old_start
            )

            scrub_safetensors_metadata.rewrite_verified(
                path, old_header, old_start, old_size, new_header
            )

            checked, data_start, _ = scrub_safetensors_metadata.read_header(path)
            self.assertEqual(checked["__metadata__"]["path"], "gnom/model")
            self.assertEqual(
                before,
                scrub_safetensors_metadata.tensor_signatures(
                    path, checked, data_start
                ),
            )


if __name__ == "__main__":
    unittest.main()
