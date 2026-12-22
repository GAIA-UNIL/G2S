"""Integration checks with a local G2S server and its writable data directory."""
import hashlib
import os
from pathlib import Path
import struct
import sys
import unittest
import uuid

import numpy as np
import zmq
from g2s import g2s


PORT = int(os.environ.get("G2S_TEST_PORT", "8128"))
DATA = Path("/tmp/G2S/data")
OPTIONS = ("-sa", "127.0.0.1", "-p", PORT, "-silent", "-TO", 5000)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.socket = zmq.Context.instance().socket(zmq.REQ)
        self.socket.linger = 0
        self.socket.rcvtimeo = 3000
        self.socket.connect(f"tcp://127.0.0.1:{PORT}")
        self.addCleanup(self.socket.close)

    def request(self, task, payload=b"", version=1):
        self.socket.send(struct.pack("=ii", version, task) + payload)
        return self.socket.recv()

    def status(self, *args, **kwargs):
        return struct.unpack("=i", self.request(*args, **kwargs))[0]

    @unittest.skipUnless(sys.byteorder == "little" and struct.calcsize("P") == 8,
                         "fixture uses native 64-bit little-endian bgrid headers")
    def test_protocol(self):
        self.assertEqual(self.status(11), g2s(*OPTIONS, "-serverStatus"))
        self.assertEqual(self.status(11, version=2), self.status(11) | (1 << 16))
        # Fixed xxhsum -H128 vectors for a little-endian 64-bit bgrid and JSON.
        image = struct.pack("<Q6I4f", 48, 2, 2, 2, 1, 0, 0, 1, 2, 3, 4)
        for task, payload, digest in [
            (2, image, b"8f1b8d184ac33631d45142e71534b513"),
            (8, b'{"grid":[1,2]}', b"629eb6751a8d48153fb189ad197a9673"),
        ]:
            fast = (b"xxh3_" + digest).ljust(64, b"\0")
            for key in [fast, hashlib.sha256(payload).hexdigest().encode()]:
                with self.subTest(task=task, key=key):
                    self.assertIn(self.status(task, key + payload), (0, 1))
                    self.assertEqual(self.status(task, key + payload), 1)
                    self.assertEqual(self.request(task + 1, key), payload)
                    damaged = payload[:-1] + bytes([payload[-1] ^ 1])
                    self.assertEqual(self.status(task, key + damaged), -1)
                    self.assertEqual(self.request(task + 1, key), payload)
            self.assertEqual(self.status(task, fast[:-1] + b"x" + payload), -1)

    def test_output_reuse(self):
        # Echo returns its input byte for byte. It should reuse the client's
        # uploaded object immediately and leave it untouched on repeated jobs.
        ti = np.random.default_rng(128).random((20, 15), dtype=np.float32)
        first = g2s(*OPTIONS, "-a", "echo", "-ti", ti, "-dt", [0], "-jg", '{"grid":[1,2]}')
        self.assertEqual((DATA / "xxh3_629eb6751a8d48153fb189ad197a9673.json").read_bytes(),
                         b'{"grid":[1,2]}')

        def stored(result):
            np.testing.assert_array_equal(result["simulation"], ti)
            name = result["artifacts"]["simulation"]
            self.assertEqual(name, f"im_1_{result['job_id']}")
            target = (DATA / f"{name}.bgrid.gz").resolve(strict=True)
            self.assertRegex(target.name, r"^xxh3_[0-9a-f]{32}\.bgrid\.gz$")
            self.check_gzip_level(target, "simulation")
            return target, target.stat().st_mtime_ns

        original = stored(first)
        self.assertEqual(stored(g2s(*OPTIONS, "-a", "echo", "-ti", ti, "-dt", [0])), original)

    def check_gzip_level(self, path, key):
        # zlib sets gzip XFL (byte 8) to 4 for fastest compression and 0 for default.
        with path.open("rb") as stream:
            header = stream.read(10)
        self.assertEqual(header[:3], b"\x1f\x8b\x08")
        self.assertEqual(header[8], 4 if key == "indexmap" else 0, key)

    def test_four_outputs(self):
        ti = np.arange(100, dtype=np.float32).reshape(10, 10)
        ti = np.stack((ti, ti), axis=-1)
        di = np.full_like(ti, np.nan)
        di[1, 2] = ti[1, 2]
        alias = "test_" + uuid.uuid4().hex
        result = g2s(*OPTIONS, "-a", "nds", "-ti", ti, "-di", di, "-dt", [0, 0],
                     "-s", int(alias[-7:], 16), "-j", 1, "-k", 8, "-nw", 0.5, "-op", alias, "-onw", alias + "_nw")
        job = result["job_id"]
        np.testing.assert_array_equal(result["simulation"][1, 2], di[1, 2])
        self.assertTrue(np.all(np.isfinite(result["simulation"])))
        for index, key in enumerate(("simulation", "indexmap", "narrowness", "simulation_path"), 1):
            self.assertEqual(result["artifacts"][key], f"im_{index}_{job}")
            self.check_gzip_level(DATA / f"im_{index}_{job}.bgrid.gz", key)
        for index, name in [(3, alias + "_nw"), (4, alias)]:
            self.assertTrue((DATA / f"im_{index}_{job}.bgrid.gz").samefile(DATA / f"{name}.bgrid.gz"))
        for prefix in ("", "id_", "nw_", "path_"):
            self.assertFalse(os.path.lexists(DATA / f"{prefix}{job}.bgrid.gz"))

    def test_numbered_results_and_explicit_aliases(self):
        ti = np.arange(64, dtype=np.float32).reshape(8, 8)
        di = np.full((5, 6), np.nan, np.float32)
        for method in ("es", "qs", "ds"):
            extra = ("-th", 0.1, "-f", 0.5) if method == "ds" else ("-k", 1)
            alias = "test_" + uuid.uuid4().hex
            result = g2s(*OPTIONS, "-a", method, "-ti", ti, "-di", di, "-dt", [0],
                         "-n", 4, "-s", int(alias[-7:], 16), "-j", 1, "-o", alias, "-oi", alias + "_idx", *extra)
            job = result["job_id"]
            for prefix in ("", "id_", "nw_", "path_"):
                self.assertFalse(os.path.lexists(DATA / f"{prefix}{job}.bgrid.gz"))
            for index, key, name in [(1, "simulation", alias), (2, "indexmap", alias + "_idx")]:
                self.assertEqual(result["artifacts"][key], f"im_{index}_{job}")
                ref = DATA / f"im_{index}_{job}.bgrid.gz"
                self.assertTrue(ref.is_symlink())
                self.check_gzip_level(ref, key)
                self.assertTrue(ref.samefile(DATA / f"{name}.bgrid.gz"))
            np.testing.assert_array_equal(result["simulation"], ti.ravel()[result["indexmap"]])


if __name__ == "__main__":
    unittest.main()
