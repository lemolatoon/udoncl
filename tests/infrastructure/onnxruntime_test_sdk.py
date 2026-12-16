"""Exercise the standalone test ONNX Runtime SDK installer with local archives."""

import hashlib
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
import zipfile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import install_onnxruntime_test as sdk


VERSION = "1.23.2"


class OnnxRuntimeTestSdkTests(unittest.TestCase):
    def artifact(self, directory, host, missing=None):
        files = {
            "VERSION_NUMBER": (VERSION + "\n").encode(),
            "include/onnxruntime_c_api.h": b"C declarations",
            "include/onnxruntime_cxx_api.h": b"C++ declarations",
            "include/onnxruntime_cxx_inline.h": b"C++ inline API",
        }
        if host == "windows":
            files.update({"lib/onnxruntime.dll": b"DLL", "lib/onnxruntime.lib": b"import"})
        else:
            files.update({"lib/libonnxruntime.so": b"shared", "lib/libonnxruntime.so.1": b"shared"})
        if missing is not None:
            del files[missing]
        if host == "windows":
            archive = directory / "sdk.zip"
            with zipfile.ZipFile(archive, "w") as output:
                for name, data in files.items():
                    output.writestr(f"sdk/{name}", data)
        else:
            archive = directory / "sdk.tgz"
            with tarfile.open(archive, "w:gz") as output:
                for name, data in files.items():
                    member = tarfile.TarInfo(f"sdk/{name}")
                    member.size = len(data)
                    output.addfile(member, io.BytesIO(data))
        return {
            "version": VERSION,
            f"{host}_x64_archive": {
                "url": archive.as_uri(),
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            },
        }, archive

    def test_installs_and_reuses_both_platform_archives(self):
        for host in ("linux", "windows"):
            with self.subTest(host=host), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                lock, archive = self.artifact(directory, host)
                prefix = directory / "installed SDK"
                sdk.install(prefix, lock, host)
                self.assertTrue((prefix / "include/onnxruntime_cxx_api.h").is_file())
                sdk.validate(prefix, lock, host)
                archive.unlink()
                sdk.install(prefix, lock, host)
                (prefix / "include/onnxruntime_cxx_api.h").write_text("modified")
                with self.assertRaisesRegex(RuntimeError, "contents"):
                    sdk.validate(prefix, lock, host)

    def test_rejects_a_changed_archive_before_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            lock, archive = self.artifact(directory, "windows")
            archive.write_bytes(b"not the locked archive")
            prefix = directory / "installed SDK"
            with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
                sdk.install(prefix, lock, "windows")
            self.assertFalse(prefix.exists())

    def test_rejects_a_verified_archive_with_incomplete_sdk(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            lock, _ = self.artifact(directory, "linux", missing="lib/libonnxruntime.so")
            prefix = directory / "installed SDK"
            with self.assertRaisesRegex(RuntimeError, "libonnxruntime.so"):
                sdk.install(prefix, lock, "linux")
            self.assertFalse(prefix.exists())


if __name__ == "__main__":
    unittest.main()
