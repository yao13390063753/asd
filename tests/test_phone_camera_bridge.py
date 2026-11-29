"""Bounded camera transport, stale result rejection, and real local TLS tests."""
from pathlib import Path
import http.client
import json
import plistlib
import ssl
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phone_camera_bridge import FRAME_MAX_AGE, MAX_JPEG_BYTES, PhoneCameraBridge, _jpeg_dimensions


def jpeg(value=80):
    ok, image = cv2.imencode(".jpg", np.full((48, 64, 3), value, dtype=np.uint8))
    assert ok
    return image.tobytes()


class MailboxTests(unittest.TestCase):
    def setUp(self):
        self.bridge = PhoneCameraBridge()

    def test_latest_frame_only_and_no_duplicate_reads(self):
        self.bridge.accept_jpeg(jpeg(20))
        self.bridge.accept_jpeg(jpeg(180))
        ok, frame = self.bridge.read(timeout=0)
        self.assertTrue(ok)
        self.assertGreater(float(frame.mean()), 170)
        self.assertEqual(self.bridge.last_read_sequence, 2)
        self.assertEqual(self.bridge.last_read_generation, 0)
        self.assertIsNotNone(self.bridge.last_read_received_at)
        self.assertEqual(self.bridge.read(timeout=0), (False, None))

    def test_stale_frames_are_not_read(self):
        self.bridge.accept_jpeg(jpeg())
        future = time.monotonic() + FRAME_MAX_AGE + .1
        with patch("phone_camera_bridge.time.monotonic", return_value=future):
            self.assertEqual(self.bridge.read(timeout=0), (False, None))
            self.assertFalse(self.bridge.public_status()["connected"])

    def test_stop_rejects_upload_and_results_from_previous_generation(self):
        self.bridge.accept_jpeg(jpeg())
        ok, frame = self.bridge.read(0)
        generation = self.bridge.last_read_generation
        self.assertTrue(ok)
        self.assertTrue(self.bridge.publish(frame, {"input_received_at": self.bridge.last_read_received_at}, generation))
        self.bridge.clear_stream()
        self.assertEqual(self.bridge.stream_generation, generation + 1)
        self.assertEqual(self.bridge.read(0), (False, None))
        self.assertIsNone(self.bridge.public_status()["metadata"])
        with self.assertRaisesRegex(ValueError, "stopped camera stream"):
            self.bridge.accept_jpeg(jpeg(), generation=generation)
        self.bridge.accept_jpeg(jpeg())
        self.assertFalse(self.bridge.publish(frame, {}, generation=generation))

    def test_old_processed_frame_is_rejected_even_with_new_camera_input(self):
        self.bridge.accept_jpeg(jpeg())
        _, frame = self.bridge.read(0)
        old_timestamp = self.bridge.last_read_received_at - FRAME_MAX_AGE - .1
        self.bridge.accept_jpeg(jpeg())
        self.assertFalse(self.bridge.publish(frame, {"input_received_at": old_timestamp}, generation=0))
        self.assertTrue(self.bridge.publish(frame, {"input_received_at": time.monotonic(), "tracks": []}, 0))
        self.assertNotIn("input_received_at", self.bridge.public_status()["metadata"])

    def test_old_result_is_not_exposed_while_new_frames_keep_arriving(self):
        self.bridge.accept_jpeg(jpeg())
        _, frame = self.bridge.read(0)
        self.bridge.publish(frame, {"tracks": []}, 0)
        future = time.monotonic() + FRAME_MAX_AGE + .1
        with patch("phone_camera_bridge.time.monotonic", return_value=future):
            self.bridge.accept_jpeg(jpeg())
            status = self.bridge.public_status()
            self.assertTrue(status["connected"])
            self.assertFalse(status["result_available"])
            self.assertIsNone(status["metadata"])

    def test_jpeg_header_limits_run_before_decompression(self):
        oversized = b"\xff\xd8\xff\xc0\x00\x11\x08\xff\xff\xff\xff\x03" + bytes(9)
        with patch("phone_camera_bridge.cv2.imdecode") as decode:
            with self.assertRaisesRegex(ValueError, "dimensions"):
                self.bridge.accept_jpeg(oversized)
            decode.assert_not_called()
        with self.assertRaises(ValueError):
            self.bridge.accept_jpeg(b"not an image")
        self.assertEqual(_jpeg_dimensions(jpeg()), (64, 48))


class LocalTlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_root = Path(__file__).resolve().parents[1] / ".codex" / "phone_transport_tests"
        test_root.mkdir(parents=True, exist_ok=True)
        cls.directory = tempfile.TemporaryDirectory(dir=test_root)
        cls.folder = Path(cls.directory.name)
        cls.page = cls.folder / "phone.html"
        cls.page.write_text("<!doctype html><title>Phone transport test</title>", encoding="utf-8")
        cls.bridge = PhoneCameraBridge(host="127.0.0.1", port=0,
            state_dir=cls.folder / "private", page_path=cls.page).start()
        # Verify the local certificate chain and IP SAN. No unverified context.
        cls.context = ssl.create_default_context(cafile=str(cls.bridge.ca_path))

    @classmethod
    def tearDownClass(cls):
        cls.bridge.stop()
        cls.directory.cleanup()

    def setUp(self):
        self.bridge.clear_stream()

    def request(self, path, method="GET", data=None, token=True, headers=None):
        headers = dict(headers or {})
        if token:
            headers["X-Session-Token"] = self.bridge.token
        client = http.client.HTTPSConnection("127.0.0.1", self.bridge.port,
                                            context=self.context, timeout=5)
        try:
            client.request(method, path, body=data, headers=headers)
            response = client.getresponse()
            return response.status, response.read(), dict(response.getheaders())
        finally:
            client.close()

    def test_tls_authenticated_page_and_status(self):
        status, body, headers = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(b"Phone transport test", body)
        self.assertIn("no-store", headers["Cache-Control"])
        status, body, _ = self.request("/api/status")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["certificate_sha256"]), 64)

    def test_missing_token_and_cross_origin_are_rejected(self):
        self.assertEqual(self.request("/", token=False)[0], 403)
        self.assertEqual(self.request("/api/status", headers={"Origin": "https://unrelated.example"})[0], 403)
        self.assertEqual(self.request("/?token=" + self.bridge.token, token=False)[0], 200)

    def test_upload_publish_and_stop_remove_visible_result(self):
        status, body, _ = self.request("/api/frame", "POST", jpeg(), headers={"Content-Type": "image/jpeg"})
        self.assertEqual(status, 200)
        self.assertGreater(json.loads(body)["seq"], 0)
        ok, frame = self.bridge.read(0)
        self.assertTrue(ok)
        self.assertTrue(self.bridge.publish(frame, {"tracks": []}, self.bridge.last_read_generation))
        status, body, _ = self.request("/result.jpg")
        self.assertEqual(status, 200)
        self.assertIsNotNone(cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR))
        status, _, _ = self.request("/api/stop", "POST", b"")
        self.assertEqual(status, 200)
        self.assertEqual(self.request("/result.jpg")[0], 204)

    def test_upload_limits_and_invalid_jpeg(self):
        self.assertEqual(self.request("/api/frame", "POST", b"x", headers={"Content-Type": "image/png"})[0], 415)
        self.assertEqual(self.request("/api/frame", "POST", b"bad jpeg", headers={"Content-Type": "image/jpeg"})[0], 400)
        # Header-only oversized upload must be rejected without reading a 2 MB body.
        self.assertEqual(self.request("/api/frame", "POST", b"", headers={
            "Content-Type": "image/jpeg", "Content-Length": str(MAX_JPEG_BYTES + 1)})[0], 413)

    def test_iphone_profile_contains_only_the_public_ca(self):
        status, body, headers = self.request("/phone-camera.mobileconfig")
        self.assertEqual(status, 200)
        self.assertIn("application/x-apple-aspen-config", headers["Content-Type"])
        profile = plistlib.loads(body)
        self.assertEqual(len(profile["PayloadContent"]), 1)
        payload = profile["PayloadContent"][0]
        self.assertEqual(payload["PayloadType"], "com.apple.security.root")
        status, certificate, _ = self.request("/certificate.cer")
        self.assertEqual(status, 200)
        self.assertEqual(payload["PayloadContent"], certificate)
        self.assertNotIn(b"PRIVATE KEY", body)

    def test_ca_is_reused_without_modifying_system_trust(self):
        other = PhoneCameraBridge(host="127.0.0.1", port=0,
            state_dir=self.folder / "private", page_path=self.page).start()
        try:
            self.assertEqual(other.certificate_sha256, self.bridge.certificate_sha256)
            self.assertNotEqual(other.token, self.bridge.token)
            context = ssl.create_default_context(cafile=str(other.ca_path))
            client = http.client.HTTPSConnection("127.0.0.1", other.port, context=context, timeout=5)
            client.request("GET", "/?token=" + other.token)
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            response.read()
            client.close()
        finally:
            other.stop()

    def test_duplicate_bind_fails_without_changing_running_server_assets(self):
        private = self.folder / "private"
        before = {path.name: path.read_bytes() for path in private.iterdir() if path.is_file()}
        for host in ("127.0.0.1", "0.0.0.0"):
            with self.subTest(host=host):
                other = PhoneCameraBridge(host=host, port=self.bridge.port,
                    state_dir=private, page_path=self.page)
                try:
                    with self.assertRaises(OSError):
                        other.start()
                finally:
                    other.stop()
                after = {path.name: path.read_bytes() for path in private.iterdir() if path.is_file()}
                self.assertEqual(after, before)
                status, body, _ = self.request("/api/status")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body)["certificate_sha256"], self.bridge.certificate_sha256)


if __name__ == "__main__":
    unittest.main()
