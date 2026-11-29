"""Local HTTPS camera transport with a bounded, latest-frame-only mailbox.

Frames and rendered results remain in RAM. The generated CA is local to this
project; this module never installs certificates or changes system networking.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import os
from pathlib import Path
import plistlib
import secrets
import socket
import ssl
import threading
import time
from urllib.parse import parse_qs, quote, urlsplit
import uuid

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MAX_JPEG_BYTES = 2 * 1024 * 1024
MAX_FRAME_EDGE = 1920
MAX_FRAME_PIXELS = 3_000_000
FRAME_MAX_AGE = 2.0
CERTIFICATE_NAME = "ASD Phone Camera Local"


def local_ipv4_addresses() -> list[str]:
    """Prefer the default-route interface without transmitting a packet."""
    addresses = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            addresses.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        addresses.extend(item[4][0] for item in socket.getaddrinfo(
            socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM))
    except OSError:
        pass
    result = []
    for address in addresses:
        value = ipaddress.ip_address(address)
        if not value.is_loopback and not value.is_unspecified and address not in result:
            result.append(address)
    return result


def _write_private(path: Path, data: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(data)
    try:
        temporary.chmod(0o600)
    except OSError:
        pass
    temporary.replace(path)


def _certificate_material(directory: Path, addresses: list[str]) -> dict:
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
    except ImportError as error:
        raise RuntimeError("Phone HTTPS needs cryptography in the project Python environment.") from error

    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    ca_cert_path, ca_key_path = directory / "phone-ca.pem", directory / "phone-ca.key"
    ca = ca_key = None
    try:
        ca = x509.load_pem_x509_certificate(ca_cert_path.read_bytes())
        ca_key = serialization.load_pem_private_key(ca_key_path.read_bytes(), password=None)
        if (ca.not_valid_after_utc < now + timedelta(days=1)
                or not ca.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
                or ca.public_key().public_numbers() != ca_key.public_key().public_numbers()):
            ca = ca_key = None
    except (OSError, ValueError, TypeError, x509.ExtensionNotFound):
        ca = ca_key = None
    if ca is None:
        ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, CERTIFICATE_NAME)])
        ca = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
              .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
              .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=30))
              .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
              .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False,
                  key_encipherment=False, data_encipherment=False, key_agreement=False,
                  key_cert_sign=True, crl_sign=True, encipher_only=False, decipher_only=False), critical=True)
              .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
              .sign(ca_key, hashes.SHA256()))
        _write_private(ca_key_path, ca_key.private_bytes(serialization.Encoding.PEM,
                       serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        _write_private(ca_cert_path, ca.public_bytes(serialization.Encoding.PEM))

    # Keep the CA stable, but issue a fresh short-lived server certificate for
    # today's interface addresses; a Wi-Fi change needs no new phone CA trust.
    server_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    san = [x509.DNSName("localhost")]
    san.extend(x509.IPAddress(ipaddress.ip_address(value)) for value in
               dict.fromkeys(["127.0.0.1", *addresses]))
    server = (x509.CertificateBuilder()
              .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ASD Phone Camera Server")]))
              .issuer_name(ca.subject).public_key(server_key.public_key())
              .serial_number(x509.random_serial_number()).not_valid_before(now - timedelta(minutes=5))
              .not_valid_after(min(now + timedelta(days=30), ca.not_valid_after_utc))
              .add_extension(x509.SubjectAlternativeName(san), critical=False)
              .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
              .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
              .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False,
                  key_encipherment=True, data_encipherment=False, key_agreement=False,
                  key_cert_sign=False, crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
              .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
              .sign(ca_key, hashes.SHA256()))
    key_path, certificate_path = directory / "phone-server.key", directory / "phone-server.pem"
    _write_private(key_path, server_key.private_bytes(serialization.Encoding.PEM,
                   serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    _write_private(certificate_path, server.public_bytes(serialization.Encoding.PEM)
                   + ca.public_bytes(serialization.Encoding.PEM))
    ca_der = ca.public_bytes(serialization.Encoding.DER)
    fingerprint = ca.fingerprint(hashes.SHA256()).hex()
    identity = str(uuid.uuid5(uuid.NAMESPACE_URL, "asd-phone-ca:" + fingerprint))
    profile = {
        "PayloadType": "Configuration", "PayloadVersion": 1,
        "PayloadIdentifier": "local.asd.phonecamera." + identity,
        "PayloadUUID": identity, "PayloadDisplayName": CERTIFICATE_NAME,
        "PayloadDescription": "Trust this project's local camera HTTPS service. Contains only a public CA certificate; remove after the demo if no longer needed.",
        "PayloadOrganization": "ASD local project", "PayloadRemovalDisallowed": False,
        "PayloadContent": [{
            "PayloadType": "com.apple.security.root", "PayloadVersion": 1,
            "PayloadIdentifier": "local.asd.phonecamera.root." + identity,
            "PayloadUUID": str(uuid.uuid5(uuid.NAMESPACE_URL, identity + ":root")),
            "PayloadDisplayName": CERTIFICATE_NAME, "PayloadCertificateFileName": "asd-phone-camera.cer",
            "PayloadContent": ca_der,
        }],
    }
    return {"certificate": certificate_path, "key": key_path, "ca_path": ca_cert_path,
            "ca_der": ca_der, "profile": plistlib.dumps(profile), "sha256": fingerprint}


def _jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Read JPEG SOF dimensions before decompression to reject oversized images."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("Expected a JPEG image")
    offset = 2
    while offset < len(data):
        if data[offset] != 0xff:
            raise ValueError("Invalid JPEG marker")
        while offset < len(data) and data[offset] == 0xff:
            offset += 1
        if offset >= len(data):
            break
        marker = data[offset]
        offset += 1
        if marker in (0xd8, 0x01) or 0xd0 <= marker <= 0xd7:
            continue
        if marker in (0xda, 0xd9) or offset + 2 > len(data):
            break
        length = int.from_bytes(data[offset:offset + 2], "big")
        if length < 2 or offset + length > len(data):
            raise ValueError("Truncated JPEG segment")
        if marker in (0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf):
            if length < 8:
                raise ValueError("Invalid JPEG dimensions")
            height = int.from_bytes(data[offset + 3:offset + 5], "big")
            width = int.from_bytes(data[offset + 5:offset + 7], "big")
            if (not width or not height or max(width, height) > MAX_FRAME_EDGE
                    or width * height > MAX_FRAME_PIXELS):
                raise ValueError("JPEG dimensions exceed the 1920-edge / 3 MP limit")
            return width, height
        offset += length
    raise ValueError("JPEG has no supported image dimensions")


class _BoundedHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # SO_REUSEADDR on Windows permits two live servers to bind the same port.
    # It is not the POSIX-only TIME_WAIT convenience that it appears to be.
    allow_reuse_address = os.name != "nt"
    request_queue_size = 8

    def __init__(self, address, handler, context):
        super().__init__(address, handler)
        self.context = context
        self.slots = threading.BoundedSemaphore(8)

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            request.settimeout(5)
            request = self.context.wrap_socket(request, server_side=True)
            super().process_request_thread(request, client_address)
        except (OSError, ssl.SSLError):
            self.shutdown_request(request)
        finally:
            self.slots.release()

    def handle_error(self, request, client_address):
        # A phone switching networks or closing a tab is an ordinary disconnect.
        pass


class PhoneCameraBridge:
    def __init__(self, host="0.0.0.0", port=8443, state_dir=None, page_path=None):
        self.host, self.port = str(host), int(port)
        if not 0 <= self.port <= 65535:
            raise ValueError("Invalid phone camera port")
        self.state_dir = Path(state_dir) if state_dir is not None else ROOT / ".codex" / "phone_camera"
        self.page_path = Path(page_path) if page_path is not None else Path(__file__).with_name("phone_camera.html")
        self.token = secrets.token_urlsafe(32)
        self.urls: list[str] = []
        self.local_url = ""
        self.certificate_sha256 = ""
        self.ca_path = None
        self._condition = threading.Condition()
        self._frame = None
        self._received_at = None
        self._received_frames = 0
        self._read_sequence = 0
        self._last_read_generation = 0
        self._last_read_received_at = None
        self._generation = 0
        self._result = None
        self._result_at = None
        self._result_input_at = None
        self._result_seq = 0
        self._metadata = None
        self._state, self._message = "waiting", "等待手机连接并开启摄像头"
        self._server = self._thread = None
        self._closed = False
        self._materials = None

    @property
    def stream_generation(self):
        with self._condition:
            return self._generation

    @property
    def received_frames(self):
        with self._condition:
            return self._received_frames

    @property
    def last_read_generation(self):
        with self._condition:
            return self._last_read_generation

    @property
    def last_read_sequence(self):
        with self._condition:
            return self._read_sequence

    @property
    def last_read_received_at(self):
        with self._condition:
            return self._last_read_received_at

    @property
    def last_frame_age(self):
        with self._condition:
            return None if self._received_at is None else max(0., time.monotonic() - self._received_at)

    def start(self):
        if self._server is not None:
            return self
        if self._closed:
            raise RuntimeError("A stopped phone bridge cannot be restarted")
        addresses = local_ipv4_addresses()
        if self.host not in ("0.0.0.0", "localhost"):
            addresses.insert(0, str(ipaddress.ip_address(self.host)))
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass  # Never log URLs containing the session token.

            def send_bytes(self, status, body=b"", content_type="application/json", filename=None):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store, max-age=0")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
                self.send_header("Connection", "close")
                if filename:
                    self.send_header("Content-Disposition", 'attachment; filename="' + filename + '"')
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def send_json(self, status, value):
                self.send_bytes(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                                "application/json; charset=utf-8")

            def authenticated_path(self):
                parsed = urlsplit(self.path)
                provided = self.headers.get("X-Session-Token") or parse_qs(parsed.query).get("token", [""])[0]
                if not hmac.compare_digest(provided.encode("utf-8"), bridge.token.encode("ascii")):
                    self.send_json(403, {"error": "此连接已失效，请扫描电脑上的当前二维码。"})
                    return None
                origin = self.headers.get("Origin")
                if origin and (urlsplit(origin).scheme != "https" or urlsplit(origin).netloc != self.headers.get("Host")):
                    self.send_json(403, {"error": "Cross-origin requests are not allowed"})
                    return None
                return parsed.path

            def do_GET(self):
                path = self.authenticated_path()
                if path is None:
                    return
                if path == "/":
                    try:
                        content = bridge.page_path.read_bytes()
                    except OSError:
                        self.send_json(503, {"error": "Phone camera page is not installed"})
                    else:
                        self.send_bytes(200, content, "text/html; charset=utf-8")
                elif path == "/api/status":
                    self.send_json(200, bridge.public_status())
                elif path == "/result.jpg":
                    with bridge._condition:
                        fresh = (bridge._received_at is not None
                                 and time.monotonic() - bridge._received_at <= FRAME_MAX_AGE
                                 and bridge._result_input_at is not None
                                 and time.monotonic() - bridge._result_input_at <= FRAME_MAX_AGE)
                        content = bridge._result if fresh else None
                    self.send_bytes(200 if content else 204, content or b"", "image/jpeg")
                elif path == "/certificate.cer":
                    self.send_bytes(200, bridge._materials["ca_der"], "application/x-x509-ca-cert", "asd-phone-camera.cer")
                elif path == "/phone-camera.mobileconfig":
                    self.send_bytes(200, bridge._materials["profile"], "application/x-apple-aspen-config", "asd-phone-camera.mobileconfig")
                else:
                    self.send_json(404, {"error": "Not found"})

            def do_POST(self):
                path = self.authenticated_path()
                if path is None:
                    return
                if path == "/api/stop":
                    bridge.clear_stream()
                    self.send_json(200, {"ok": True, "stream_generation": bridge.stream_generation})
                    return
                if path != "/api/frame":
                    self.send_json(404, {"error": "Not found"})
                    return
                if self.headers.get("Transfer-Encoding"):
                    self.send_json(400, {"error": "A fixed Content-Length is required"})
                    return
                if self.headers.get_content_type() != "image/jpeg":
                    self.send_json(415, {"error": "Expected image/jpeg"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    self.send_json(411, {"error": "Content-Length is required"})
                    return
                if not 1 <= length <= MAX_JPEG_BYTES:
                    self.send_json(413, {"error": "Frame exceeds the 2 MB limit"})
                    return
                try:
                    upload_generation = bridge.stream_generation
                    body = self.rfile.read(length)
                    if len(body) != length:
                        raise ValueError("Truncated upload")
                    sequence = bridge.accept_jpeg(body, generation=upload_generation)
                except (TimeoutError, socket.timeout):
                    self.send_json(408, {"error": "Upload timed out"})
                except (ValueError, cv2.error) as error:
                    self.send_json(400, {"error": str(error)})
                else:
                    self.send_json(200, {"ok": True, "seq": sequence, "stream_generation": bridge.stream_generation})

        # Reserve the port before changing any certificate files. A second
        # launcher must fail without replacing an active server's disk assets.
        server = _BoundedHTTPServer((self.host, self.port), Handler, context)
        try:
            self._materials = _certificate_material(self.state_dir, addresses)
            self.certificate_sha256 = self._materials["sha256"]
            self.ca_path = self._materials["ca_path"]
            context.load_cert_chain(str(self._materials["certificate"]), str(self._materials["key"]))
        except BaseException:
            server.server_close()
            raise
        self._server = server
        self.port = self._server.server_address[1]
        advertised = addresses if self.host == "0.0.0.0" else [self.host]
        self.urls = [f"https://{address}:{self.port}/?token={quote(self.token)}"
                     for address in dict.fromkeys(advertised or ["127.0.0.1"])]
        self.local_url = f"https://127.0.0.1:{self.port}/?token={quote(self.token)}"
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        kwargs={"poll_interval": .1}, name="phone-https", daemon=True)
        self._thread.start()
        return self

    def accept_jpeg(self, data: bytes, generation=None) -> int:
        if not 1 <= len(data) <= MAX_JPEG_BYTES:
            raise ValueError("Frame exceeds the 2 MB limit")
        width, height = _jpeg_dimensions(data)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape != (height, width, 3):
            raise ValueError("JPEG cannot be decoded")
        with self._condition:
            if self._closed:
                raise ValueError("Phone camera server is stopped")
            if generation is not None and generation != self._generation:
                raise ValueError("This upload belongs to a stopped camera stream")
            self._frame = frame
            self._received_at = time.monotonic()
            self._received_frames += 1
            self._condition.notify_all()
            return self._received_frames

    def read(self, timeout=.1):
        deadline = time.monotonic() + max(0., float(timeout))
        with self._condition:
            while not self._closed:
                if (self._frame is not None and self._received_frames > self._read_sequence
                        and time.monotonic() - self._received_at <= FRAME_MAX_AGE):
                    self._read_sequence = self._received_frames
                    self._last_read_generation = self._generation
                    self._last_read_received_at = self._received_at
                    return True, self._frame.copy()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._condition.wait(remaining)
        return False, None

    def clear_stream(self):
        with self._condition:
            self._frame = self._received_at = self._result = self._result_at = self._metadata = None
            self._result_input_at = None
            self._generation += 1
            self._result_seq += 1
            self._state, self._message = "waiting", "手机已停止传输，等待重新开启摄像头"
            self._condition.notify_all()

    def publish(self, canvas, metadata, generation=None) -> bool:
        ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise ValueError("Could not encode the result view")
        # Metadata must be small, JSON-compatible observations, never image arrays.
        metadata = dict(metadata)
        input_received_at = metadata.pop("input_received_at", None)
        packed_metadata = json.loads(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
        with self._condition:
            input_received_at = self._received_at if input_received_at is None else float(input_received_at)
            if (self._closed or self._received_at is None
                    or time.monotonic() - self._received_at > FRAME_MAX_AGE
                    or input_received_at is None or not np.isfinite(input_received_at)
                    or not 0 <= time.monotonic() - input_received_at <= FRAME_MAX_AGE
                    or generation is not None and generation != self._generation):
                return False
            self._result = encoded.tobytes()
            self._result_at = time.monotonic()
            self._result_input_at = input_received_at
            self._result_seq += 1
            self._metadata = packed_metadata
            return True

    def set_status(self, state, message):
        with self._condition:
            self._state, self._message = str(state), str(message)

    def public_status(self):
        with self._condition:
            now = time.monotonic()
            age = None if self._received_at is None else max(0., now - self._received_at)
            fresh = age is not None and age <= FRAME_MAX_AGE and not self._closed
            result_fresh = (fresh and self._result_input_at is not None
                            and now - self._result_input_at <= FRAME_MAX_AGE)
            return {"state": self._state, "message": self._message,
                    "connected": fresh, "received_frames": self._received_frames,
                    "last_frame_age": age, "result_seq": self._result_seq,
                    "result_age": None if self._result_at is None else max(0., now - self._result_at),
                    "stream_generation": self._generation,
                    "result_available": bool(result_fresh),
                    "metadata": self._metadata if result_fresh else None,
                    "certificate_name": CERTIFICATE_NAME, "certificate_sha256": self.certificate_sha256}

    def stop(self):
        self.clear_stream()
        with self._condition:
            self._closed = True
            self._state, self._message = "stopped", "电脑服务已停止"
            self._condition.notify_all()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2)
            self._thread = None
