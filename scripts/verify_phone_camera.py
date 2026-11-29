"""Bounded local browser + actual model integration check; not an iPhone test.

Uses an existing real frame as a Chromium fake camera. All artifacts are private
and Git-ignored. Requires optional playwright and a locally installed Edge.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "final_results" / ("phone_camera_smoke_" + time.strftime("%Y%m%d_%H%M%S"))
    output.mkdir(parents=True)
    source = ROOT / "data/real_pair05_v1/images/val/video02_f001229.png"
    if not source.is_file():
        raise SystemExit("This local verification requires the private real-frame fixture")
    frame = cv2.imdecode(np.fromfile(str(source), np.uint8), cv2.IMREAD_COLOR)
    height, width = frame.shape[:2]
    movie = output / "camera_fixture.y4m"
    with movie.open("wb") as handle:
        handle.write(f"YUV4MPEG2 W{width} H{height} F10:1 Ip A1:1 C420jpeg\nFRAME\n".encode())
        handle.write(cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes())
    report = {"kind": "desktop_browser_fake_camera_actual_model_integration",
              "physical_iphone_tested": False, "source": str(source), "checks": []}
    session = requests.Session()
    session.trust_env = False
    log = (output / "server.log").open("w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, "-u", str(ROOT / "scripts/phone_pair05_demo.py"),
                                "--host", "127.0.0.1", "--port", "0", "--no-show", "--full-frame",
                                "--max-seconds", "55", "--output", str(output / "server")],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    try:
        connection_path = output / "server/connection.json"
        deadline = time.monotonic() + 35
        while not connection_path.exists():
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Phone inference server did not start; inspect server.log")
            time.sleep(.2)
        connection = json.loads(connection_path.read_text(encoding="utf-8"))
        address = connection["local_url"]
        parts = urlsplit(address)
        base = f"{parts.scheme}://{parts.netloc}"
        query = "?" + parts.query
        ca = output / "server/connection/phone-ca.pem"
        session.verify = str(ca)

        def status():
            response = session.get(base + "/api/status" + query, timeout=5)
            response.raise_for_status()
            return response.json()

        while status()["state"] == "loading":
            if time.monotonic() > deadline:
                raise RuntimeError("Models did not become ready")
            time.sleep(.3)
        assert session.get(base + "/api/status", timeout=5).status_code == 403
        report["checks"].append("CA-verified TLS and missing-token rejection")
        cert = x509.load_pem_x509_certificate((output / "server/connection/phone-server.pem").read_bytes())
        spki = cert.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        spki_hash = base64.b64encode(hashlib.sha256(spki).digest()).decode()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel="msedge", headless=True, args=[
                "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                "--use-file-for-fake-video-capture=" + str(movie),
                "--ignore-certificate-errors-spki-list=" + spki_hash])
            try:
                page = browser.new_page(viewport={"width": 430, "height": 932}, device_scale_factor=1)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(address, wait_until="domcontentloaded")
                page.wait_for_timeout(600)
                assert status()["received_frames"] == 0
                report["checks"].append("Opening page does not open/upload camera automatically")
                assert page.evaluate("window.isSecureContext && !!navigator.mediaDevices")
                page.locator("#start").click()
                deadline = time.monotonic() + 18
                latest = None
                while time.monotonic() < deadline:
                    current = status()
                    if current.get("metadata") and len(current["metadata"].get("tracks", [])) == 2:
                        latest = current
                        break
                    page.wait_for_timeout(250)
                if latest is None:
                    report["last_status"] = current
                    report["camera_settings"] = page.evaluate("document.querySelector('#preview').srcObject?.getVideoTracks()[0]?.getSettings()")
                    page.screenshot(path=str(output / "failure_page.png"), full_page=True)
                    raise AssertionError("No real inference result with both fixture bricks within timeout")
                assert latest["metadata"]["pose_source"] == "actual_model_predictions"
                assert latest["metadata"]["source_kind"] == "phone_camera"
                assert latest["metadata"]["image_size"] == [540, 960]
                report["first_result"] = latest["metadata"]
                report["checks"].append("Browser video -> JPEG HTTPS -> actual GPU models -> 05/06 tracks/CAD result")
                response = session.get(base + "/result.jpg" + query, timeout=5)
                response.raise_for_status()
                assert cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR) is not None
                (output / "actual_result.jpg").write_bytes(response.content)
                page.wait_for_function("document.querySelector('#result').naturalWidth > 0", timeout=6000)
                page.screenshot(path=str(output / "mobile_page.png"), full_page=True)
                report["checks"].append("Returned JPEG actually displayed in mobile-sized browser page")
                await_generation = latest["stream_generation"]
                page.locator("#stop").click()
                page.wait_for_timeout(500)
                stopped = status()
                assert not stopped["connected"] and stopped["metadata"] is None
                assert stopped["stream_generation"] > await_generation
                assert session.get(base + "/result.jpg" + query, timeout=5).status_code == 204
                assert page.evaluate("document.querySelector('#preview').srcObject === null")
                report["checks"].append("Stop releases browser camera and clears server image/pose/result")
                count = stopped["received_frames"]
                page.locator("#start").click()
                deadline = time.monotonic() + 10
                while status()["received_frames"] <= count:
                    if time.monotonic() > deadline:
                        raise AssertionError("Restart did not resume uploads")
                    page.wait_for_timeout(200)
                page.locator("#stop").click()
                report["checks"].append("Stopped phone session can restart without stale frame queue")
                assert not errors, errors
                report["javascript_errors"] = errors
            finally:
                browser.close()
        process.wait(timeout=60)
        assert process.returncode == 0
        report["server_exit_code"] = process.returncode
        report["passed"] = True
    except Exception as error:
        report["passed"] = False
        report["error"] = repr(error)
        raise
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
        log.close()
        (output / "verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"output": str(output), "passed": report.get("passed"), "checks": report["checks"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
