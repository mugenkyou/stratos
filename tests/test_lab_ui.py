"""
STRATOS Lab in a real browser, driven over the DevTools protocol.

Needs Chrome or Chromium and built pages; skipped otherwise. Set
STRATOS_SCREENSHOTS to a directory to keep pictures.
"""

import asyncio
import base64
import itertools
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import pytest

uvicorn = pytest.importorskip("uvicorn")
connect = pytest.importorskip("websockets.sync.client").connect

from stratos.server.dashboard import STATIC, create_app  # noqa: E402
from stratos.server.lab import Limits  # noqa: E402

CHROME = next(filter(None, [
    os.environ.get("CHROME"), *map(shutil.which, ("google-chrome", "chromium", "chromium-browser", "chrome")),
    *(p for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome") if Path(p).exists())]), None)
pytestmark = [
    pytest.mark.skipif(CHROME is None, reason="no Chrome found"),
    pytest.mark.skipif(not (STATIC / "lab.html").exists(), reason="pages are not built"),
]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Page:
    def __init__(self, url):
        self.ws, self.ids, self.problems = connect(url, max_size=None), itertools.count(1), []
        for domain in ("Page", "Runtime", "Log"):
            self.send(f"{domain}.enable")

    def send(self, method, **params):
        number = next(self.ids)
        self.ws.send(json.dumps({"id": number, "method": method, "params": params}))
        while True:
            message = json.loads(self.ws.recv(timeout=30))
            if message.get("method") == "Runtime.exceptionThrown":
                self.problems.append(message["params"]["exceptionDetails"]["exception"].get("description"))
            if message.get("id") == number:
                assert "error" not in message, message
                return message["result"]

    def js(self, code):
        result = self.send("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True)
        assert "exceptionDetails" not in result, result
        return result["result"].get("value")

    def wait(self, condition, seconds=30):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.js(f"location.protocol === 'http:' && document.readyState === 'complete' && Boolean({condition})"):
                return
            assert self.problems == []
            time.sleep(0.1)
        raise AssertionError(f"timed out waiting for {condition}; page says: {self.js('document.body?.innerText')[:800]}")

    def shot(self, name, width=1440, height=1500):
        folder = os.environ.get("STRATOS_SCREENSHOTS")
        if folder:
            self.send("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)
            time.sleep(0.2)
            data = self.send("Page.captureScreenshot", format="png")["data"]
            (Path(folder) / f"{name}.png").write_bytes(base64.b64decode(data))


def serve(app):
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
    thread.start()
    while not server.started:
        time.sleep(0.05)
    return server, thread, f"http://127.0.0.1:{port}"


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    port, profile = free_port(), tmp_path_factory.mktemp("chrome")
    process = subprocess.Popen(
        [CHROME, "--headless=new", "--no-first-run", "--disable-gpu", "--window-size=1440,1000",
         *(["--no-sandbox"] if os.environ.get("CI") else []),
         f"--user-data-dir={profile}", f"--remote-debugging-port={port}", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    yield port
    process.terminate()
    process.wait(timeout=60)


@pytest.fixture
def page(browser):
    def open_page(url):
        request = urllib.request.Request(f"http://127.0.0.1:{browser}/json/new?{url}", method="PUT")
        opened = json.load(urllib.request.urlopen(request))
        p = Page(opened["webSocketDebuggerUrl"])
        pages.append(p)
        return p
    pages = []
    yield open_page
    for p in pages:
        p.ws.close()
        assert p.problems == []


SET = """((name, value) => { const f = document.querySelector(`[name="${name}"]`); f.value = value;
f.dispatchEvent(new Event('input', {bubbles: true})); f.dispatchEvent(new Event('change', {bubbles: true})); })"""


def test_researcher_workflow(page, tmp_path):
    server, thread, url = serve(create_app(["no_action", "heuristic", "random"], tmp_path / "runs",
                                           limits=Limits(workers=1)))
    try:
        p = page(f"{url}/lab.html")
        p.wait("document.querySelector('[name=a]')?.options.length === 3")
        p.shot("lab-empty", height=1000)
        for name, value in (("battery", "0.7"), ("max_steps", "80"), ("radiation", "none"), ("count", "3")):
            p.js(f"{SET}({name!r}, {value!r})")
        p.js("document.getElementById('add').click()")
        p.js("""(() => { const r = document.querySelector('.injection');
             r.querySelector('select').value = 'MEMORY_CORRUPTION'; r.querySelectorAll('input')[1].value = 3; })()""")
        p.js("document.querySelector('.primary').click()")
        p.wait("document.querySelector('#results table') && document.querySelectorAll('.chart').length === 7")

        run_id = p.js("new URLSearchParams(location.search).get('run')")
        details = json.load(urllib.request.urlopen(f"{url}/api/runs/{run_id}"))
        manifest = details["meta"]["manifest"]
        assert manifest["scenario"]["initial"]["battery"] == 0.7
        assert manifest["scenario"]["injections"] == [{"step": 20, "fault": "MEMORY_CORRUPTION", "severity": 3}]
        shown = p.js("document.querySelector('#results').innerText")
        recovery = details["results"]["controllers"]["heuristic"]["metrics"]["survival"]["mean"]
        assert f"{recovery:.3f}" in shown and "heuristic minus no_action" in shown

        assert p.js("document.querySelectorAll('.fault').length") == 0    # hidden until asked for
        p.js("document.getElementById('truth').click()")
        p.wait("document.querySelectorAll('.chart').length === 11 && document.querySelectorAll('.fault').length === 11")
        p.js("(() => { const s = document.getElementById('step'); s.value = 21; s.dispatchEvent(new Event('input')); })()")
        assert "Step 21 of 80" in p.js("document.getElementById('at').textContent")
        assert "MEMORY_CORRUPTION at 20" in p.js("document.getElementById('inspector').innerText")
        p.shot("lab-run", height=1900)
        p.shot("lab-narrow", width=420, height=1800)
        assert p.js("document.documentElement.scrollWidth <= innerWidth")

        links = p.js("[...document.querySelectorAll('#files a')].map(a => a.href)")
        assert len(links) == 7
        for link in links:
            assert urllib.request.urlopen(link).status == 200

        again = page(p.js("location.href"))    # the shared link opens the same episode
        again.wait("document.querySelectorAll('.chart').length === 7")
    finally:
        server.should_exit = True
        thread.join(timeout=15)


def test_failure_and_read_only_states(page, tmp_path):
    server, thread, url = serve(create_app(["no_action", "heuristic"], tmp_path / "runs", limits=Limits(episodes=4)))
    try:
        p = page(f"{url}/lab.html?run=missing")
        p.wait("document.getElementById('run-error').textContent.includes('no such run')")
        assert p.js("document.querySelector('[name=count]').value") == "2"    # the default respects the limit
        p.js("document.querySelector('[name=b]').value = 'no_action'")
        p.js("document.querySelector('.primary').click()")
        p.wait("document.getElementById('form-error').textContent.includes('two different')")
        p.js("document.querySelector('[name=b]').value = 'heuristic'; document.querySelector('[name=count]').max = 99; document.querySelector('[name=count]').value = 10")
        p.js("document.querySelector('.primary').click()")
        p.wait("document.getElementById('form-error').textContent.includes('Too large')")
    finally:
        server.should_exit = True
        thread.join(timeout=15)
    server, thread, url = serve(create_app(["no_action"], tmp_path / "runs", sandbox=False))
    try:
        p = page(f"{url}/lab.html")
        p.wait("document.querySelector('.primary').disabled")
        assert "read-only" in p.js("document.getElementById('form-error').textContent")
    finally:
        server.should_exit = True
        thread.join(timeout=15)
