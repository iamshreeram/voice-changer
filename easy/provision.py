#!/usr/bin/env python3
"""Provision, verify and repair the model assets used by the default RVC path.

Run with the venv interpreter, from any working directory:
    easy/.venv/bin/python easy/provision.py            # verify; download/repair what is missing or corrupt
    easy/.venv/bin/python easy/provision.py --offline  # never touch the network: verify, ingest easy/drop-in only

Assets live under easy/data/ (the server runs with cwd=easy/data):
    samples_0004_{t,o,d}.json        sample catalogs (read by /info)
    pretrain/hubert_base.pt          embedder (fairseq hubert)
    pretrain/rmvpe.onnx              f0 detector (rmvpe_onnx)
    model_dir/0/<model>.onnx         sample voice in slot 0 (Tsukuyomi-chan_o)
    model_dir/0/<icon>.png           its icon
    model_dir/0/params.json          slot metadata, written the way server SampleDownloader writes it

DROP-IN (manual placement when the network route is blocked): easy/drop-in/ holds files under their
ORIGINAL download names (rmvpe_20231006.onnx is also accepted as rmvpe.onnx). When a final file is
missing or corrupt and a drop-in file with the original name exists, the drop-in file is used INSTEAD
of downloading it. It is copied to <file>.part, validated exactly like a download, then published.
Drop-in files are never modified or deleted.

Every artifact is LOADED before it is published (torch.load / onnxruntime / json / PNG signature).
Verified artifacts are recorded in easy/data/manifest.json as {size, sha256, mtime, url}; url is the
download URL or "drop-in:<name>". The loaded files (PINNED) are checked against a fixed SHA-256 on EVERY run
and before any loader sees them; the manifest is only a record. Other files check size and mtime, and
sha256 is recomputed only when size or mtime changed.

Exit codes: 0 = all assets verified, nothing changed; 10 = something was (re)provisioned (a success: callers
            treat 0 and 10 as OK); 1 = failure (the message names the asset and says which files to place in
            easy/drop-in/). --offline still ingests and validates drop-ins and reuses verified files.
Environment:
    VC_DL_DEADLINE=<seconds>   per-file overall download deadline (default 900)
    VC_DATA_DIR=<path>         data directory override (tests)
    VC_DROP_IN_DIR=<path>      drop-in directory override (tests)
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
from collections import namedtuple
from urllib.parse import urljoin, urlsplit

import requests
import urllib3
import urllib3.util

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(HERE)
SERVER_DIR = os.path.join(REPO_DIR, "server")
DATA_DIR = os.path.abspath(os.environ.get("VC_DATA_DIR") or os.path.join(HERE, "data"))
DROP_IN_DIR = os.path.abspath(os.environ.get("VC_DROP_IN_DIR") or os.path.join(HERE, "drop-in"))
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.json")

EXIT_OK = 0
EXIT_CHANGED = 10
EXIT_FAIL = 1

CONNECT_TIMEOUT_S = 10
READ_TIMEOUT_S = 60
DEFAULT_DEADLINE_S = 900.0
ATTEMPTS = 2  # the first try plus ONE repair attempt
READ_CHUNK = 1 << 16

SLOT_INDEX = 0
SAMPLE_ID = "Tsukuyomi-chan_o"
CATALOG_ID = "samples_0004_o.json"  # the catalog that lists SAMPLE_ID

# SHA-256 pins for the files that are LOADED (torch.load / Fairseq / onnxruntime), keyed by the download name
# (the basename of the URL). Source: Hugging Face's published LFS metadata. A file is verified against its pin
# BEFORE any loader touches it (download, drop-in and warm-install paths alike). A missing pin, a wrong size or
# a wrong hash fails closed. The manifest's sha256 is only a record, never the trust source.
PINNED = {
    "hubert_base.pt": (
        189507909,
        "f54b40fd2802423a5643779c4861af1e9ee9c1564dc9d32f54f20b5ffba7db96",
    ),
    "rmvpe_20231006.onnx": (
        362003174,
        "84f0586308e36157f75b77c8591bf636d6719c0c4ba95f8faf3df479e7566219",
    ),
    "tsukuyomi_v2_40k_e100_simple.onnx": (
        55382411,
        "99d294dd30b1fcb2881285af9e9fcf0f5fab19187703ffdd746d5fb7b725fcf6",
    ),
}
PINNED_KINDS = ("torch", "onnx")  # artifact kinds that are loaded as code or pickles, so they need a pin

# Copied from server/const.py (production catalogs). Do not edit the server modules.
CATALOG_URLS = [
    "https://huggingface.co/wok000/vcclient_model/raw/main/samples_0004_t.json",
    "https://huggingface.co/wok000/vcclient_model/raw/main/samples_0004_o.json",
    "https://huggingface.co/wok000/vcclient_model/raw/main/samples_0004_d.json",
]
# URL NOTE: these use the mutable resolve/main ref on purpose. The SHA-256 pins in PINNED are the trust source:
# a changed upstream file fails its pin and is never loaded, so the URLs need no pinning of their own.
# Copied from server/downloader/WeightDownloader.py (default RVC path only).
HUBERT_URL = "https://huggingface.co/ddPn08/rvc-webui-models/resolve/main/embeddings/hubert_base.pt"
RMVPE_URL = "https://huggingface.co/wok000/weights_gpl/resolve/main/rmvpe/rmvpe_20231006.onnx"

# Download routes (F3). Every URL that is requested must pass require_approved_url(): the constants above, the
# catalog-chosen model and icon URLs, and every redirect hop. The scheme must be https. The host must match an
# APPROVED_HOSTS name exactly, or end with one of APPROVED_HOST_SUFFIXES (Hugging Face's CDN, LFS and xet hosts).
# Substring matches are refused. Tests patch these constants for loopback servers; there is no environment switch.
APPROVED_HOSTS = frozenset({"huggingface.co", "hf.co"})
APPROVED_HOST_SUFFIXES = (".huggingface.co", ".hf.co")
ALLOWED_SCHEMES = ("https",)
# The authority of a download URL (R7-2): ASCII letters, digits, dots and hyphens, then an optional port. https may
# only use port 443. Other schemes never reach production (ALLOWED_SCHEMES); the loopback tests use http on random ports.
AUTHORITY_RE = re.compile(r"([a-z0-9.-]+)(?::([0-9]{1,5}))?")

# Extra drop-in names accepted for an original download name (the task asks for rmvpe.onnx too).
DROP_IN_ALIASES = {"rmvpe_20231006.onnx": ["rmvpe.onnx"]}

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
OK_STATES = ("ok", "ok-touched", "unrecorded")


class ProvisionError(Exception):
    """A bounded, user-facing failure. The message names the asset.

    needed lists (file name, original URL) pairs the user can place in DROP_IN_DIR.
    """

    def __init__(self, message, needed=()):
        super().__init__(message)
        self.needed = list(needed)


class DropInError(ProvisionError):
    """A drop-in file exists but is not a valid artifact. Never retried; the file is never touched."""


class DownloadTimeout(ProvisionError):
    """The per-file overall deadline passed while connecting, waiting for headers or redirects, or reading the body."""


class PinError(ProvisionError):
    """A file does not match its pinned SHA-256, or has no pin. It is never loaded or installed."""


class UrlRefused(ProvisionError):
    """A URL, or a redirect to it, has a disallowed scheme or host. Refused before any request is sent to it.

    Deterministic, so it is never retried, and nothing is published.
    """


class Cancelled(Exception):
    """Raised inside a download worker after the supervising thread has given up on that transfer."""


# An absolute monotonic deadline and the length of the budget it was set from.
Budget = namedtuple("Budget", "deadline_at seconds")


class PartWriter:
    """The .part file of one transfer. Every open, write and the final OK check runs under one lock and checks
    the cancel flag first, so nothing can be written to the .part, or reported as finished, after cancel().
    """

    def __init__(self, part_path):
        self.part_path = part_path
        self.lock = threading.Lock()
        self.cancelled = False
        self.handle = None

    def _refuse_if_cancelled(self):
        if self.cancelled:
            raise Cancelled("the transfer was cancelled by its deadline")

    def open(self):
        with self.lock:
            self._refuse_if_cancelled()
            self.handle = open(self.part_path, "wb")

    def write(self, data):
        with self.lock:
            self._refuse_if_cancelled()
            self.handle.write(data)

    def finish(self):
        """Close the file after a complete transfer. Returns False if the transfer was cancelled meanwhile."""
        with self.lock:
            if self.cancelled:
                return False
            self.handle.close()
            return True

    def abort(self):
        """Worker-side failure: close the file. The supervising thread removes the .part."""
        with self.lock:
            if self.handle is not None:
                self.handle.close()

    def cancel(self):
        """Supervisor side: from now on no open, write or finish succeeds."""
        with self.lock:
            self.cancelled = True
            if self.handle is not None:
                self.handle.close()


def timeout_message(url, deadline_s):
    return f"download timed out after {deadline_s:.0f}s for {url}; place the file in {display_path(DROP_IN_DIR)}/ instead"


def budget_left(end):
    return max(0.0, end - time.monotonic())


def log(message):
    print(f"[provision] {message}", flush=True)


def display_path(path):
    rel = os.path.relpath(path, REPO_DIR)
    return path if rel.startswith("..") else rel


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_manifest():
    if not os.path.isfile(MANIFEST_PATH):
        return {}
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle).get("assets", {})
    except (OSError, ValueError):
        return {}  # an unreadable manifest only means "re-verify everything"


def save_manifest(assets):
    tmp_path = MANIFEST_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump({"version": 1, "assets": assets}, handle, indent=2, sort_keys=True)
    os.replace(tmp_path, MANIFEST_PATH)


def record(assets, relpath, source):
    """Record a published file. source is its download URL, 'drop-in:<name>' or 'generated'."""
    path = os.path.join(DATA_DIR, relpath)
    stat = os.stat(path)
    assets[relpath] = {
        "size": stat.st_size,
        "sha256": sha256_of(path),
        "mtime": stat.st_mtime,
        "url": source,
    }


# ---------------------------------------------------------------- validation (load, do not just stat)

def validate(kind, path):
    """Raise on anything that would not load in the server. Called before publishing."""
    if kind == "torch":
        import torch

        torch.load(path, map_location="cpu")
    elif kind == "onnx":
        import onnxruntime

        onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    elif kind == "json":
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict) or not data:
            raise ValueError("JSON document is empty or not an object")
    elif kind == "png":
        with open(path, "rb") as handle:
            if handle.read(len(PNG_SIGNATURE)) != PNG_SIGNATURE:
                raise ValueError("not a PNG file")
    else:
        raise ValueError(f"unknown artifact kind {kind!r}")


# ---------------------------------------------------------------- pinned checksums (the trust source)

def verify_pin(path, pin_name, action="delete it and download again"):
    """Raise PinError unless path has exactly the pinned size and SHA-256. Never loads the file.

    The size is compared first (cheap); then the file is hashed in 1 MB blocks.
    """
    pin = PINNED.get(pin_name)
    if pin is None:
        raise PinError(f"{pin_name} has no pinned SHA-256, so it is refused and never loaded")
    pinned_size, pinned_sha = pin
    actual_size = os.path.getsize(path)
    if actual_size != pinned_size:
        raise PinError(f"{pin_name} is {actual_size} bytes but its pinned size is {pinned_size}; {action}")
    actual_sha = sha256_of(path)
    if actual_sha != pinned_sha:
        raise PinError(
            f"{pin_name} SHA-256 is {actual_sha[:12]}... but the pinned value is {pinned_sha[:12]}...; {action}"
        )


def checked_validate(kind, path, pin_name):
    """validate() behind the pin: a loaded kind (torch, onnx) is verified before its loader is called."""
    if kind in PINNED_KINDS:
        verify_pin(path, pin_name)
    validate(kind, path)


# ---------------------------------------------------------------- drop-in

def find_drop_in(download_name):
    """Return the drop-in file for an original download name, or None."""
    for name in [download_name] + DROP_IN_ALIASES.get(download_name, []):
        path = os.path.join(DROP_IN_DIR, name)
        if os.path.isfile(path):
            return path
    return None


def copy_drop_in_to_part(source, dest, kind, url):
    """Copy a user file to dest + '.part' and validate it like a download. Never touches source."""
    part_path = dest + ".part"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    pin_name = os.path.basename(url)
    if kind in PINNED_KINDS:
        try:
            verify_pin(source, pin_name, action=f"replace it with a complete copy of {url}")
        except PinError as exc:  # a file that fails its pin is never copied
            raise DropInError(
                f"{display_path(source)} failed its checksum: {exc}. The file was left untouched and not copied.",
                needed=[(os.path.basename(source), url)],
            )
    shutil.copyfile(source, part_path)
    try:
        checked_validate(kind, part_path, pin_name)
    except Exception as exc:
        os.remove(part_path)
        raise DropInError(
            f"{display_path(source)} is not a valid {kind} file ({type(exc).__name__}: {exc}). "
            f"The file was left untouched; replace it with a complete copy of {url}",
            needed=[(os.path.basename(source), url)],
        )
    return part_path


def ingest_drop_in(source, relpath, url, kind, assets):
    dest = os.path.join(DATA_DIR, relpath)
    part_path = copy_drop_in_to_part(source, dest, kind, url)
    os.replace(part_path, dest)
    record(assets, relpath, "drop-in:" + os.path.basename(source))
    log(f"ok {relpath} (from {display_path(source)}, {os.path.getsize(dest)} bytes, loaded and recorded)")


# ---------------------------------------------------------------- download

def download_deadline_s():
    raw = os.environ.get("VC_DL_DEADLINE")
    if raw is None or raw == "":
        return DEFAULT_DEADLINE_S
    try:
        value = float(raw)
    except ValueError:
        raise ProvisionError(f"VC_DL_DEADLINE must be a number of seconds, got {raw!r}")
    if value <= 0:
        raise ProvisionError("VC_DL_DEADLINE must be positive")
    return value


def iter_body(response):
    """Yield body bytes as they arrive, so the deadline is checked after every socket read."""
    raw = response.raw
    if hasattr(raw, "read1"):  # urllib3 >= 2: returns after at most one socket read
        while True:
            chunk = raw.read1(READ_CHUNK, decode_content=True)
            if not chunk:
                return
            yield chunk
    else:
        yield from response.iter_content(chunk_size=READ_CHUNK)


def host_is_approved(host):
    if host in APPROVED_HOSTS:
        return True
    return any(host.endswith(suffix) and len(host) > len(suffix) for suffix in APPROVED_HOST_SUFFIXES)


def url_text_problem(url):
    """Return why the raw URL text is refused, or None. Runs before any URL parser sees the text."""
    for char in url:
        if ord(char) < 0x21 or ord(char) >= 0x7F:  # spaces, control characters, DEL and non-ASCII
            return f"it contains a space, control or non-ASCII character (code point {ord(char):#x})"
    if "\\" in url:
        return "it contains a backslash"
    return None


def check_transport_destination(url, host, scheme):
    """Belt and braces: the host the transport will connect to must be the host that was validated.

    requests reparses the URL string with its own rules, so this builds the prepared URL the way the transport does
    and compares its host and scheme with the validated ones. A difference, or a host that is not approved, is refused.
    """
    try:
        destination = urllib3.util.parse_url(requests.Request("GET", url).prepare().url)
    except Exception as exc:  # the transport cannot parse it either: refuse rather than guess
        raise UrlRefused(f"refused download URL {url!r}: the transport cannot parse it ({type(exc).__name__})")
    dest_host = (destination.host or "").lower()
    dest_scheme = (destination.scheme or "").lower()
    if dest_host != host or dest_scheme != scheme or not host_is_approved(dest_host):
        raise UrlRefused(
            f"refused download URL {url!r}: the transport would connect to host {dest_host!r}, not the validated {host!r}"
        )


def require_approved_url(url):
    """Raise UrlRefused unless url is a plain https URL naming an approved host. Sends no request.

    The check is strict, in this order: (1) the raw text has no space, control, non-ASCII or backslash characters;
    (2) the scheme is allowed; (3) the authority (text before the first '/', '?' or '#') has no user information and
    no percent-encoding, and matches AUTHORITY_RE with no empty labels; (4) the host, lower-cased, is approved exactly
    or by suffix; (5) https allows only port 443; (6) the host the transport would really connect to (from the
    prepared request) is the same approved host. Any failure raises UrlRefused and nothing is sent.
    """
    problem = url_text_problem(url)
    if problem is not None:
        raise UrlRefused(f"refused download URL {url!r}: {problem}")
    try:
        parts = urlsplit(url)
        parts.port  # an invalid port is refused too
    except ValueError as exc:
        raise UrlRefused(f"refused download URL {url!r}: it is not a valid URL ({exc})")
    if parts.scheme not in ALLOWED_SCHEMES:
        allowed = " or ".join(ALLOWED_SCHEMES)
        raise UrlRefused(f"refused download URL {url!r}: scheme {parts.scheme!r} is not allowed (only {allowed})")
    _scheme_text, _colon, rest = url.partition(":")
    if not rest.startswith("//"):
        raise UrlRefused(f"refused download URL {url!r}: it has no authority (expected scheme://host/path)")
    authority = re.split(r"[/?#]", rest[2:], maxsplit=1)[0]
    if "@" in authority:
        raise UrlRefused(f"refused download URL {url!r}: user information in a download URL is not allowed")
    if "%" in authority:
        raise UrlRefused(f"refused download URL {url!r}: percent-encoding in the host is not allowed")
    match = AUTHORITY_RE.fullmatch(authority.lower())
    if match is None:
        raise UrlRefused(f"refused download URL {url!r}: the host part {authority!r} is not a plain host name")
    host, port = match.group(1), match.group(2)
    if any(label == "" for label in host.split(".")):
        raise UrlRefused(f"refused download URL {url!r}: host {host!r} has an empty label (leading, trailing or double dot)")
    if not host_is_approved(host):
        raise UrlRefused(f"refused download URL {url!r}: host {host!r} is not an approved download host")
    if port is not None and parts.scheme == "https" and int(port) != 443:
        raise UrlRefused(f"refused download URL {url!r}: port {port} is not allowed for https (only 443)")
    check_transport_destination(url, host, parts.scheme)


MAX_REDIRECTS = 5
REDIRECT_CODES = (301, 302, 303, 307, 308)


def open_response(url, budget, holder):
    """GET url without automatic redirects (each hop is budgeted); return the final response.

    Each request gets timeouts no longer than the time left. holder['response'] is set as soon as a response
    object exists, so the supervising thread can close it when the deadline passes. When holder['url_policy']
    is set, it is called with the URL of every hop (the first URL and each redirect target, resolved against the
    current URL) before the request for that hop is sent.
    """
    current = url
    policy = holder.get("url_policy")
    for _hop in range(MAX_REDIRECTS + 1):
        if policy is not None:
            policy(current)  # F3: a refused hop raises here, before any request is sent to it
        remaining = budget.deadline_at - time.monotonic()
        if remaining <= 0:
            raise DownloadTimeout(timeout_message(url, budget.seconds))
        try:
            response = requests.get(
                current,
                stream=True,
                allow_redirects=False,
                timeout=(min(CONNECT_TIMEOUT_S, remaining), min(READ_TIMEOUT_S, remaining)),
            )
        except requests.exceptions.Timeout:
            raise DownloadTimeout(timeout_message(url, budget.seconds))
        holder["response"] = response
        location = response.headers.get("Location")
        if response.status_code in REDIRECT_CODES and location:
            response.close()
            current = urljoin(current, location)
            continue
        return response
    raise ProvisionError(f"more than {MAX_REDIRECTS} redirects for {url}; the URL does not resolve to a file")


def download_body(url, writer, budget, holder):
    """Worker body: GET url and stream its bytes into writer. Runs in the download worker thread only."""
    response = open_response(url, budget, holder)
    try:
        response.raise_for_status()
        declared = response.headers.get("Content-Length")
        encoded = "Content-Encoding" in response.headers
        writer.open()  # refused (Cancelled) if the supervisor has already given up on this transfer
        written = 0
        for chunk in iter_body(response):
            if time.monotonic() > budget.deadline_at:
                raise DownloadTimeout(timeout_message(url, budget.seconds))
            writer.write(chunk)
            written += len(chunk)
    finally:
        response.close()
    if declared is not None and not encoded and written != int(declared):
        raise ProvisionError(f"truncated download from {url}: got {written} of {declared} bytes")


def close_response_later(response):
    """Close a response on a daemon thread. Closing a socket another thread is still reading can block for the
    whole read timeout, so the deadline path must never wait for it."""

    def close():
        try:
            response.close()
        except Exception:  # best effort: the transfer is already cancelled and its .part is deleted
            pass

    threading.Thread(target=close, name="vc-download-close", daemon=True).start()


def discard_part(part_path):
    try:
        os.remove(part_path)
    except FileNotFoundError:
        pass


def fetch_to_part(url, dest, deadline_s, downloader=None, url_policy=None):
    """Download url into dest + '.part' under ONE wall-clock deadline. Returns the .part path.

    The transfer runs in a daemon worker thread. This thread waits with join() until the deadline, which covers
    connect, the header wait, every redirect hop and every body read. A transfer still running at the deadline is
    cancelled: the PartWriter refuses every later write, the response is closed on a background thread, the
    .part is deleted and DownloadTimeout is raised at once, without waiting for the worker or the close. Only this thread ever publishes (publish() renames the .part), and it gets a path
    back only when the worker finished OK in time, so a late worker cannot write or publish anything.
    downloader is a test seam with the signature of download_body.
    url_policy, when given, is called with every hop's URL before its request (production passes
    require_approved_url). None means no URL check; that is only for the loopback transport tests.
    """
    part_path = dest + ".part"
    if os.path.exists(part_path):
        os.remove(part_path)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    budget = Budget(time.monotonic() + deadline_s, deadline_s)
    writer = PartWriter(part_path)
    holder = {"url_policy": url_policy}
    outcome = {}

    def work():
        try:
            (downloader or download_body)(url, writer, budget, holder)
            outcome["ok"] = writer.finish()
        except BaseException as exc:  # reported to the supervising thread below, never raised here
            writer.abort()
            outcome["error"] = exc

    worker = threading.Thread(target=work, name="vc-download", daemon=True)
    worker.start()
    worker.join(max(0.0, budget.deadline_at - time.monotonic()))
    if worker.is_alive():
        writer.cancel()
        response = holder.get("response")
        if response is not None:
            close_response_later(response)
        discard_part(part_path)
        raise DownloadTimeout(timeout_message(url, deadline_s))
    error = outcome.get("error")
    if error is not None:
        discard_part(part_path)
        timed_out = isinstance(error, (requests.exceptions.Timeout, urllib3.exceptions.TimeoutError, socket.timeout))
        clock_ran_out = time.monotonic() >= budget.deadline_at
        transport = isinstance(error, (requests.exceptions.RequestException, urllib3.exceptions.HTTPError, OSError))
        if timed_out or (clock_ran_out and transport):
            raise DownloadTimeout(timeout_message(url, deadline_s)) from error
        raise error
    if not outcome.get("ok"):
        discard_part(part_path)
        raise DownloadTimeout(timeout_message(url, deadline_s))
    return part_path


def publish(url, relpath, kind, assets, deadline_s, url_policy=None):
    """Download, validate the .part file, then atomically rename it into place and record it.

    url_policy (production: require_approved_url) is checked for the URL before anything is touched, and again for
    every redirect hop. A refused URL or hop raises UrlRefused: the .part is removed and nothing is published.
    """
    if url_policy is not None:
        url_policy(url)
    dest = os.path.join(DATA_DIR, relpath)
    last_error = None
    end = time.monotonic() + deadline_s  # one overall budget shared by every attempt of this file
    for attempt in range(1, ATTEMPTS + 1):
        if attempt > 1:
            log(f"repairing {relpath} (one retry after: {last_error})")
        try:
            log(f"downloading {relpath} ...")
            part_path = fetch_to_part(url, dest, budget_left(end), url_policy=url_policy)
            checked_validate(kind, part_path, os.path.basename(url))
            os.replace(part_path, dest)
            record(assets, relpath, url)
            log(f"ok {relpath} ({os.path.getsize(dest)} bytes, loaded and recorded)")
            return
        except UrlRefused:
            discard_part(dest + ".part")
            raise  # deterministic: a repeat attempt would be refused the same way
        except Exception as exc:  # network, HTTP, validation or disk errors: retry once, then report
            last_error = f"{type(exc).__name__}: {exc}"
            leftover = dest + ".part"
            if os.path.exists(leftover):
                os.remove(leftover)
    raise ProvisionError(
        f"{relpath} is missing and could not be downloaded from {url} ({last_error})",
        needed=[(os.path.basename(url), url)],
    )


# ---------------------------------------------------------------- verification of existing files

def check_recorded(relpath, kind, assets):
    """Return 'ok', 'ok-touched', 'missing', 'corrupt' or 'unrecorded' for a file.

    Warm path: size and mtime only. sha256 is recomputed only when mtime moved.
    """
    path = os.path.join(DATA_DIR, relpath)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return "missing"
    record_entry = assets.get(relpath)
    if record_entry is None:
        return "unrecorded"
    stat = os.stat(path)
    if stat.st_size != record_entry["size"]:
        return "corrupt"
    if stat.st_mtime != record_entry["mtime"]:
        if sha256_of(path) != record_entry["sha256"]:
            return "corrupt"
        record_entry["mtime"] = stat.st_mtime  # same bytes, only the timestamp moved
        return "ok-touched"
    return "ok"


def ensure_single(relpath, url, kind, assets, deadline_s, offline):
    """Make one standalone asset valid. Returns True when anything was (re)provisioned."""
    dest = os.path.join(DATA_DIR, relpath)
    state = check_recorded(relpath, kind, assets)
    pin_name = os.path.basename(url)
    if state in ("ok", "ok-touched"):
        try:
            if kind in PINNED_KINDS:
                verify_pin(dest, pin_name)  # every run re-checks the pin before anything trusts the file
            if kind == "onnx" and relpath.endswith("rmvpe.onnx"):
                validate(kind, dest)  # R3-5: cheap warm load check of the f0 model (its pin is verified above)
        except Exception as exc:
            log(f"{relpath} failed verification ({exc}); treating as corrupt")
            state = "corrupt"
        else:
            log(f"verified {relpath}")
            return False
    if state == "unrecorded":
        try:
            checked_validate(kind, dest, pin_name)
            record(assets, relpath, url)
            log(f"verified {relpath} (first time; loaded and recorded)")
            return False
        except Exception as exc:
            log(f"{relpath} failed verification ({exc}); treating as corrupt")
            state = "corrupt"

    drop_in = find_drop_in(os.path.basename(url))
    if drop_in is not None:
        log(f"using {display_path(drop_in)} instead of downloading {relpath}")
        ingest_drop_in(drop_in, relpath, url, kind, assets)
        return True

    if state == "corrupt" and os.path.exists(dest):
        log(f"{relpath} failed verification; deleting it for re-download")
        os.remove(dest)
    if offline:
        raise ProvisionError(
            f"asset {relpath} is {state} and --offline was given; reconnect and rerun easy/setup.sh",
            needed=[(os.path.basename(url), url)],
        )
    publish(url, relpath, kind, assets, deadline_s, url_policy=require_approved_url)
    return True


# ---------------------------------------------------------------- slot 0 (sample voice)

def load_sample_entry():
    catalog_path = os.path.join(DATA_DIR, CATALOG_ID)
    try:
        with open(catalog_path, "r", encoding="utf-8") as handle:
            catalog = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ProvisionError(f"slot {SLOT_INDEX} needs {CATALOG_ID}, which is not readable ({exc})")
    for entries in catalog.values():
        for entry in entries if isinstance(entries, list) else []:
            if entry.get("id") == SAMPLE_ID:
                return entry
    raise ProvisionError(f"sample {SAMPLE_ID} is not listed in {CATALOG_ID}")


# F1: the catalog chooses the slot-0 file names. These may not collide with each other, with the sidecar,
# with pretrain assets or with temporary files, and may never escape the slot directory.
RESERVED_SLOT_NAMES = ("params.json",)
PRETRAIN_PIN_NAMES = ("hubert_base.pt", "rmvpe_20231006.onnx")  # pinned pretrain assets, never slot-0 files
TEMP_NAME_SUFFIXES = (".part", ".tmp")
UNSAFE_NAME_CHARS = frozenset('\\/:*?"<>|#')


def catalog_file_name(raw, role):
    """The plain file name a catalog value names inside slot 0, or ProvisionError. Paths are refused outright."""
    if not isinstance(raw, str) or not raw:
        raise ProvisionError(f"catalog {role} is missing; refused")
    if raw.startswith("/") or "\\" in raw or "\x00" in raw:
        raise ProvisionError(f"catalog {role} {raw!r} is a path, not a file name; refused")
    segments = raw.split("/")
    if any(segment in (".", "..") for segment in segments):
        raise ProvisionError(f"catalog {role} {raw!r} has a '.' or '..' path segment; refused")
    name = segments[-1]
    if not name or name.startswith("."):
        raise ProvisionError(f"catalog {role} {raw!r} has no usable file name (hidden or empty); refused")
    if any(char in UNSAFE_NAME_CHARS or ord(char) < 32 for char in name):
        raise ProvisionError(f"catalog {role} {name!r} contains characters that are not allowed; refused")
    if name.lower() in RESERVED_SLOT_NAMES or name.lower().endswith(TEMP_NAME_SUFFIXES):
        raise ProvisionError(f"catalog {role} {name!r} is a reserved or temporary name; refused")
    return name


def slot_model_pins():
    """The pinned slot-0 model names: every pinned .onnx that is not a pretrain asset."""
    return [name for name in PINNED if name.lower().endswith(".onnx") and name not in PRETRAIN_PIN_NAMES]


def check_slot0_names(model_name, icon_name):
    """Refuse a catalog pair that could collide with or shadow the verified model. Runs before anything is staged."""
    if model_name not in slot_model_pins():
        raise ProvisionError(f"catalog model {model_name!r} is not the pinned sample model; refused")
    if icon_name.casefold() == model_name.casefold():
        raise ProvisionError(f"catalog icon {icon_name!r} collides with the model file name; refused")
    if icon_name.lower().endswith(MODEL_EXTENSIONS):
        raise ProvisionError(f"catalog icon {icon_name!r} has a model extension; refused")


def build_slot_params(staging_root, entry, model_name, icon_name):
    """Write params.json exactly as the server's SampleDownloader does (via server code)."""
    if SERVER_DIR not in sys.path:
        sys.path.insert(0, SERVER_DIR)
    from data.ModelSlot import RVCModelSlot, saveSlotInfo
    from voice_changer.RVC.RVCModelSlotGenerator import RVCModelSlotGenerator

    slot = RVCModelSlot()
    slot.modelFile = model_name
    slot.iconFile = icon_name
    slot.sampleId = entry["id"]
    slot.credit = entry.get("credit", "")
    slot.description = entry.get("description", "")
    slot.name = entry.get("name", "")
    slot.termsOfUseUrl = entry.get("termsOfUseUrl", "")
    slot.defaultTune = 0
    slot.defaultIndexRatio = 0
    slot.defaultProtect = 0.5
    slot.isONNX = model_name.endswith(".onnx")
    model_path = os.path.join(staging_root, str(SLOT_INDEX), model_name)
    # F1: the last check before the ONNX loader reads the file. A swap after the staging-time check fails closed
    # here, before the loader is called.
    verify_pin(model_path, model_name)
    slot = RVCModelSlotGenerator._setInfoByONNX(model_path, slot)
    saveSlotInfo(staging_root, SLOT_INDEX, slot)  # writes <staging_root>/0/params.json


MODEL_EXTENSIONS = (".onnx", ".pth", ".pt", ".safetensors")


def remove_unexpected_models(slot_dir, model_name, assets):
    """Delete every model-extension file in the slot-0 directory except the pinned model, and log each one.

    The server loads whatever the sidecar names, so a second model file here is never allowed to stay. Only
    files directly inside slot 0 are touched. Returns the removed names.
    """
    removed = []
    if not os.path.isdir(slot_dir):
        return removed
    for name in sorted(os.listdir(slot_dir)):
        path = os.path.join(slot_dir, name)
        if name == model_name or not name.lower().endswith(MODEL_EXTENSIONS) or os.path.isdir(path):
            continue
        os.remove(path)
        assets.pop(f"model_dir/{SLOT_INDEX}/{name}", None)
        log(f"removed unexpected model file model_dir/{SLOT_INDEX}/{name} (only the pinned model may stay)")
        removed.append(name)
    return removed


def expected_sidecar(entry, model_name, icon_name):
    """The params.json the server would write for slot 0, built from the catalog entry and the pinned model.

    The verified model is read in place through a link in a temporary directory, and the same build_slot_params
    code as a fresh install produces the content, so the expected file is never taken from the existing one.
    """
    with tempfile.TemporaryDirectory(prefix="vc-sidecar-") as tmp_root:
        slot_tmp = os.path.join(tmp_root, str(SLOT_INDEX))
        os.makedirs(slot_tmp)
        live_model = os.path.join(DATA_DIR, "model_dir", str(SLOT_INDEX), model_name)
        os.symlink(os.path.abspath(live_model), os.path.join(slot_tmp, model_name))
        build_slot_params(tmp_root, entry, model_name, icon_name)
        with open(os.path.join(slot_tmp, "params.json"), "r", encoding="utf-8") as handle:
            return json.load(handle)


def repair_sidecar(entry, model_name, icon_name, params_path):
    """Make slot 0's params.json equal the expected content. Returns True when it was rewritten.

    The existing file is only read and compared as JSON, never loaded by the server's code. A rewrite is atomic:
    a temporary file in the same directory, flushed to disk, then os.replace.
    """
    expected = expected_sidecar(entry, model_name, icon_name)
    try:
        with open(params_path, "r", encoding="utf-8") as handle:
            current = json.load(handle)
    except (OSError, ValueError):
        current = None
    if current == expected:
        return False
    tmp_path = params_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(expected, handle, indent=4)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, params_path)
    return True


def ensure_slot0(assets, deadline_s, offline):
    """Slot 0 is published as one directory: staged, fully validated, then renamed into place."""
    entry = load_sample_entry()
    model_name = catalog_file_name(entry.get("modelUrl"), "model URL")
    icon_name = catalog_file_name(entry.get("icon"), "icon")
    check_slot0_names(model_name, icon_name)  # F1: refused before anything is staged or removed
    require_approved_url(entry["modelUrl"])  # F3: catalog URLs are checked before any request or file change
    require_approved_url(entry["icon"])
    slot_dir = os.path.join(DATA_DIR, "model_dir", str(SLOT_INDEX))
    members = [
        (f"model_dir/{SLOT_INDEX}/{model_name}", entry["modelUrl"], "onnx"),
        (f"model_dir/{SLOT_INDEX}/{icon_name}", entry["icon"], "png"),
        (f"model_dir/{SLOT_INDEX}/params.json", None, "json"),
    ]
    removed = remove_unexpected_models(slot_dir, model_name, assets)
    states = [check_recorded(rel, kind, assets) for rel, _url, kind in members]
    for index, (rel, _url, _kind) in enumerate(members):
        if os.path.islink(os.path.join(DATA_DIR, rel)):  # a link may point outside the slot: never trusted
            states[index] = "corrupt"
    # R-S1: every pinned file present is hash-checked against its pin before the "all verified" shortcut
    for index, (rel, url, kind) in enumerate(members):
        if states[index] in OK_STATES and kind in PINNED_KINDS:
            try:
                verify_pin(os.path.join(DATA_DIR, rel), os.path.basename(url))
            except PinError as exc:
                log(f"{rel} failed verification ({exc}); treating as corrupt")
                states[index] = "corrupt"
    # a file present without a manifest record must still load before it is trusted
    for index, (rel, url, kind) in enumerate(members):
        if states[index] == "unrecorded":
            try:
                checked_validate(kind, os.path.join(DATA_DIR, rel), os.path.basename(url or ""))
            except Exception:
                states[index] = "corrupt"
    # S1: the sidecar decides which model file and loader the server uses, so it is regenerated from the catalog
    # entry and the verified model on every run. Only a file that differs from the expected content is rewritten.
    params_rel = f"model_dir/{SLOT_INDEX}/params.json"
    rewritten = False
    if states[0] in OK_STATES:
        try:
            rewritten = repair_sidecar(entry, model_name, icon_name, os.path.join(DATA_DIR, params_rel))
        except Exception as exc:
            log(f"{params_rel} could not be regenerated ({exc}); treating it as corrupt")
            states[2] = "corrupt"
        else:
            if rewritten:
                states[2] = "ok"
                assets.pop(params_rel, None)  # re-recorded below from the new bytes
                log(f"repaired {params_rel}: it did not match the catalog entry and the pinned model")
    if all(state in OK_STATES for state in states):
        for rel, url, _kind in members:
            if rel not in assets:
                record(assets, rel, url or "generated")
        if rewritten or removed:
            log(f"repaired slot {SLOT_INDEX} ({SAMPLE_ID})")
            return True
        log(f"verified slot {SLOT_INDEX} ({SAMPLE_ID})")
        return False

    bad = [(rel, url) for (rel, url, _kind), state in zip(members, states) if state not in OK_STATES]
    # --offline never downloads: each bad downloadable file needs a local drop-in, otherwise we name it.
    # Verified files are reused, drop-ins are ingested, the sidecar params.json is generated locally.
    if offline:
        absent = [(rel, url) for rel, url in bad if url and find_drop_in(os.path.basename(url)) is None]
        if absent:
            raise ProvisionError(
                f"slot {SLOT_INDEX} ({SAMPLE_ID}) is incomplete or corrupt and --offline was given; "
                f"no local file for: {', '.join(os.path.basename(rel) for rel, _ in absent)}",
                needed=[(os.path.basename(url), url) for _rel, url in absent],
            )

    log(f"building slot {SLOT_INDEX} ({SAMPLE_ID}) in a staging directory")
    staging_root = os.path.join(DATA_DIR, "model_dir", ".staging-slot0")
    shutil.rmtree(staging_root, ignore_errors=True)
    staged_slot = os.path.join(staging_root, str(SLOT_INDEX))
    os.makedirs(staged_slot)
    sources = {}
    last_error = None
    budgets = {}  # one overall deadline per file, shared by its attempts
    state_by_name = {model_name: states[0], icon_name: states[1]}
    for attempt in range(1, ATTEMPTS + 1):
        try:
            for name, url, kind in ((model_name, entry["modelUrl"], "onnx"), (icon_name, entry["icon"], "png")):
                rel = f"model_dir/{SLOT_INDEX}/{name}"
                dest = os.path.join(staged_slot, name)
                drop_in = find_drop_in(name)
                if state_by_name[name] in OK_STATES:
                    # already verified in the live slot: reuse it instead of downloading it again
                    part_path = dest + ".part"
                    shutil.copyfile(os.path.join(slot_dir, name), part_path)
                    checked_validate(kind, part_path, name)
                    sources[name] = assets.get(rel, {}).get("url", url)
                elif drop_in is not None:
                    log(f"using {display_path(drop_in)} for slot {SLOT_INDEX} ({name})")
                    part_path = copy_drop_in_to_part(drop_in, dest, kind, url)
                    sources[name] = "drop-in:" + os.path.basename(drop_in)
                elif offline:
                    raise ProvisionError(f"{rel} is missing and --offline was given", needed=[(name, url)])
                else:
                    budgets.setdefault(name, time.monotonic() + deadline_s)
                    part_path = fetch_to_part(url, dest, budget_left(budgets[name]), url_policy=require_approved_url)
                    checked_validate(kind, part_path, name)
                    sources[name] = url
                os.replace(part_path, dest)
            build_slot_params(staging_root, entry, model_name, icon_name)
            params_path = os.path.join(staged_slot, "params.json")
            validate("json", params_path)
            with open(params_path, "r", encoding="utf-8") as handle:
                if json.load(handle).get("sampleId") != SAMPLE_ID:
                    raise ProvisionError("generated params.json does not carry the sampleId")
            shutil.rmtree(slot_dir, ignore_errors=True)
            os.replace(staged_slot, slot_dir)
            shutil.rmtree(staging_root, ignore_errors=True)
            record(assets, f"model_dir/{SLOT_INDEX}/{model_name}", sources[model_name])
            record(assets, f"model_dir/{SLOT_INDEX}/{icon_name}", sources[icon_name])
            record(assets, f"model_dir/{SLOT_INDEX}/params.json", "generated")
            log(f"ok slot {SLOT_INDEX} ({SAMPLE_ID}: {model_name}, {icon_name}, params.json)")
            return True
        except (DropInError, UrlRefused):
            shutil.rmtree(staging_root, ignore_errors=True)
            raise  # deterministic: a repeat attempt would fail the same way
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < ATTEMPTS:
                log(f"repairing slot {SLOT_INDEX} (one retry after: {last_error})")
                shutil.rmtree(staged_slot, ignore_errors=True)
                os.makedirs(staged_slot)
    shutil.rmtree(staging_root, ignore_errors=True)
    raise ProvisionError(
        f"could not provision slot {SLOT_INDEX} ({SAMPLE_ID}) ({last_error})",
        needed=[(model_name, entry["modelUrl"]), (icon_name, entry["icon"])],
    )


# ---------------------------------------------------------------- main

def format_problems(problems, needed):
    lines = list(problems)
    if needed:
        names = "; ".join(f"{name} (from {url})" for name, url in needed)
        lines.append(
            f"Download these file(s) by an approved route and place them in {DROP_IN_DIR}/ : {names}"
        )
        lines.append("Then rerun easy/setup.sh.")
    return "\n".join(lines)


def run(offline):
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(DROP_IN_DIR, exist_ok=True)
    os.chdir(DATA_DIR)  # server-side helpers write relative paths; keep them inside the data dir
    deadline_s = download_deadline_s()
    assets = load_manifest()
    changed = False
    problems = []
    needed = []

    def step(function, *args):
        nonlocal changed
        try:
            changed = function(*args) or changed
        except ProvisionError as exc:
            problems.append(str(exc))
            for pair in exc.needed:
                if pair not in needed:
                    needed.append(pair)

    try:
        for url in CATALOG_URLS:
            step(ensure_single, os.path.basename(url), url, "json", assets, deadline_s, offline)
        step(ensure_single, "pretrain/hubert_base.pt", HUBERT_URL, "torch", assets, deadline_s, offline)
        step(ensure_single, "pretrain/rmvpe.onnx", RMVPE_URL, "onnx", assets, deadline_s, offline)
        step(ensure_slot0, assets, deadline_s, offline)
    finally:
        save_manifest(assets)
    if problems:
        raise ProvisionError(format_problems(problems, needed))
    return EXIT_CHANGED if changed else EXIT_OK


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--offline", action="store_true", help="verify only; never use the network")
    args = parser.parse_args(argv)
    try:
        code = run(args.offline)
    except ProvisionError as exc:
        print(f"[provision] ERROR: {exc}", file=sys.stderr, flush=True)
        return EXIT_FAIL
    log("all assets verified" if code == EXIT_OK else "assets provisioned or repaired")
    return code


if __name__ == "__main__":
    sys.exit(main())
