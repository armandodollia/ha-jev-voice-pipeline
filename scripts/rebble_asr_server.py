"""Rebble-ASR-compatible dictation server for the Pebble app, backed by home Whisper.

The Pebble app's "Rebble (with Local Fallback)" speech mode POSTs the watch's Speex frames to
https://<voice.languages[].endpoint host>/NmspServlet/. This server:
  * GET  /boot/...           -> Rebble-style boot config whose voice.languages point back here
                                (needs ?access_token=<token> or Bearer <token>; token in secrets/token.txt)
  * POST /NmspServlet/       -> decodes the Speex frames (FFmpeg's native decoder via PyAV) to 16 kHz PCM,
                                transcribes with Wyoming Whisper (127.0.0.1:10300, biased to HA entity names)
                                and answers in the Nuance/Rebble multipart format
  * GET  /health             -> "ok"
  * everything else          -> 404 (locker / users/me stay unavailable on purpose)

Published tailnet-only via tsdproxy or `tailscale serve --https=8447`.
Configure via REBBLE_ASR_PUBLIC_BASE, REBBLE_ASR_PORT, REBBLE_ASR_WHISPER_HOST, REBBLE_ASR_WHISPER_PORT.
"""
import asyncio
import json
import logging
import logging.handlers
import os
import time
import wave
from pathlib import Path

import av
import numpy as np
from aiohttp import web
from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient

BASE = Path(__file__).resolve().parent
LISTEN_HOST = os.environ.get("REBBLE_ASR_HOST", "0.0.0.0")
LISTEN_PORT = int(os.environ.get("REBBLE_ASR_PORT", "10330"))
PUBLIC_BASE = os.environ.get("REBBLE_ASR_PUBLIC_BASE", "https://llm-api.your-tailnet.ts.net:8447").rstrip("/")
WHISPER = (os.environ.get("REBBLE_ASR_WHISPER_HOST", "127.0.0.1"), int(os.environ.get("REBBLE_ASR_WHISPER_PORT", "10300")))
STT_RATE = 16000
WHISPER_TIMEOUT = 8.0          # app budget is 14 s total; leave room for its local fallback
KEEP_CLIPS = 30                # last N decoded clips kept as wav in clips/ for debugging
LANGUAGES = [("en_US", "eng-USA"), ("el_GR", "ell-GRC"), ("sq_AL", "sqi-ALB")]
RESP_BOUNDARY = "Nuance_NMSP_rebble_home_asr"

TOKEN_FILE = Path(os.environ.get("REBBLE_ASR_TOKEN_FILE") or (BASE / "secrets" / "token.txt"))
CLIPS = BASE / "clips"
LOG_DIR = BASE / "logs"

log = logging.getLogger("rebble-asr")


def _load_token() -> str:
    env_tok = os.environ.get("REBBLE_ASR_TOKEN", "").strip()
    if env_tok:
        return env_tok
    return TOKEN_FILE.read_text(encoding="ascii").strip()


def boot_config() -> dict:
    # Required fields must exist and parse as URLs. Locker/users endpoints point here and 404 on purpose.
    return {
        "config": {
            "locker": {
                "add_endpoint": f"{PUBLIC_BASE}/locker/v1/locker/$$app_uuid$$",
                "get_endpoint": f"{PUBLIC_BASE}/locker/v1/locker",
                "remove_endpoint": f"{PUBLIC_BASE}/locker/v1/locker/$$app_uuid$$",
            },
            "webviews": {
                "appstore/watchapps": "https://apps.rebble.io/en_US/watchapps?native=true",
                "appstore/watchfaces": "https://apps.rebble.io/en_US/watchfaces?native=true",
                "appstore/application": "https://apps.rebble.io/en_US/application/$$id$$?native=true",
            },
            "notifications": {"ios_app_icons": f"{PUBLIC_BASE}/icons/$$bundle_id$$/$$size$$.png"},
            "links": {
                "authentication/me": f"{PUBLIC_BASE}/auth/me",
                "users/me": f"{PUBLIC_BASE}/users/me",
            },
            "cohorts": {"endpoint": f"{PUBLIC_BASE}/cohorts"},
            "voice": {
                "first_party_uuids": [],
                "languages": [
                    {"endpoint": PUBLIC_BASE, "four_char_locale": four, "six_char_locale": six}
                    for four, six in LANGUAGES
                ],
            },
        }
    }


def _authorized(request: web.Request) -> bool:
    token = _load_token()
    if request.query.get("access_token") == token:
        return True
    return request.headers.get("Authorization", "") == f"Bearer {token}"


async def handle_boot(request: web.Request) -> web.Response:
    if not _authorized(request):
        log.warning("boot config: unauthorized from %s", request.remote)
        return web.Response(status=401, text="unauthorized")
    log.info("boot config served: %s", request.path)
    return web.json_response(boot_config())


def decode_speex(frames: list[bytes], rate: int) -> bytes:
    cc = av.CodecContext.create("speex", "r")
    cc.sample_rate = rate
    cc.layout = "mono"
    chunks = []
    for b in frames:
        try:
            for f in cc.decode(av.Packet(b)):
                chunks.append(f.to_ndarray().reshape(-1))
        except av.error.FFmpegError as e:
            log.warning("speex frame decode error (%d bytes): %s", len(b), e)
    for f in cc.decode(None):
        chunks.append(f.to_ndarray().reshape(-1))
    if not chunks:
        return b""
    pcm = np.concatenate(chunks)
    if rate != STT_RATE:
        idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * STT_RATE / rate))
        pcm = np.interp(idx, np.arange(len(pcm)), pcm)
    return (np.clip(pcm, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def normalize(pcm: bytes, click_s: float = 0.3, target: float = 0.7, max_gain: float = 30.0) -> tuple[bytes, float]:
    """Fade out the ~0.2 s start click from the watch mic and normalize peak level."""
    a = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
    n = min(len(a), int(click_s * STT_RATE))
    a[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32) ** 2
    body = np.abs(a[n:]) if len(a) > n else np.abs(a)
    ref = float(np.percentile(body, 99.9)) if body.size else 0.0
    gain = min(max_gain, target / ref) if ref > 0 else 1.0
    return (np.clip(a * gain, -1.0, 1.0) * 32767).astype("<i2").tobytes(), gain


async def whisper(pcm: bytes, language: str | None) -> str:
    async with AsyncTcpClient(*WHISPER) as client:
        await client.write_event(Transcribe(language=language).event())
        await client.write_event(AudioStart(rate=STT_RATE, width=2, channels=1).event())
        for i in range(0, len(pcm), 4096):
            await client.write_event(AudioChunk(rate=STT_RATE, width=2, channels=1, audio=pcm[i:i + 4096]).event())
        await client.write_event(AudioStop().event())
        while True:
            event = await client.read_event()
            if event is None:
                raise ConnectionError("Whisper closed the connection")
            if Transcript.is_type(event.type):
                return Transcript.from_event(event).text.strip()


def save_clip(pcm: bytes, stamp: str) -> None:
    CLIPS.mkdir(exist_ok=True)
    with wave.open(str(CLIPS / f"{stamp}.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(STT_RATE)
        w.writeframes(pcm)
    for old in sorted(CLIPS.glob("*.wav"))[:-KEEP_CLIPS]:
        old.unlink(missing_ok=True)


def multipart_response(name: str, payload: dict | None) -> web.Response:
    body = (f"--{RESP_BOUNDARY}\r\n"
            f"Content-Disposition: form-data; name=\"{name}\"\r\n"
            "Content-Type: application/JSON; charset=utf-8\r\n\r\n"
            f"{json.dumps(payload or {})}\r\n"
            f"--{RESP_BOUNDARY}--\r\n").encode("utf-8")
    return web.Response(body=body, headers={"Content-Type": f"multipart/form-data; boundary={RESP_BOUNDARY}"})


async def handle_asr(request: web.Request) -> web.Response:
    t0 = time.monotonic()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    meta, frames = {}, []
    reader = await request.multipart()
    async for part in reader:
        data = await part.read()
        if part.name == "MetaData":
            try:
                meta = json.loads(data.decode("utf-8"))
            except ValueError:
                log.warning("bad MetaData: %r", data[:200])
        elif part.name == "audio":
            frames.append(bytes(data))
    rate = int(meta.get("sample_rate") or STT_RATE)
    lang_tag = str(meta.get("lang") or "")
    language = None if lang_tag.lower() in ("", "auto") else lang_tag.replace("-", "_").split("_")[0].lower()
    pcm = await asyncio.to_thread(decode_speex, frames, rate)
    secs = len(pcm) / 2 / STT_RATE
    if not pcm:
        log.warning("asr %s: no audio (%d frames, meta=%s)", stamp, len(frames), meta)
        return multipart_response("QueryRetry", {"Cause": 1, "Name": "AUDIO_INFO", "Prompt": "Sorry, I didn't catch that."})
    await asyncio.to_thread(save_clip, pcm, stamp)
    pcm, gain = normalize(pcm)
    try:
        text = await asyncio.wait_for(whisper(pcm, language), WHISPER_TIMEOUT)
    except (asyncio.TimeoutError, OSError, ConnectionError) as e:
        log.error("asr %s: whisper failed after %.1fs (%s: %s); app falls back to local",
                  stamp, time.monotonic() - t0, type(e).__name__, e)
        return web.Response(status=503, text="whisper unavailable")
    words = text.split()
    log.info("asr %s: %d frames %.1fs audio gain %.1fx lang=%s -> %r (%.2fs)",
             stamp, len(frames), secs, gain, lang_tag or "auto", text, time.monotonic() - t0)
    if not words:
        return multipart_response("QueryRetry", {"Cause": 1, "Name": "AUDIO_INFO", "Prompt": "Sorry, I didn't catch that."})
    return multipart_response("QueryResult", {
        "words": [[{"word": w, "confidence": "0.9"} for w in words]],
        "cadence_regulatable_result": "completeRecognition",
        "NMAS_PRFX_SESSION_ID": stamp,
        "NMAS_PRFX_TRANSACTION_ID": 1,
        "status_code": 0,
        "result_type": "NMDP_ASR_CMD",
        "result_format": "rec_text_results",
    })


async def handle_health(_request: web.Request) -> web.Response:
    return web.Response(text="ok")


@web.middleware
async def access_log(request: web.Request, handler):
    try:
        resp = await handler(request)
    except web.HTTPException as e:
        if e.status == 404:
            log.info("404 %s %s", request.method, request.path)
        raise
    return resp


def main() -> None:
    CLIPS.mkdir(exist_ok=True)
    LOG_DIR.mkdir(exist_ok=True)
    log.setLevel(logging.INFO)
    h = logging.handlers.RotatingFileHandler(
        LOG_DIR / "rebble-asr.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    _load_token()
    app = web.Application(middlewares=[access_log], client_max_size=8 * 1024 * 1024)
    app.router.add_get("/health", handle_health)
    app.router.add_get(r"/boot{tail:.*}", handle_boot)
    app.router.add_post("/NmspServlet/", handle_asr)
    app.router.add_post("/NmspServlet", handle_asr)
    log.info("starting on http://%s:%d (public %s), pid %d", LISTEN_HOST, LISTEN_PORT, PUBLIC_BASE, os.getpid())
    web.run_app(app, host=LISTEN_HOST, port=LISTEN_PORT, access_log=None, print=None)


if __name__ == "__main__":
    main()
