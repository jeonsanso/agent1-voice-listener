"""Voice listener: mic capture → Silero VAD → faster-whisper → trigger word → agent POST."""
import os
import struct
import time
from collections import deque

import httpx
import sounddevice as sd
from dotenv import load_dotenv

from vad import VAD, FRAME_SAMPLES, SAMPLE_RATE
from transcriber import Transcriber

load_dotenv()

MIC_DEVICE = os.getenv("MIC_DEVICE") or None
TRIGGER_WORD = os.getenv("TRIGGER_WORD", "야")
AGENT_URL = os.getenv("AGENT_URL", "http://localhost:8766/voice_input")
MODEL_SIZE = os.getenv("MODEL_SIZE", "medium")
SILENCE_MS = int(os.getenv("SILENCE_MS", "600"))
SILENCE_FRAMES = max(1, SILENCE_MS * SAMPLE_RATE // (FRAME_SAMPLES * 1000))

buf: deque[float] = deque()
speech: list[float] = []
silence_count = 0
in_speech = False
active_until = 0.0


def audio_callback(indata, frames, time_info, status) -> None:
    if status:
        print(f"[mic] {status}")
    pcm = indata[:, 0].tobytes()
    n = len(pcm) // 2
    floats = [s / 32768.0 for s in struct.unpack_from(f"<{n}h", pcm)]
    buf.extend(floats)


def process_loop(vad: VAD, transcriber: Transcriber) -> None:
    global silence_count, in_speech, active_until

    while len(buf) >= FRAME_SAMPLES:
        chunk = [buf.popleft() for _ in range(FRAME_SAMPLES)]
        prob = vad.is_speech(chunk)

        if prob > 0.5:
            if not in_speech:
                in_speech = True
                silence_count = 0
                print("[vad] speech start")
            speech.extend(chunk)
            silence_count = 0
        elif in_speech:
            silence_count += 1
            speech.extend(chunk)
            if silence_count >= SILENCE_FRAMES:
                in_speech = False
                captured = list(speech)
                speech.clear()
                silence_count = 0
                print(f"[vad] speech end ({len(captured) / SAMPLE_RATE:.1f}s)")
                text = transcriber.transcribe(captured)
                if text:
                    print(f"[stt] {text!r}")
                    on_transcript(text)


def on_transcript(text: str) -> None:
    global active_until

    now = time.monotonic()
    triggered = TRIGGER_WORD in text
    in_session = now < active_until

    if not triggered and not in_session:
        return

    if triggered:
        idx = text.index(TRIGGER_WORD)
        query = text[idx + len(TRIGGER_WORD):].strip()
        active_until = now + 30.0
    else:
        query = text

    if not query:
        return

    print(f"[trigger] → {query!r}")
    try:
        httpx.post(AGENT_URL, json={"text": query}, timeout=5)
    except Exception as e:
        print(f"[trigger] POST failed: {e}")


def main() -> None:
    print(f"[voice-listener] model={MODEL_SIZE}  device={MIC_DEVICE or 'default'}  trigger={TRIGGER_WORD!r}")
    print("[voice-listener] loading VAD...")
    vad = VAD()
    print("[voice-listener] loading Whisper...")
    transcriber = Transcriber(MODEL_SIZE)
    print("[voice-listener] ready. listening...")

    with sd.InputStream(
        device=MIC_DEVICE,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=FRAME_SAMPLES,
        callback=audio_callback,
    ):
        while True:
            process_loop(vad, transcriber)
            time.sleep(0.01)


if __name__ == "__main__":
    main()
