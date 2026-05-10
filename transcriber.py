"""faster-whisper transcription wrapper."""
import numpy as np
from faster_whisper import WhisperModel


class Transcriber:
    def __init__(self, model_size: str = "medium") -> None:
        self._model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, samples: list[float]) -> str:
        audio = np.array(samples, dtype=np.float32)
        segments, _ = self._model.transcribe(audio, language="ko", beam_size=5)
        return "".join(s.text for s in segments).strip()
