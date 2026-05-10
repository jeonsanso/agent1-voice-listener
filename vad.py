"""Silero VAD wrapper."""
import torch

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # 32ms @ 16kHz


class VAD:
    def __init__(self) -> None:
        self._model, _ = torch.hub.load(
            "snakers4/silero-vad", "silero_vad", force_reload=False
        )
        self._model.eval()

    def is_speech(self, chunk: list[float]) -> float:
        t = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0)
        return self._model(t, SAMPLE_RATE).item()
