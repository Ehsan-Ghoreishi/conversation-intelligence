"""Offline diarization with sherpa-onnx.

pyannote segmentation 3.0 finds speech and speaker changes, a speaker embedding
model describes each stretch, and clustering groups the stretches by speaker.
All models run on ONNX Runtime and can be downloaded without an access token.
"""

import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx
from huggingface_hub import hf_hub_download

from meeting_intel.schemas import Diarization, Turn

SEGMENTATION_REPO = "csukuangfj/sherpa-onnx-pyannote-segmentation-3-0"
EMBEDDING_REPO = "csukuangfj/speaker-embedding-models"
EMBEDDING_MODELS = {
    "titanet-small": "nemo_en_titanet_small.onnx",
    "resnet34": "wespeaker_en_voxceleb_resnet34_LM.onnx",
    "campplus": "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
}


# Chosen on the development meetings; see evaluation/diarization_benchmark.py.
DEFAULT_EMBEDDING = "campplus"
DEFAULT_THRESHOLD = 1.0


class SherpaDiarizer:
    def __init__(
        self,
        embedding: str = DEFAULT_EMBEDDING,
        threshold: float = DEFAULT_THRESHOLD,
        num_speakers: int | None = None,
        threads: int = 4,
    ) -> None:
        clusters = (
            f"speakers{num_speakers}" if num_speakers else f"threshold{threshold}"
        )
        self.name = f"{embedding}.{clusters}"
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                    model=hf_hub_download(SEGMENTATION_REPO, "model.onnx")
                ),
                num_threads=threads,
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=hf_hub_download(EMBEDDING_REPO, EMBEDDING_MODELS[embedding]),
                num_threads=threads,
            ),
            # num_clusters=-1 lets the distance threshold decide the speaker count.
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=num_speakers or -1, threshold=threshold
            ),
        )
        self._model = sherpa_onnx.OfflineSpeakerDiarization(config)

    def diarize(self, audio_path: Path, meeting_id: str) -> Diarization:
        with wave.open(str(audio_path)) as audio:
            if (audio.getframerate(), audio.getnchannels()) != (
                self._model.sample_rate,
                1,
            ):
                raise ValueError(
                    f"{audio_path} must be mono {self._model.sample_rate} Hz"
                )
            frames = audio.readframes(audio.getnframes())
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768

        started = time.perf_counter()
        segments = self._model.process(samples).sort_by_start_time()
        elapsed = time.perf_counter() - started
        return Diarization(
            meeting_id=meeting_id,
            model=self.name,
            turns=[
                Turn(start=s.start, end=s.end, speaker=str(s.speaker)) for s in segments
            ],
            audio_seconds=len(samples) / self._model.sample_rate,
            processing_seconds=elapsed,
        )
