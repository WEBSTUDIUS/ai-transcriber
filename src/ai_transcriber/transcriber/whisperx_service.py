from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

import whisperx

from ai_transcriber.config import (
    DEFAULT_COMPUTE_TYPE,
    DEFAULT_DEVICE,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_TORCH_DEVICE,
    HF_TOKEN,
)
from ai_transcriber.transcriber.diarizer import Diarizer
from ai_transcriber.transcriber.models import Transcript, TranscriptSegment
from ai_transcriber.utils.runtime import cleanup_memory, use_low_memory_mode


_whisperx_model_cache: dict[tuple, Any] = {}
_align_model_cache: dict[tuple, tuple[Any, Any]] = {}

MAX_CACHED_WHISPERX_MODELS = 2
MAX_CACHED_ALIGN_MODELS = 3

T = TypeVar("T")


def _evict_oldest(cache: dict, max_size: int) -> None:
    while len(cache) >= max_size:
        cache.pop(next(iter(cache)))


def clear_whisperx_caches() -> None:
    """Evict cached WhisperX ASR/alignment models."""
    _whisperx_model_cache.clear()
    _align_model_cache.clear()


class WhisperXTranscriber:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        asr_device: str = DEFAULT_DEVICE,
        torch_device: str = DEFAULT_TORCH_DEVICE,
        compute_type: str = DEFAULT_COMPUTE_TYPE,
        language: str | None = DEFAULT_LANGUAGE,
        hf_token: str | None = None,
        enable_diarization: bool = True,
        log: Callable[[str], None] = print,
    ) -> None:
        self._model_name = model_name
        self._asr_device = asr_device
        self._torch_device = torch_device
        self._compute_type = compute_type
        self._language = language
        self._enable_diarization = enable_diarization
        self._hf_token = hf_token or HF_TOKEN
        self._log = log
        self._release_between_stages = torch_device == "mps" or use_low_memory_mode()
        self._model = self._load_asr_model()

    def _load_asr_model(self):
        cache_key = (self._model_name, self._asr_device, self._compute_type, self._language)
        if not self._release_between_stages and cache_key in _whisperx_model_cache:
            self._log(f"Using cached WhisperX model: {self._model_name}")
            return _whisperx_model_cache[cache_key]

        self._log(
            f"Loading WhisperX model: {self._model_name} "
            f"on {self._asr_device} ({self._compute_type})"
        )
        model = whisperx.load_model(
            self._model_name,
            device=self._asr_device,
            compute_type=self._compute_type,
            language=self._language,
        )
        if not self._release_between_stages:
            _evict_oldest(_whisperx_model_cache, MAX_CACHED_WHISPERX_MODELS)
            _whisperx_model_cache[cache_key] = model
        return model

    def _run_torch_stage(self, name: str, run: Callable[[str], T]) -> T:
        try:
            return run(self._torch_device)
        except RuntimeError as exc:
            if self._torch_device != "mps" or "mps backend out of memory" not in str(exc).lower():
                raise

        # The failed stage's traceback can hold GPU tensors. Retry after
        # leaving the exception handler so those references can be collected.
        cleanup_memory()
        self._torch_device = "cpu"
        self._log(f"MPS ran out of memory during {name}. Retrying on CPU.")
        return run(self._torch_device)

    def _align(self, result: dict, audio, device: str) -> dict:
        language = result["language"]
        cache_key = (language, device)
        cached = None if self._release_between_stages else _align_model_cache.get(cache_key)
        if cached is None:
            self._log(f"Loading alignment model: {language} on {device}")
            cached = whisperx.load_align_model(language_code=language, device=device)
            if not self._release_between_stages:
                _evict_oldest(_align_model_cache, MAX_CACHED_ALIGN_MODELS)
                _align_model_cache[cache_key] = cached
        model, metadata = cached
        return whisperx.align(result["segments"], model, metadata, audio, device)

    def _diarize(self, audio, device: str):
        self._log(f"Running diarization on {device}...")
        return Diarizer(device=device, token=self._hf_token).diarize(audio)

    def transcribe(self, audio_file: str) -> Transcript:
        try:
            audio = whisperx.load_audio(audio_file)
            if self._model is None:
                self._model = self._load_asr_model()
            result = self._model.transcribe(audio)
        finally:
            if self._release_between_stages:
                self._model = None
                cleanup_memory()

        language = result["language"]
        try:
            aligned = self._run_torch_stage(
                "alignment", lambda device: self._align(result, audio, device),
            )
        finally:
            if self._release_between_stages:
                cleanup_memory()

        if self._hf_token and self._enable_diarization:
            try:
                speakers = self._run_torch_stage(
                    "diarization", lambda device: self._diarize(audio, device),
                )
            finally:
                cleanup_memory()
            aligned = whisperx.assign_word_speakers(speakers, aligned)

        return Transcript(
            language=language,
            duration=len(audio) / 16000,
            segments=[
                TranscriptSegment(
                    start=segment["start"],
                    end=segment["end"],
                    text=segment["text"].strip(),
                    speaker=segment.get("speaker"),
                    words=segment.get("words", []),
                )
                for segment in aligned.get("segments", [])
            ],
        )
