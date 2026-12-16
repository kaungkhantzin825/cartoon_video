"""Multi-track audio synthesis and FFmpeg loudness normalization."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np

import config


class AudioMixer:
    """Mix generated or supplied voiceover, SFX, and BGM into a normalized WAV."""

    def __init__(
        self,
        storyboard: dict[str, Any],
        duration: float,
        sample_rate: int = config.AUDIO_SAMPLE_RATE,
        channels: int = config.AUDIO_CHANNELS,
    ) -> None:
        self.storyboard = storyboard
        self.duration = float(duration)
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.audio_config = storyboard.get("audio", {}) or {}
        self.cache_dir = config.CACHE_DIR / "audio"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    def _hash_payload(self, payload: Any) -> str:
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha1(encoded).hexdigest()[:12]

    def _resolve_source(self, cue: dict[str, Any]) -> Path | None:
        source = cue.get("source")
        if not source:
            return None
        path = Path(str(source))
        if not path.is_absolute():
            path = config.PROJECT_ROOT / path
        return path if path.is_file() else None

    def _write_wav(self, path: Path, samples: np.ndarray) -> None:
        if samples.ndim == 1:
            samples = np.column_stack([samples, samples])
        if samples.shape[1] == 1 and self.channels == 2:
            samples = np.column_stack([samples[:, 0], samples[:, 0]])
        samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
        samples = np.clip(samples, -1.0, 1.0)
        pcm = (samples * 32767.0).astype(np.int16)
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(pcm.shape[1])
            handle.setsampwidth(2)
            handle.setframerate(self.sample_rate)
            handle.writeframes(pcm.tobytes())

    def _fade_edges(self, samples: np.ndarray, fade_seconds: float = 0.012) -> np.ndarray:
        fade = min(int(self.sample_rate * fade_seconds), samples.shape[0] // 2)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            samples[:fade] *= ramp[:, None] if samples.ndim == 2 else ramp
            samples[-fade:] *= ramp[::-1, None] if samples.ndim == 2 else ramp[::-1]
        return samples

    def _normalize(self, samples: np.ndarray, peak: float) -> np.ndarray:
        maximum = float(np.max(np.abs(samples))) if samples.size else 0.0
        if maximum > 1e-8:
            samples = samples / maximum * peak
        return self._fade_edges(samples.astype(np.float32))

    def _synth_voice(self, text: str, duration: float, seed: int) -> np.ndarray:
        count = max(1, int(round(duration * self.sample_rate)))
        time = np.arange(count, dtype=np.float32) / self.sample_rate
        rng = np.random.default_rng(seed)
        envelope = np.zeros(count, dtype=np.float32)
        syllable_starts: list[int] = []
        position = 0
        while position < count:
            syllable_duration = rng.uniform(0.095, 0.185)
            gap_duration = rng.uniform(0.015, 0.045)
            syllable_samples = max(1, int(syllable_duration * self.sample_rate))
            gap_samples = max(1, int(gap_duration * self.sample_rate))
            end = min(count, position + syllable_samples)
            local = np.clip(np.sin(np.linspace(0.0, math.pi, end - position, dtype=np.float32)), 0.0, 1.0) ** 1.35
            envelope[position:end] = np.maximum(envelope[position:end], local)
            syllable_starts.append(position)
            position = end + gap_samples

        base_pitch = 126.0 + 9.0 * np.sin(2.0 * math.pi * 0.21 * time)
        base_pitch += 13.0 * np.sin(2.0 * math.pi * 0.57 * time + 1.3)
        for index, start in enumerate(syllable_starts):
            local_pitch = rng.uniform(-12.0, 16.0)
            if index % 3 == 0:
                local_pitch += 8.0
            base_pitch[start:] += local_pitch * np.exp(-(time[start:] - time[start]) * 2.5)
        phase = 2.0 * math.pi * np.cumsum(base_pitch, dtype=np.float64) / self.sample_rate
        voice = np.zeros(count, dtype=np.float32)
        for harmonic in range(1, 15):
            frequency = float(harmonic) * 132.0
            formant_weight = (
                0.55
                + 1.55 * math.exp(-((frequency - 680.0) / 260.0) ** 2)
                + 1.20 * math.exp(-((frequency - 1380.0) / 320.0) ** 2)
                + 0.55 * math.exp(-((frequency - 2600.0) / 500.0) ** 2)
            )
            voice += (formant_weight / (harmonic ** 0.82)) * np.sin(
                harmonic * phase
            ).astype(np.float32)

        breath = rng.normal(0.0, 1.0, count).astype(np.float32)
        kernel = np.ones(48, dtype=np.float32) / 48.0
        breath = np.convolve(breath, kernel, mode="same")
        consonant = np.zeros(count, dtype=np.float32)
        for start in syllable_starts:
            burst_end = min(count, start + int(0.035 * self.sample_rate))
            if burst_end > start:
                consonant[start:burst_end] += rng.normal(0.0, 0.7, burst_end - start).astype(np.float32)
        signal = (voice * 0.34 + breath * 0.55 + consonant * 0.18) * envelope
        delay = int(0.085 * self.sample_rate)
        if delay < count:
            signal[delay:] += signal[:-delay] * 0.13
        signal = self._normalize(signal, 0.24)
        left = signal
        right = np.roll(signal, 5) * 0.97
        return np.column_stack([left, right])

    def _synth_sfx(self, sound_type: str, duration: float, seed: int) -> np.ndarray:
        sound_type = sound_type.lower()
        count = max(1, int(round(duration * self.sample_rate)))
        time = np.arange(count, dtype=np.float32) / self.sample_rate
        rng = np.random.default_rng(seed)
        if sound_type == "whoosh":
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            alpha = np.concatenate(
                [
                    np.linspace(0.012, 0.38, count // 2, dtype=np.float32),
                    np.linspace(0.38, 0.020, count - count // 2, dtype=np.float32),
                ]
            )
            filtered = np.zeros(count, dtype=np.float32)
            previous = 0.0
            for index in range(count):
                previous += float(alpha[index]) * (float(noise[index]) - previous)
                filtered[index] = previous
            envelope = np.clip(np.sin(np.linspace(0.0, math.pi, count, dtype=np.float32)), 0.0, 1.0) ** 1.6
            signal = filtered * envelope
            pan = np.linspace(0.25, 0.90, count, dtype=np.float32)
            stereo = np.column_stack([signal * pan, signal * (1.0 - pan)])
            return self._normalize(stereo, 0.34)

        if sound_type == "impact":
            sweep = np.linspace(128.0, 42.0, count, dtype=np.float32)
            phase = 2.0 * math.pi * np.cumsum(sweep, dtype=np.float64) / self.sample_rate
            low = np.sin(phase).astype(np.float32) * np.exp(-time * 7.0)
            burst = rng.normal(0.0, 1.0, count).astype(np.float32) * np.exp(-time * 24.0)
            signal = low * 0.85 + burst * 0.25
            return self._normalize(np.column_stack([signal, signal * 0.96]), 0.36)

        if sound_type == "drum":
            signal = np.zeros(count, dtype=np.float32)
            beat_gap = max(0.18, min(0.45, duration / 4.0))
            for beat in range(5):
                start = int((0.02 + beat * beat_gap) * self.sample_rate)
                if start >= count:
                    break
                local_count = min(count - start, int(0.30 * self.sample_rate))
                local = np.arange(local_count, dtype=np.float32) / self.sample_rate
                tone = np.sin(2.0 * math.pi * 72.0 * local).astype(np.float32) * np.exp(-local * 13.0)
                tone += 0.35 * np.sin(2.0 * math.pi * 108.0 * local).astype(np.float32) * np.exp(-local * 20.0)
                tone += 0.15 * rng.normal(0.0, 1.0, local_count).astype(np.float32) * np.exp(-local * 45.0)
                signal[start : start + local_count] += tone
            return self._normalize(np.column_stack([signal, signal * 0.97]), 0.30)

        if sound_type == "grumble":
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            kernel = np.ones(180, dtype=np.float32) / 180.0
            low = np.convolve(noise, kernel, mode="same")
            modulation = 0.55 + 0.45 * np.sin(2.0 * math.pi * 3.2 * time + 0.4) ** 2
            signal = low * modulation
            return self._normalize(np.column_stack([signal, np.roll(signal, 9) * 0.94]), 0.24)

        if sound_type == "roll":
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            kernel = np.ones(320, dtype=np.float32) / 320.0
            low = np.convolve(noise, kernel, mode="same")
            modulation = 0.55 + 0.45 * np.sin(2.0 * math.pi * 1.4 * time + 0.8) ** 2
            rumble = np.sin(2.0 * math.pi * 46.0 * time).astype(np.float32)
            signal = low * modulation * 0.70 + rumble * 0.35
            return self._normalize(np.column_stack([signal, np.roll(signal, 17) * 0.95]), 0.30)

        if sound_type == "fire":
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            kernel = np.ones(45, dtype=np.float32) / 45.0
            base = np.convolve(noise, kernel, mode="same")
            signal = base * 0.55
            for _ in range(max(3, int(duration * 9))):
                pop_start = int(rng.uniform(0.0, max(0.01, duration - 0.05)) * self.sample_rate)
                pop_count = min(count - pop_start, int(rng.uniform(0.015, 0.050) * self.sample_rate))
                if pop_count <= 0:
                    continue
                local = np.arange(pop_count, dtype=np.float32) / self.sample_rate
                signal[pop_start : pop_start + pop_count] += (
                    rng.normal(0.0, 1.0, pop_count).astype(np.float32) * np.exp(-local * 55.0)
                )
            return self._normalize(np.column_stack([signal, np.roll(signal, 11) * 0.92]), 0.24)

        if sound_type == "coin":
            signal = np.zeros(count, dtype=np.float32)
            for index in range(4):
                start = int((0.015 + index * 0.075 + rng.uniform(0.0, 0.025)) * self.sample_rate)
                if start >= count:
                    break
                local_count = min(count - start, int(0.28 * self.sample_rate))
                local = np.arange(local_count, dtype=np.float32) / self.sample_rate
                frequency = 1850.0 + index * 280.0
                tone = np.sin(2.0 * math.pi * frequency * local).astype(np.float32)
                tone += 0.35 * np.sin(2.0 * math.pi * frequency * 1.51 * local).astype(np.float32)
                signal[start : start + local_count] += tone * np.exp(-local * 18.0)
            return self._normalize(np.column_stack([signal, np.roll(signal, 5) * 0.96]), 0.22)

        if sound_type == "creak":
            sweep = 170.0 + 38.0 * np.sin(2.0 * math.pi * 1.2 * time)
            phase = 2.0 * math.pi * np.cumsum(sweep, dtype=np.float64) / self.sample_rate
            tone = np.sin(phase).astype(np.float32) * (0.55 + 0.45 * np.sin(2.0 * math.pi * 4.2 * time) ** 2)
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            kernel = np.ones(60, dtype=np.float32) / 60.0
            texture = np.convolve(noise, kernel, mode="same") * 0.22
            signal = (tone * 0.55 + texture) * np.clip(time / max(0.05, duration * 0.25), 0.0, 1.0)
            return self._normalize(np.column_stack([signal, np.roll(signal, 7) * 0.94]), 0.22)

        if sound_type == "hiss":
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            kernel = np.ones(18, dtype=np.float32) / 18.0
            low = np.convolve(noise, kernel, mode="same")
            high = noise - low
            envelope = np.clip(time / max(0.05, duration), 0.0, 1.0) ** 1.6
            signal = high * envelope
            return self._normalize(np.column_stack([signal, np.roll(signal, 3) * 0.96]), 0.20)

        if sound_type == "rain":
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            kernel = np.ones(6, dtype=np.float32) / 6.0
            hiss = noise - np.convolve(noise, kernel, mode="same")
            signal = hiss * 0.35
            for _ in range(int(duration * 40)):
                start = int(rng.uniform(0.0, max(0.01, duration - 0.02)) * self.sample_rate)
                drop = min(count - start, int(0.012 * self.sample_rate))
                if drop <= 0:
                    continue
                local = np.arange(drop, dtype=np.float32) / self.sample_rate
                signal[start : start + drop] += (
                    np.sin(2.0 * math.pi * rng.uniform(1800.0, 4200.0) * local).astype(np.float32)
                    * np.exp(-local * 380.0) * rng.uniform(0.2, 0.7)
                )
            fade = np.clip(time / 0.4, 0.0, 1.0) * np.clip((duration - time) / 0.4, 0.0, 1.0)
            signal *= fade
            return self._normalize(np.column_stack([signal, np.roll(signal, 23) * 0.95]), 0.26)

        if sound_type == "splash":
            signal = np.zeros(count, dtype=np.float32)
            for index in range(3):
                start = int((0.02 + index * max(0.12, duration / 3.5)) * self.sample_rate)
                if start >= count:
                    break
                local_count = min(count - start, int(0.25 * self.sample_rate))
                local = np.arange(local_count, dtype=np.float32) / self.sample_rate
                burst = rng.normal(0.0, 1.0, local_count).astype(np.float32) * np.exp(-local * 22.0)
                burst += 0.5 * np.sin(2.0 * math.pi * (300.0 + 900.0 * np.exp(-local * 30.0)) * local).astype(np.float32) * np.exp(-local * 30.0)
                signal[start : start + local_count] += burst
            return self._normalize(np.column_stack([signal, np.roll(signal, 9) * 0.94]), 0.30)

        if sound_type == "thunder":
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            kernel = np.ones(400, dtype=np.float32) / 400.0
            low = np.convolve(noise, kernel, mode="same")
            envelope = np.exp(-time * 1.4) * (0.6 + 0.4 * np.sin(2.0 * math.pi * 2.3 * time) ** 2)
            signal = low * envelope * np.clip(time / 0.15, 0.0, 1.0)
            return self._normalize(np.column_stack([signal, np.roll(signal, 31) * 0.95]), 0.34)

        if sound_type == "wind":
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            kernel = np.ones(90, dtype=np.float32) / 90.0
            low = np.convolve(noise, kernel, mode="same")
            swell = 0.5 + 0.5 * np.sin(2.0 * math.pi * 0.35 * time - 1.2)
            signal = low * swell * np.clip(time / 0.5, 0.0, 1.0) * np.clip((duration - time) / 0.5, 0.0, 1.0)
            return self._normalize(np.column_stack([signal, np.roll(signal, 41) * 0.93]), 0.22)

        if sound_type == "bell":
            signal = np.zeros(count, dtype=np.float32)
            for index in range(3):
                start = int((0.02 + index * 0.45) * self.sample_rate)
                if start >= count:
                    break
                local = np.arange(count - start, dtype=np.float32) / self.sample_rate
                tone = sum(
                    (1.0 / (k + 1)) * np.sin(2.0 * math.pi * f * local)
                    for k, f in enumerate((660.0, 1584.0, 2640.0))
                ).astype(np.float32)
                signal[start:] += tone * np.exp(-local * 2.2)
            return self._normalize(np.column_stack([signal, np.roll(signal, 13) * 0.94]), 0.26)

        if sound_type == "waves":
            noise = rng.normal(0.0, 1.0, count).astype(np.float32)
            kernel = np.ones(140, dtype=np.float32) / 140.0
            surf = np.convolve(noise, kernel, mode="same")
            modulation = 0.48 + 0.52 * np.sin(2.0 * math.pi * 0.32 * time + 0.6) ** 2
            signal = surf * modulation
            return self._normalize(np.column_stack([signal, np.roll(signal, 13) * 0.94]), 0.26)

        if sound_type == "sparkle":
            signal = np.zeros(count, dtype=np.float32)
            notes = (1046.5, 1318.5, 1568.0, 2093.0, 2637.0, 3136.0)
            for index in range(7):
                start = int((0.015 + index * 0.075 + rng.uniform(0.0, 0.035)) * self.sample_rate)
                note_length = int(rng.uniform(0.10, 0.22) * self.sample_rate)
                end = min(count, start + note_length)
                if end <= start:
                    continue
                local_time = np.arange(end - start, dtype=np.float32) / self.sample_rate
                frequency = float(notes[rng.integers(0, len(notes))])
                tone = np.sin(2.0 * math.pi * frequency * local_time).astype(np.float32)
                tone += 0.35 * np.sin(2.0 * math.pi * frequency * 2.01 * local_time).astype(np.float32)
                signal[start:end] += tone * np.exp(-local_time * 18.0) * 0.28
            return self._normalize(np.column_stack([signal, np.roll(signal, 7) * 0.92]), 0.24)

        partials = (880.0, 1320.0, 1760.0, 2640.0, 3520.0)
        signal = np.zeros(count, dtype=np.float32)
        for index, frequency in enumerate(partials):
            decay = 3.0 + index * 1.4
            signal += (
                (1.0 / (index + 1))
                * np.sin(2.0 * math.pi * frequency * time + index * 0.4)
                * np.exp(-time * decay)
            ).astype(np.float32)
        stereo = np.column_stack(
            [
                signal,
                np.roll(signal, int(0.006 * self.sample_rate)) * 0.93,
            ]
        )
        return self._normalize(stereo, 0.28)

    def _synth_bgm(self, duration: float, seed: int) -> np.ndarray:
        count = max(1, int(round(duration * self.sample_rate)))
        time = np.arange(count, dtype=np.float32) / self.sample_rate
        rng = np.random.default_rng(seed)
        stereo = np.zeros((count, 2), dtype=np.float32)
        chord_sets = (
            (220.00, 261.63, 329.63),
            (174.61, 220.00, 261.63),
            (196.00, 246.94, 293.66),
            (164.81, 196.00, 246.94),
        )
        chord_length = duration / len(chord_sets)
        for chord_index, chord in enumerate(chord_sets):
            start = int(chord_index * chord_length * self.sample_rate)
            end = min(count, int((chord_index + 1) * chord_length * self.sample_rate))
            if end <= start:
                continue
            local_time = np.arange(end - start, dtype=np.float32) / self.sample_rate
            attack = np.clip(local_time / 0.55, 0.0, 1.0)
            release = np.clip((chord_length - local_time) / 0.80, 0.0, 1.0)
            chord_envelope = attack * release
            for note_index, frequency in enumerate(chord):
                detune = 1.0 + rng.uniform(-0.0018, 0.0018)
                tone = np.sin(2.0 * math.pi * frequency * local_time).astype(np.float32)
                tone += 0.45 * np.sin(2.0 * math.pi * frequency * detune * local_time + 0.7).astype(np.float32)
                tone += 0.22 * np.sin(2.0 * math.pi * frequency * 0.5 * local_time).astype(np.float32)
                pan = 0.30 + 0.40 * note_index / max(1, len(chord) - 1)
                stereo[start:end, 0] += tone * chord_envelope * (1.0 - pan) * 0.18
                stereo[start:end, 1] += tone * chord_envelope * pan * 0.18

        drone = (
            np.sin(2.0 * math.pi * 55.0 * time).astype(np.float32) * 0.10
            + np.sin(2.0 * math.pi * 82.41 * time + 1.1).astype(np.float32) * 0.06
        )
        stereo[:, 0] += drone
        stereo[:, 1] += np.roll(drone, 11) * 0.96

        arpeggio_notes = (440.0, 523.25, 659.25, 523.25, 392.0, 493.88, 587.33, 493.88)
        note_length = 0.42
        step = 0.50
        position = 0.0
        note_index = 0
        while position < duration:
            start = int(position * self.sample_rate)
            end = min(count, start + int(note_length * self.sample_rate))
            if end > start:
                local_time = np.arange(end - start, dtype=np.float32) / self.sample_rate
                frequency = float(arpeggio_notes[note_index % len(arpeggio_notes)])
                tone = (
                    np.sin(2.0 * math.pi * frequency * local_time).astype(np.float32)
                    + 0.28 * np.sin(2.0 * math.pi * frequency * 2.0 * local_time).astype(np.float32)
                )
                tone *= np.exp(-local_time * 6.5) * 0.055
                pan = 0.5 + 0.35 * math.sin(note_index * 1.7)
                stereo[start:end, 0] += tone * (1.0 - pan)
                stereo[start:end, 1] += tone * pan
            position += step
            note_index += 1

        delay = int(0.23 * self.sample_rate)
        if delay < count:
            stereo[delay:] += stereo[:-delay] * 0.14
        return self._normalize(stereo, 0.20)

    def _ensure_voice(self, cue: dict[str, Any], index: int) -> Path:
        source = self._resolve_source(cue)
        if source is not None:
            return source
        duration = max(0.15, float(cue.get("duration", 1.5)))
        seed = int(cue.get("seed", 1000 + index))
        digest = self._hash_payload({"kind": "voice", "text": cue.get("text", ""), "duration": duration, "seed": seed})
        path = self.cache_dir / f"voice_{index}_{digest}.wav"
        if path.is_file():
            return path
        text = str(cue.get("text", ""))
        self._write_wav(path, self._synth_voice(text, duration, seed))
        return path

    def _ensure_sfx(self, cue: dict[str, Any], index: int) -> Path:
        source = self._resolve_source(cue)
        if source is not None:
            return source
        duration = max(0.10, float(cue.get("duration", 0.6)))
        sound_type = str(cue.get("type", "chime")).lower()
        seed = int(cue.get("seed", 2000 + index))
        digest = self._hash_payload({"kind": "sfx", "type": sound_type, "duration": duration, "seed": seed})
        path = self.cache_dir / f"sfx_{index}_{digest}.wav"
        if path.is_file():
            return path
        self._write_wav(path, self._synth_sfx(sound_type, duration, seed))
        return path

    def _ensure_bgm(self) -> Path:
        cue = dict(self.audio_config.get("bgm", {}) or {})
        source = self._resolve_source(cue)
        if source is not None:
            return source
        duration = min(max(0.5, float(cue.get("duration", self.duration))), max(0.5, self.duration))
        sound_type = str(cue.get("type", "ambient")).lower()
        seed = int(cue.get("seed", 3000))
        digest = self._hash_payload({"kind": "bgm", "type": sound_type, "duration": duration, "seed": seed})
        path = self.cache_dir / f"bgm_{digest}.wav"
        if path.is_file():
            return path
        self._write_wav(path, self._synth_bgm(duration, seed))
        return path

    def _build_inputs_and_filter(self) -> tuple[list[Path], str]:
        inputs: list[Path] = []
        chains: list[str] = []
        voiceovers = list(self.audio_config.get("voiceover", []) or [])
        sfx_cues = list(self.audio_config.get("sfx", []) or [])
        bgm_cue = self.audio_config.get("bgm")

        for index, cue in enumerate(voiceovers):
            start = float(cue.get("start", 0.0))
            if start >= self.duration:
                continue
            source = self._ensure_voice(cue, index)
            cue_duration = min(max(0.05, float(cue.get("duration", 1.5))), self.duration - start)
            gain = float(cue.get("gain_db", 0.0))
            input_index = len(inputs)
            inputs.append(source)
            chains.append(
                f"[{input_index}:a]aformat=sample_fmts=fltp:sample_rates={self.sample_rate}:channel_layouts=stereo,"
                f"atrim=0:{cue_duration:.6f},asetpts=PTS-STARTPTS,volume={gain}dB,"
                f"adelay={int(round(start * 1000))}|{int(round(start * 1000))},"
                f"apad=whole_dur={self.duration:.6f},atrim=0:{self.duration:.6f}[voice{index}]"
            )

        for index, cue in enumerate(sfx_cues):
            start = float(cue.get("start", 0.0))
            if start >= self.duration:
                continue
            source = self._ensure_sfx(cue, index)
            cue_duration = min(max(0.05, float(cue.get("duration", 0.6))), self.duration - start)
            gain = float(cue.get("gain_db", 0.0))
            input_index = len(inputs)
            inputs.append(source)
            chains.append(
                f"[{input_index}:a]aformat=sample_fmts=fltp:sample_rates={self.sample_rate}:channel_layouts=stereo,"
                f"atrim=0:{cue_duration:.6f},asetpts=PTS-STARTPTS,volume={gain}dB,"
                f"adelay={int(round(start * 1000))}|{int(round(start * 1000))},"
                f"apad=whole_dur={self.duration:.6f},atrim=0:{self.duration:.6f}[sfx{index}]"
            )

        if bgm_cue:
            source = self._ensure_bgm()
            start = max(0.0, float(bgm_cue.get("start", 0.0)))
            cue_duration = min(
                max(0.1, float(bgm_cue.get("duration", self.duration))),
                max(0.1, self.duration - start),
            )
            gain = float(bgm_cue.get("gain_db", -18.0))
            input_index = len(inputs)
            inputs.append(source)
            chains.append(
                f"[{input_index}:a]aformat=sample_fmts=fltp:sample_rates={self.sample_rate}:channel_layouts=stereo,"
                f"atrim=0:{cue_duration:.6f},asetpts=PTS-STARTPTS,volume={gain}dB,"
                f"adelay={int(round(start * 1000))}|{int(round(start * 1000))},"
                f"apad=whole_dur={self.duration:.6f},atrim=0:{self.duration:.6f}[bgm]"
            )
        else:
            source = self._ensure_bgm()
            input_index = len(inputs)
            inputs.append(source)
            chains.append(
                f"[{input_index}:a]aformat=sample_fmts=fltp:sample_rates={self.sample_rate}:channel_layouts=stereo,"
                f"atrim=0:{self.duration:.6f},asetpts=PTS-STARTPTS,volume=-18dB,"
                f"apad=whole_dur={self.duration:.6f},atrim=0:{self.duration:.6f}[bgm]"
            )

        if not inputs:
            raise RuntimeError("Audio mixer produced no input tracks")

        labels = "".join(f"[{chain.rsplit('[', 1)[1]}" for chain in chains)
        filter_complex = ";".join(chains)
        filter_complex += (
            f";{labels}amix=inputs={len(chains)}:normalize=0:duration=longest:dropout_transition=0,"
            f"highpass=f=32,lowpass=f=18000,alimiter=limit=0.95,"
            f"atrim=0:{self.duration:.6f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_rates={self.sample_rate}:channel_layouts=stereo[mix]"
        )
        return inputs, filter_complex

    def _run_mix(self, inputs: list[Path], filter_complex: str, output_path: Path) -> None:
        command = [self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
        for source in inputs:
            command.extend(["-i", str(source)])
        command.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[mix]",
                "-ar",
                str(self.sample_rate),
                "-ac",
                str(self.channels),
                "-c:a",
                "pcm_s16le",
                str(output_path),
            ]
        )
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"FFmpeg audio mix failed:\n{result.stderr}")

    def _measure_loudness(self, path: Path) -> dict[str, str] | None:
        command = [
            self.ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            f"loudnorm=I={config.AUDIO_LOUDNESS_TARGET}:TP={config.AUDIO_TRUE_PEAK}:LRA={config.AUDIO_LRA}:print_format=json",
            "-f",
            "null",
            "-",
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        match = re.search(r'\{[^{}]*"input_i"[^{}]*\}', result.stderr, re.DOTALL)
        if not match:
            return None
        try:
            values = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not values:
            return None
        return {str(key): str(value) for key, value in values.items()}

    def _loudnorm(self, mixed_path: Path, output_path: Path) -> None:
        measurement = self._measure_loudness(mixed_path)
        if measurement is None or measurement.get("input_i") in {"-inf", "inf", "nan"}:
            filter_chain = (
                f"loudnorm=I={config.AUDIO_LOUDNESS_TARGET}:TP={config.AUDIO_TRUE_PEAK}:LRA={config.AUDIO_LRA}"
            )
        else:
            filter_chain = (
                f"loudnorm=I={config.AUDIO_LOUDNESS_TARGET}:TP={config.AUDIO_TRUE_PEAK}:LRA={config.AUDIO_LRA}:"
                f"measured_I={measurement.get('input_i', '-14.0')}:"
                f"measured_LRA={measurement.get('input_lra', '7.0')}:"
                f"measured_TP={measurement.get('input_tp', '-2.0')}:"
                f"measured_thresh={measurement.get('input_thresh', '-24.0')}:"
                f"offset={measurement.get('target_offset', '0.0')}:linear=true"
            )
        command = [
            self.ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(mixed_path),
            "-af",
            filter_chain,
            "-ar",
            str(self.sample_rate),
            "-ac",
            str(self.channels),
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            fallback = [
                self.ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(mixed_path),
                "-af",
                f"loudnorm=I={config.AUDIO_LOUDNESS_TARGET}:TP={config.AUDIO_TRUE_PEAK}:LRA={config.AUDIO_LRA}",
                "-ar",
                str(self.sample_rate),
                "-ac",
                str(self.channels),
                "-c:a",
                "pcm_s16le",
                str(output_path),
            ]
            fallback_result = subprocess.run(fallback, capture_output=True, text=True)
            if fallback_result.returncode != 0:
                raise RuntimeError(f"FFmpeg loudnorm failed:\n{result.stderr}\n{fallback_result.stderr}")

    def mix(self, output_path: str | Path) -> Path:
        """Create the final normalized WAV soundtrack."""
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        inputs, filter_complex = self._build_inputs_and_filter()
        mixed_path = self.cache_dir / f"mix_{self._hash_payload({'duration': self.duration, 'audio': self.audio_config})}.wav"
        self._run_mix(inputs, filter_complex, mixed_path)
        self._loudnorm(mixed_path, output)
        return output
