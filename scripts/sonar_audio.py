"""Stereo proximity audio for the sonar mode.

The left half of the view drives the left speaker, the right half the right, so
sweeping the camera across a doorway makes the walls swell in each channel and
the opening go quiet between them.

Two voices, because they suit different things and it is easier to pick from a
recording than in advance:

  clicks  a parking-sensor pulse train, rate rising with proximity. Legible on
          camera without narration and easy on the ears over a long take.
  tone    a held tone whose pitch and volume track proximity. Smoother mapping,
          wearing after a minute.

Audio goes out through `aplay` on a pipe rather than a binding, which keeps the
demo's dependencies to what the board already has. A generator thread keeps the
pipe fed so the frame loop never blocks on audio: a starved pipe underruns and
clicks audibly, which would be indistinguishable from the mode working.

The board's analog output ships with the right channel muted and the volume at
13%, so `enable_output()` fixes both before anything is played.
"""

import shutil
import subprocess
import threading

import numpy as np

RATE = 44100
CHANNELS = 2
BLOCK = 512                      # ~12 ms, short enough to feel responsive
DEVICE = "plughw:0,0"            # analog out; plughw:0,2 is the DisplayPort
VOICES = ("clicks", "tone", "off")

CLICK_HZ = (6.0, 26.0)           # pulses per second at zero and full proximity
CLICK_MS = 18.0
TONE_HZ = (220.0, 660.0)
MIXER = "PRIMARY_MI2S_RX Audio Mixer MultiMedia1"
VOLUME = "stream0.vol_ctrl0 MultiMedia1 Playback Volu"


def enable_output(volume: int = 45000) -> str:
    """Unmute both channels and raise the volume. Returns a status string."""
    if not shutil.which("amixer"):
        return "amixer not found, leaving mixer alone"
    try:
        for args in ((MIXER, "on"), (VOLUME, str(volume))):
            subprocess.run(["amixer", "-c", "0", "sset", *args],
                           check=True, capture_output=True, timeout=5)
        return f"analog out enabled, volume {volume}"
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        return f"could not set mixer ({exc}), audio may be silent or mono"


class SonarAudio:
    """Feeds `aplay` a stereo stream whose two channels track two levels."""

    def __init__(self, voice: str = "clicks", device: str = DEVICE):
        self.voice = voice if voice in VOICES else "clicks"
        self.device = device
        self._levels = (0.0, 0.0)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._phase = np.zeros(2)         # click phase, wraps at 1.0
        self._tone_phase = np.zeros(2)    # tone phase, radians
        self._proc = None
        self._thread = None
        self.status = "not started"

    def start(self) -> None:
        if not shutil.which("aplay"):
            self.status = "aplay not found, audio disabled"
            return
        self.status = enable_output()
        try:
            self._proc = subprocess.Popen(
                ["aplay", "-q", "-f", "S16_LE", "-r", str(RATE),
                 "-c", str(CHANNELS), "-D", self.device, "-"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
        except OSError as exc:
            self.status = f"aplay failed to start ({exc})"
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def set_levels(self, left: float, right: float) -> None:
        with self._lock:
            self._levels = (float(np.clip(left, 0.0, 1.0)),
                            float(np.clip(right, 0.0, 1.0)))

    def cycle_voice(self) -> str:
        self.voice = VOICES[(VOICES.index(self.voice) + 1) % len(VOICES)]
        return self.voice

    def _block(self) -> np.ndarray:
        with self._lock:
            levels = self._levels
        out = np.zeros((BLOCK, CHANNELS), dtype=np.float32)
        if self.voice == "off":
            return out

        t = np.arange(BLOCK, dtype=np.float64) / RATE
        for ch, level in enumerate(levels):
            if level <= 0.001:
                # Keep the phase running anyway, so a channel coming back does
                # not jump mid-pulse.
                continue
            if self.voice == "clicks":
                rate = CLICK_HZ[0] + (CLICK_HZ[1] - CLICK_HZ[0]) * level
                phase = self._phase[ch] + t * rate
                # A click is the first CLICK_MS of each cycle: a short decaying
                # burst rather than a step, which would just sound like a pop.
                frac = np.mod(phase, 1.0)
                width = CLICK_MS / 1000.0 * rate
                inside = frac < width
                env = np.where(inside, np.exp(-frac / max(width, 1e-6) * 4.0), 0.0)
                carrier = np.sin(2 * np.pi * 1400.0 * t)
                out[:, ch] = (env * carrier * (0.25 + 0.55 * level)).astype(np.float32)
                self._phase[ch] = float(np.mod(phase[-1] + rate / RATE, 1.0))
            else:
                freq = TONE_HZ[0] + (TONE_HZ[1] - TONE_HZ[0]) * level
                phase = self._tone_phase[ch] + 2 * np.pi * freq * t
                out[:, ch] = (np.sin(phase) * 0.35 * level).astype(np.float32)
                self._tone_phase[ch] = float(np.mod(
                    phase[-1] + 2 * np.pi * freq / RATE, 2 * np.pi))

        if self.voice == "clicks":
            for ch, level in enumerate(levels):
                if level <= 0.001:
                    self._phase[ch] = float(np.mod(
                        self._phase[ch] + CLICK_HZ[0] * BLOCK / RATE, 1.0))
        return out

    def _run(self) -> None:
        while not self._stop.is_set():
            block = (self._block() * 32767).astype(np.int16)
            try:
                self._proc.stdin.write(block.tobytes())
                self._proc.stdin.flush()
            except (BrokenPipeError, ValueError, AttributeError):
                break

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except (BrokenPipeError, ValueError):
                pass
            self._proc.terminate()
            self._proc.wait(timeout=2)
