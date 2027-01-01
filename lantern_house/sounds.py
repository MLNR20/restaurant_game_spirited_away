"""Sound effects, made in code like everything else: the door bell and the chink of glasses."""

import io
import wave

import numpy as np
from panda3d.core import VirtualFileMountRamdisk, VirtualFileSystem

RATE = 44100


def _struck(seconds, partials, knock, seed):
    """Something hit once. Each partial is (frequency, loudness, seconds to die away)."""
    t = np.arange(int(RATE * seconds)) / RATE
    rng = np.random.default_rng(seed)
    sound = sum(level * np.sin(2 * np.pi * pitch * t + rng.uniform(0, 2 * np.pi)) * np.exp(-6.9 * t / decay)
                for pitch, level, decay in partials)
    sound = sound + knock * rng.normal(size=len(t)) * np.exp(-t / 0.002)
    sound *= np.clip(t / 0.0015, 0, 1) * np.clip((seconds - t) / 0.03, 0, 1)     # no clicks at either end
    return sound / np.abs(sound).max()


def bell():
    """The small brass bell by the door. Two partials a hair apart give it its shimmer."""
    note = 1175.0
    partials = [(note * ratio, level, decay) for ratio, level, decay in
                ((0.5, 0.16, 1.6), (1.0, 1.0, 1.8), (1.004, 0.65, 1.8), (2.0, 0.42, 1.1), (2.76, 0.36, 0.8),
                 (5.4, 0.18, 0.35), (8.93, 0.09, 0.18))]
    return 0.85 * _struck(1.9, partials, 0.2, 3)


def clink(pitch=1.0, seed=5):
    """Glass touching glass."""
    partials = [(note * pitch, level, decay) for note, level, decay in
                ((2350, 1.0, 0.30), (3760, 0.65, 0.20), (5210, 0.45, 0.13), (6930, 0.25, 0.08))]
    return 0.7 * _struck(0.36, partials, 0.3, seed)


def wav_bytes(samples):
    """A mono 16-bit WAV file in memory."""
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return out.getvalue()


class Sounds:
    """The game's effects, ready to play. They are kept in memory, not on disk."""

    def __init__(self, base):
        files = VirtualFileSystem.get_global_ptr()
        files.mount(VirtualFileMountRamdisk(), "/sounds", 0)
        made = {"bell": (bell(), 0.75), "clink0": (clink(1.0, 5), 0.5), "clink1": (clink(1.13, 7), 0.42),
                "clink2": (clink(0.9, 9), 0.46)}
        self.effects = {}
        for name, (samples, volume) in made.items():
            files.write_file(f"/sounds/{name}.wav", wav_bytes(samples), False)
            effect = base.loader.load_sfx(f"/sounds/{name}.wav")
            effect.set_volume(volume)
            self.effects[name] = effect

    def play(self, name):
        self.effects[name].play()

    def stop(self):
        for effect in self.effects.values():
            effect.stop()
