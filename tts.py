"""Turn typed text into a clip the speech input of 04 accepts: 16 kHz mono PCM16 WAV.

Runs in its own environment (<root>/private/tts/venv, sherpa-onnx) as one short process per
clip, on the CPU: nothing stays loaded, and no device memory is taken from the models.
"""
import io
import subprocess
import sys
import threading
import wave
from pathlib import Path

from ingest import InputError

RATE, SECONDS, CHARS = 16000, 30, 200
MODEL = "vits-melo-tts-zh_en"
busy = threading.Lock()


def resample(samples, rate, target=RATE):
    """Windowed-sinc low-pass, then linear interpolation."""
    import numpy as np
    x = np.asarray(samples, dtype=np.float32)
    if rate == target:
        return x
    if rate > target:
        cut, n = .45*target/rate, np.arange(-64, 65)
        taps = 2*cut*np.sinc(2*cut*n)*np.hamming(len(n))
        x = np.convolve(x, taps/taps.sum(), mode="same")
    at = np.arange(int(len(x)*target/rate))*(rate/target)
    return np.interp(at, np.arange(len(x)), x)


def speak(root, text):
    """(wav bytes, seconds) for one piece of text; root is <root>/private/tts."""
    text = text.strip() if isinstance(text, str) else ""
    if not text or len(text) > CHARS:
        raise InputError(f"文字须为 1–{CHARS} 字 / Enter 1–{CHARS} characters")
    python, model = Path(root)/"venv"/"bin"/"python", Path(root)/"models"/MODEL
    if not (python.is_file() and (model/"model.onnx").is_file()):
        raise InputError("本机未安装语音合成 / Speech synthesis is not installed here")
    if not busy.acquire(blocking=False):
        raise BlockingIOError
    try:
        done = subprocess.run([str(python), str(Path(__file__).resolve()), str(model)],
                              input=text.encode(), capture_output=True, timeout=90)
    except subprocess.TimeoutExpired:
        raise InputError("语音合成超时 / Speech synthesis timed out") from None
    finally:
        busy.release()
    if done.returncode or not done.stdout:
        lines = done.stderr.decode(errors="replace").strip().splitlines()
        raise InputError("语音合成失败 / Speech synthesis failed: "+(lines[-1][-200:] if lines else str(done.returncode)))
    with wave.open(io.BytesIO(done.stdout)) as clip:
        seconds = clip.getnframes()/clip.getframerate()
    if seconds > SECONDS:
        raise InputError(f"生成的语音超过 {SECONDS} 秒，请缩短文字 / Longer than {SECONDS} s")
    return done.stdout, seconds


def main(model):
    import numpy as np
    import sherpa_onnx
    path = lambda name: str(Path(model)/name)
    vits = sherpa_onnx.OfflineTtsVitsModelConfig(model=path("model.onnx"), lexicon=path("lexicon.txt"),
                                                 tokens=path("tokens.txt"), dict_dir=path("dict"))
    engine = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(vits=vits, num_threads=4),
        rule_fsts=",".join(path(n) for n in ("phone.fst", "date.fst", "number.fst", "new_heteronym.fst"))))
    audio = engine.generate(sys.stdin.buffer.read().decode(), sid=0, speed=1.0)
    pcm = (np.clip(resample(audio.samples, audio.sample_rate), -1, 1)*32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(RATE)
        clip.writeframes(pcm.tobytes())
    sys.stdout.buffer.write(out.getvalue())


if __name__ == "__main__":
    main(sys.argv[1])
