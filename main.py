import os, subprocess, sys

PACKAGES = ["numpy", "sounddevice", "faster-whisper"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])

import time, urllib.request, zipfile
import numpy as np
from faster_whisper import WhisperModel, decode_audio

MODEL_ZIP = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_whisper-base-int8-c7f5.zip"  # <<< S3 LINK: the ONE model download (64 MB), from Codingal
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "whisper-base-int8")  # OpenAI Whisper base (MIT licence), int8: 80 MB on disk
RATE = 16000  # Whisper listens at 16,000 numbers a second
USE_VAD = True  # Silero VAD (the Smart Recorder lesson) cuts out non-speech first
CAPTIONS = os.path.join(HERE, "captions.txt")
FILES = [a for a in sys.argv[sys.argv.index("--file") + 1:] if not a.startswith("--")] if "--file" in sys.argv else []
TEST = "--test" in sys.argv  # --test: no timing, so every run prints exactly the same

if not os.path.isdir(MODEL):  # first run only: download the model once, then work offline
    print("First run: downloading the Whisper model (64 MB). This happens only once...")
    urllib.request.urlretrieve(MODEL_ZIP, os.path.join(HERE, "model.zip"))
    with zipfile.ZipFile(os.path.join(HERE, "model.zip")) as pack:
        pack.extractall(os.path.join(HERE, "models"))
    os.remove(os.path.join(HERE, "model.zip"))
whisper = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=max(1, (os.cpu_count() or 2) // 2))

def recordings():  # the --file clips, or the microphone until you type q
    for path in FILES:
        print("\nFile:", os.path.basename(path))
        yield decode_audio(path, sampling_rate=RATE)
    while not FILES and input("\nPress Enter and start talking (or type q and Enter to stop): ").strip().lower() != "q":
        import sounddevice
        chunks = []
        with sounddevice.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=lambda data, *rest: chunks.append(data[:, 0].copy())):
            input("Listening... press Enter when you finish.")
        yield np.concatenate(chunks) if chunks else np.zeros(RATE, np.float32)
def caption(audio):  # the AI part: sound in, caption lines out
    segments, info = whisper.transcribe(audio, language="en", beam_size=1, vad_filter=USE_VAD)  # VAD first, then Whisper
    segments = list(segments)  # segments is a generator: Whisper writes the words here
    lines = ["[%5.1f s - %5.1f s] %s" % (s.start, s.end, s.text.strip()) for s in segments]
    note = "Whisper heard %.1f s of the %.1f s recording" % (info.duration_after_vad, info.duration)
    return segments, lines, note


def show(segments, lines, note, seconds):  # print the captions and save them in captions.txt
    print("=" * 72)
    print("\n".join(lines) or "(no words heard: nothing to caption)")
    print("-" * 72)
    print("%d segment(s) | %s" % (len(segments), note) + ("" if TEST else " | written in %.1f s" % seconds))
    print("=" * 72)
    with open(CAPTIONS, "a", encoding="utf-8") as file:
        file.write(time.strftime("%H:%M:%S ") + note + "\n" + "".join(line + "\n" for line in lines) + "\n")

print("LIVE CAPTIONS: you talk, the computer writes. Every caption is also saved in captions.txt")
for audio in recordings():
    start = time.time()
    segments, lines, note = caption(audio)
    show(segments, lines, note, time.time() - start)
print("Bye! Your captions are in captions.txt")
