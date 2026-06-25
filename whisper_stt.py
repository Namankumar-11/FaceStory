import whisper
import sounddevice as sd
import numpy as np

# ── Load Whisper model ─────────────────────────────────────────────
print("Loading Whisper model... (first time takes 1-2 minutes)")
model = whisper.load_model("base", device="cpu")
print("Whisper ready!")

# ── Settings ───────────────────────────────────────────────────────
SAMPLE_RATE = 16000  # whisper needs exactly 16000 Hz
CHANNELS = 1         # mono audio


def record_audio(duration: int = 5) -> np.ndarray:
    """Records audio from microphone. Returns numpy array."""
    print(f"\nRecording for {duration} seconds... Speak now!")

    audio_data = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32"
    )

    sd.wait()  # wait until recording finishes
    print("Recording done!")

    # flatten from (samples, 1) to (samples,) — whisper needs 1D array
    return audio_data.flatten()


def transcribe_audio(audio_data: np.ndarray) -> dict:
    """
    Sends numpy audio array directly to Whisper.
    No file needed — bypasses FFmpeg completely.
    """
    result = model.transcribe(
        audio_data,      # pass numpy array directly, not a file path
        fp16=False       # fp16=False for CPU
    )

    return {
        "text": result["text"].strip(),
        "language": result["language"]
    }


def record_and_transcribe(duration: int = 5) -> dict:
    """
    Main function — record from mic and transcribe.
    This is the only function your app.py will call.
    """
    audio_data = record_audio(duration)
    result = transcribe_audio(audio_data)
    return result


# ── Test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("WHISPER STT TEST")
    print("=" * 50)
    print("You have 5 seconds — describe a face in any language.")
    print("Try: 'He has a mango face and peacock eyes'")
    print("=" * 50)

    result = record_and_transcribe(duration=5)

    print(f"\nDetected language : {result['language']}")
    print(f"Transcribed text  : {result['text']}")
    print("\nWhisper is working!")