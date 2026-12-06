"""faster-whisper as the library ships it, for comparison: ``python -m bench.baseline_whisper <media>`` prints JSON.

Same model as watchreel on CUDA (large-v3, float16, beam 5) and the library
defaults for everything else: no VAD filter, language detected on the first
30 seconds, conditioning on previous text on. None of watchreel's layers
(audio classes, suspect flags, language windows). Audio is decoded with
FFmpeg to 16 kHz mono, as watchreel does (faster-whisper's own decoder does
not work with the PyAV version installed here).
"""

import json
import subprocess
import sys

import numpy as np
from faster_whisper import WhisperModel


def main() -> None:
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", sys.argv[1], "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    audio = np.frombuffer(pcm, dtype=np.float32)
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    segments, info = model.transcribe(audio, beam_size=5)
    out = {"language": info.language, "language_probability": round(info.language_probability, 3), "segments": [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]}
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
