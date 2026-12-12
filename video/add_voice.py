"""Puts YOUR recorded voice on the silent video. Uses the ffmpeg that ships inside imageio_ffmpeg.

  python video/add_voice.py my-voice.m4a            ->  video/out/phantom-humility-final.mp4

Any common audio format works (m4a, mp3, wav, aac, ogg, webm). Rules enforced:
  - the result must be 3:00 or shorter
  - if you talk past the end of the pictures, the last picture is held until you finish
  - if you finish early, the video simply continues silently to its end
"""
import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
VIDEO = Path(__file__).resolve().parent / "out" / "phantom-humility-silent.mp4"
OUT = Path(__file__).resolve().parent / "out" / "phantom-humility-final.mp4"


def seconds(path):
    r = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", r.stderr)
    if not m:
        sys.exit(f"Could not read {path}:\n{r.stderr[-400:]}")
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    voice = Path(sys.argv[1])
    v, a = seconds(VIDEO), seconds(voice)
    total = max(v, a)
    print(f"pictures {v:.1f}s   voice {a:.1f}s   result {total:.1f}s")
    if total > 180:
        sys.exit(f"Result would be {total:.0f}s, over the 3:00 limit. Re-record a little faster.")
    subprocess.run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(VIDEO), "-i", str(voice),
                    "-filter_complex",
                    f"[0:v]tpad=stop_mode=clone:stop_duration={max(0.0, a - v) + 0.1:.2f}[v];[1:a]apad[a]",
                    "-map", "[v]", "-map", "[a]", "-t", f"{total:.2f}", "-c:v", "libx264", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(OUT)],
                   check=True)
    print("wrote", OUT, f"({OUT.stat().st_size / 1e6:.1f} MB, limit 1000 MB)")


if __name__ == "__main__":
    main()
