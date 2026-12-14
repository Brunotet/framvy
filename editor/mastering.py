"""Audio polish with ffmpeg only (no extra installs): clean the voice-over before mixing, master the final mix.

Every step is best-effort: on any ffmpeg problem the original file is kept.
"""
from __future__ import annotations
import json, re, subprocess, shutil
from pathlib import Path

VOICE_CHAIN = ("highpass=f=80,afftdn=nr=9:nf=-48:tn=0,"
               "equalizer=f=250:t=q:w=1.2:g=-1.5,equalizer=f=3200:t=q:w=1:g=2,"
               "deesser=i=0.35:m=0.5:f=0.5:s=o,"
               "acompressor=threshold=-22dB:ratio=2.6:attack=8:release=140:makeup=2.5,"
               "alimiter=limit=0.93")
# voices that already went through editor/studio.py only need a safety ceiling here (auto-level OFF: ffmpeg's alimiter
# re-amplifies by 1/limit by default)
GLUE_CHAIN = "highpass=f=60,alimiter=limit=0.93:level=disabled:attack=3:release=60"
# the music bed gets a shallow dip where the voice lives (presence + clarity), so the voice sits in front without being louder
MUSIC_CARVE = "highpass=f=35,equalizer=f=1900:t=q:w=0.7:g=-2.2,equalizer=f=3800:t=q:w=0.9:g=-1.6"
MASTER_PRE = "highpass=f=30,acompressor=threshold=-18dB:ratio=1.8:attack=20:release=220:makeup=1.5"
TARGET_I, TARGET_TP, TARGET_LRA = -13.0, -1.5, 9.0   # -13 is what the old (accidentally boosted) master really delivered; now it is exact and clip-free


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600, **kw)


def clean_voice(src: Path, dst: Path, studio: bool = False) -> Path:
    """Returns dst if the cleaned voice was written, else src. studio=True: the voices were already polished one by one."""
    try:
        if not shutil.which("ffmpeg"):
            return src
        r = _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-af", GLUE_CHAIN if studio else VOICE_CHAIN,
                  "-ar", "48000", "-ac", "1", str(dst)])
        if r.returncode == 0 and dst.exists() and dst.stat().st_size > 1000:
            return dst
        print(f"[mastering] voice clean skipped: {r.stderr[-200:]}", flush=True)
    except Exception as ex:  # noqa
        print(f"[mastering] voice clean skipped: {ex}", flush=True)
    return src


def master_video(mp4: Path, out: Path) -> Path:
    """Two-pass loudness normalisation (-14 LUFS, -1.5 dBTP) with a gentle glue compressor; video copied untouched."""
    try:
        if not shutil.which("ffmpeg"):
            return mp4
        r = _run(["ffmpeg", "-hide_banner", "-i", str(mp4), "-vn", "-af",
                  f"{MASTER_PRE},loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:print_format=json", "-f", "null", "-"])
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.S)
        if not m:
            print("[mastering] no loudness stats; skipping master", flush=True)
            return mp4
        s = json.loads(m.group(0))
        ln = (f"loudnorm=I={TARGET_I}:TP={TARGET_TP}:LRA={TARGET_LRA}:measured_I={s['input_i']}:measured_TP={s['input_tp']}"
              f":measured_LRA={s['input_lra']}:measured_thresh={s['input_thresh']}:offset={s['target_offset']}:linear=true")
        r2 = _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy",
                   "-af", f"{MASTER_PRE},{ln},alimiter=limit=0.80:level=disabled:attack=3:release=50", "-ar", "48000", "-c:a", "aac", "-b:a", "256k",
                   "-movflags", "+faststart", str(out)])
        if r2.returncode == 0 and out.exists() and out.stat().st_size > 10000:
            print(f"[mastering] mixed at {s['input_i']} LUFS -> mastered to {TARGET_I} LUFS", flush=True)
            _report(out)
            return out
        print(f"[mastering] master skipped: {r2.stderr[-200:]}", flush=True)
    except Exception as ex:  # noqa
        print(f"[mastering] master skipped: {ex}", flush=True)
    return mp4


def _report(path: Path) -> None:
    """Measured result of the master, for the render log."""
    try:
        r = _run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"])
        i = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
        tp = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r.stderr)
        lra = re.findall(r"LRA:\s+(-?[\d.]+) LU", r.stderr)
        if i and tp:
            print(f"[mastering] delivered file: {i[-1]} LUFS integrated, true peak {tp[-1]} dBFS, loudness range {lra[-1] if lra else '?'} LU", flush=True)
    except Exception:
        pass


def level_music(src: Path, dst: Path) -> Path:
    """Tame only the loud parts of the music bed: a compressor whose threshold sits a few dB above the track's own mean level
    (so the quiet and normal parts are left alone and a swell or crescendo is pulled down gradually), then a soft ceiling."""
    import re, subprocess
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(src), "-af", "volumedetect", "-f", "null", "-"],
                           capture_output=True, text=True, timeout=300)
        m = re.search(r"mean_volume:\s*(-?[\d.]+) dB", r.stderr)
        if not m:
            return src
        thr = max(-40.0, min(-8.0, float(m.group(1)) + 3.5))
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-af",
                        f"acompressor=threshold={thr:.1f}dB:ratio=5:attack=60:release=700:knee=8,alimiter=limit=0.85:attack=5:release=300,"
                        f"{MUSIC_CARVE}",
                        "-ar", "44100", "-ac", "2", str(dst)], check=True, timeout=600)
        return dst if dst.exists() and dst.stat().st_size > 1000 else src
    except Exception:
        return src
