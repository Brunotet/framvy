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
MASTER_PRE = "highpass=f=30,acompressor=threshold=-20dB:ratio=2.4:attack=15:release=200:makeup=2"
# the first versions delivered -13 LUFS; a short, loud-and-clear master (the way Shorts/Reels are mixed) is -10 LUFS. Not louder: past that
# the limiter starts to crunch the voice, which is worse than quiet.
TARGET_I, TARGET_TP, TARGET_LRA = -10.0, -1.0, 9.0
LIMIT = 0.84                                           # linear ceiling of the final limiter (-1.5 dBFS: the AAC encode adds ~0.5 dB of overshoot)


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


def _measure(path: Path, af: str | None = None):
    """(integrated LUFS, true peak dBTP) of a file, optionally after an ffmpeg filter chain; None when it cannot be measured."""
    cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn"]
    if af:
        cmd += ["-af", af + ",ebur128=peak=true"]
    else:
        cmd += ["-af", "ebur128=peak=true"]
    r = _run(cmd + ["-f", "null", "-"])
    i = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
    tp = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r.stderr)
    if not i:
        return None
    return float(i[-1]), (float(tp[-1]) if tp else 0.0)


def master_video(mp4: Path, out: Path) -> Path:
    """Loudness master: glue compressor, then an exact make-up gain to TARGET_I LUFS and a true-peak limiter. The gain is measured and
    re-trimmed (up to 3 renders) because the limiter takes a little loudness off the peaks; video is copied untouched."""
    try:
        if not shutil.which("ffmpeg"):
            return mp4
        m0 = _measure(mp4, MASTER_PRE)
        if not m0:
            print("[mastering] no loudness stats; skipping master", flush=True)
            return mp4
        gain = TARGET_I - m0[0]
        best = None
        limit = LIMIT
        for attempt in range(3):
            af = f"{MASTER_PRE},volume={gain:.2f}dB,alimiter=limit={limit:.3f}:level=disabled:attack=4:release=70"
            tmp = out.with_name(f"{out.stem}.try{attempt}{out.suffix}")
            r = _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy",
                      "-af", af, "-ar", "48000", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(tmp)])
            if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 10000:
                print(f"[mastering] master pass {attempt + 1} failed: {r.stderr[-200:]}", flush=True)
                break
            got = _measure(tmp)
            if not got:
                break
            ok = got[1] <= TARGET_TP + 0.25
            if best is None or (ok and not best[2]) or (ok == best[2] and abs(got[0] - TARGET_I) < abs(best[1][0] - TARGET_I)):
                if best is not None:
                    best[0].unlink(missing_ok=True)
                best = (tmp, got, ok)
            else:
                tmp.unlink(missing_ok=True)
            print(f"[mastering] pass {attempt + 1}: gain +{gain:.1f} dB -> {got[0]:.1f} LUFS, true peak {got[1]:.1f} dBTP", flush=True)
            miss = TARGET_I - got[0]
            if abs(miss) <= 0.3 and ok:
                break
            if not ok:
                limit *= 10 ** (-(got[1] - TARGET_TP) / 20)      # the encode overshot the ceiling: lower the limiter by the excess
            gain += miss * (1.15 if miss > 0 else 1.0)      # the limiter eats part of every extra dB: ask a bit more
        if best:
            best[0].replace(out)
            print(f"[mastering] mixed at {m0[0]:.1f} LUFS (after glue) -> mastered to {best[1][0]:.1f} LUFS (target {TARGET_I})", flush=True)
            _report(out)
            return out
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
