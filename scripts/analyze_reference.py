"""Listens to a reference video for us: cuts, music changes, tempo, key, drum pattern, bass/brightness per segment, plus spectrogram pictures.

Usage:  python3 scripts/analyze_reference.py <media file> <out dir>
Writes <out>/analysis.json, <out>/summary.md and PNG spectrograms. It never writes or publishes any audio: this is analysis only, to learn
what kind of music (tempo, mood, groove, instrument balance) works for short videos and then compose our OWN music from that.
"""
from __future__ import annotations
import json, re, subprocess, sys
from pathlib import Path
import numpy as np

SR = 22050
NOTES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def video_cuts(path: Path, thr=0.28):
    r = sh(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-an", "-vf", f"select='gt(scene,{thr})',showinfo", "-f", "null", "-"])
    t = [float(x) for x in re.findall(r"pts_time:([\d.]+)", r.stderr)]
    return sorted(set(round(x, 2) for x in t))


def key_of(chroma_mean):
    best = (-9, "", "")
    for k in range(12):
        for name, prof in (("major", MAJ), ("minor", MIN)):
            c = np.corrcoef(np.roll(prof, k), chroma_mean)[0, 1]
            if c > best[0]:
                best = (c, NOTES[k], name)
    return {"key": f"{best[1]} {best[2]}", "confidence": round(float(best[0]), 2)}


def band_db(y, sr):
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    bands = {"sub_30_100": (30, 100), "bass_100_250": (100, 250), "lowmid_250_800": (250, 800), "mid_800_2500": (800, 2500),
             "presence_2500_6000": (2500, 6000), "air_6000_11000": (6000, 11000)}
    tot = S[(f > 30) & (f < 11000)].sum() + 1e-12
    return {k: round(float(10 * np.log10(S[(f >= a) & (f < b)].sum() / tot + 1e-12)), 1) for k, (a, b) in bands.items()}


def grid_pattern(onset_env, times, beats, sr_hop, thr_rel=0.45):
    """fold an onset envelope over bars of 16 steps (4 beats) -> x pattern string, plus per-step average strength"""
    if len(beats) < 8:
        return None
    steps = np.zeros(16)
    cnt = np.zeros(16)
    bt = np.array(beats)
    for i in range(0, len(bt) - 4, 4):
        bar = bt[i:i + 5]
        for s in range(16):
            a = bar[s // 4] + (bar[s // 4 + 1] - bar[s // 4]) * (s % 4) / 4
            idx = int(np.argmin(np.abs(times - a)))
            lo, hi = max(0, idx - 1), min(len(onset_env), idx + 2)
            steps[s] += onset_env[lo:hi].max()
            cnt[s] += 1
    if cnt.min() == 0:
        return None
    avg = steps / cnt
    mx = avg.max() + 1e-9
    return "".join("X" if v > 0.75 * mx else ("x" if v > thr_rel * mx else ".") for v in avg)


def analyze_segment(y, sr, librosa):
    out = {}
    if len(y) < sr * 0.8:
        return out
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9)
    out["rms_db"] = round(20 * np.log10(rms), 1)
    yh, yp = librosa.effects.hpss(y)
    out["percussive_share_db"] = round(float(10 * np.log10((np.mean(yp ** 2) + 1e-12) / (np.mean(yh ** 2) + 1e-12))), 1)
    hop = 256
    # tempo from the percussive part
    oenv = librosa.onset.onset_strength(y=yp, sr=sr, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=hop, start_bpm=110, tightness=120)
    tempo = float(np.atleast_1d(tempo)[0])
    out["tempo_bpm"] = round(tempo, 1)
    btimes = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
    times = librosa.frames_to_time(np.arange(len(oenv)), sr=sr, hop_length=hop)
    out["onsets_per_s"] = round(float(len(librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop)) / (len(y) / sr)), 2)
    # key from the harmonic part
    chroma = librosa.feature.chroma_cqt(y=yh, sr=sr)
    out.update(key_of(chroma.mean(axis=1)))
    out["centroid_hz"] = int(librosa.feature.spectral_centroid(y=y, sr=sr).mean())
    out["bands_db_re_total"] = band_db(y, sr)
    # kick / snare / hat pattern: onset envelopes of three bands
    def band_env(lo, hi):
        S = np.abs(librosa.stft(yp, n_fft=1024, hop_length=hop)) ** 2
        f = librosa.fft_frequencies(sr=sr, n_fft=1024)
        e = S[(f >= lo) & (f < hi)].sum(axis=0)
        return np.maximum(0, np.diff(np.log1p(e * 1e3), prepend=0))
    pats = {}
    for name, (lo, hi) in {"kick_40_130": (40, 130), "snare_clap_1500_4500": (1500, 4500), "hat_7000_11000": (7000, 11000)}.items():
        try:
            pats[name] = grid_pattern(band_env(lo, hi), times, btimes, hop)
        except Exception:
            pats[name] = None
    out["pattern_16_steps"] = pats
    return out


def main():
    media, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wav = outdir / "_tmp_ref.wav"          # temporary, deleted at the end, never published
    sh(["ffmpeg", "-y", "-loglevel", "error", "-i", str(media), "-vn", "-ac", "1", "-ar", str(SR), str(wav)])
    y, sr = librosa.load(str(wav), sr=SR, mono=True)
    dur = len(y) / sr
    r = sh(["ffmpeg", "-hide_banner", "-nostats", "-i", str(media), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"])
    lufs = re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)
    cuts = video_cuts(media)

    # music change points from timbre/harmony novelty (the reference swaps short loops under the talking)
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=512)
    ch = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
    feat = np.vstack([librosa.util.normalize(mf, axis=1), librosa.util.normalize(ch, axis=1)])
    feat = librosa.util.normalize(feat, axis=0)
    try:
        bnd = librosa.segment.agglomerative(feat, k=max(6, int(dur / 4)))
        music_changes = [round(float(t), 2) for t in librosa.frames_to_time(bnd, sr=sr, hop_length=512)][1:]
    except Exception:
        music_changes = []
    base_pts = cuts if len(cuts) >= 3 else sorted(set(cuts + music_changes))      # a talking-head reel has no cuts: segment on the music changes instead
    points = sorted(set([0.0] + base_pts + [dur]))
    segs, last = [], 0.0
    for p in points[1:]:
        if p - last >= 1.5:
            segs.append((last, p)); last = p
    if segs and dur - segs[-1][1] > 0.5:
        segs.append((segs[-1][1], dur))
    res = {"duration_s": round(dur, 2), "integrated_lufs": float(lufs[-1]) if lufs else None, "video_cuts_s": cuts,
           "music_change_points_s": music_changes, "segments": []}
    for i, (a, b) in enumerate(segs[:40]):
        seg = y[int(a * sr):int(b * sr)]
        try:
            d = analyze_segment(seg, sr, librosa)
        except Exception as ex:   # noqa
            d = {"error": str(ex)[:120]}
        d.update({"index": i, "start_s": round(a, 2), "end_s": round(b, 2)})
        res["segments"].append(d)
    # whole-clip view too (speech included, so only the loudest stable musical features are meaningful)
    res["overall"] = analyze_segment(y, sr, librosa)
    (outdir / "analysis.json").write_text(json.dumps(res, indent=1))

    # pictures: overview + 12 s windows
    def spec_png(a, b, name, marks):
        seg = y[int(a * sr):int(b * sr)]
        M = librosa.power_to_db(librosa.feature.melspectrogram(y=seg, sr=sr, n_mels=96, fmax=11000), ref=np.max)
        fig, ax = plt.subplots(figsize=(11, 3.6), dpi=90)
        ax.imshow(M, origin="lower", aspect="auto", extent=[a, b, 0, 11000], cmap="magma", vmin=-70, vmax=0)
        for t in marks:
            if a <= t <= b:
                ax.axvline(t, color="cyan", lw=0.8, alpha=0.8)
        ax.set_xlabel("seconds (cyan = video cut)"); ax.set_ylabel("Hz (mel)")
        fig.tight_layout(); fig.savefig(outdir / name); plt.close(fig)
    spec_png(0, dur, "overview.png", cuts)
    k = 0
    for a in np.arange(0, dur, 12):
        spec_png(float(a), float(min(dur, a + 12)), f"window_{k:02d}.png", cuts); k += 1

    L = [f"# Reference analysis ({dur:.1f} s, {res['integrated_lufs']} LUFS)", "", f"video cuts: {len(cuts)} -> {cuts}", f"music change points: {music_changes}", ""]
    for s in res["segments"]:
        p = s.get("pattern_16_steps") or {}
        L.append(f"- {s['start_s']:.1f}-{s['end_s']:.1f}s  {s.get('tempo_bpm')} bpm  {s.get('key')}  centroid {s.get('centroid_hz')} Hz  onsets/s {s.get('onsets_per_s')}  "
                 f"perc {s.get('percussive_share_db')} dB  kick {p.get('kick_40_130')}  snare {p.get('snare_clap_1500_4500')}  hat {p.get('hat_7000_11000')}")
    (outdir / "summary.md").write_text("\n".join(L))
    wav.unlink(missing_ok=True)
    print("\n".join(L))


if __name__ == "__main__":
    main()
