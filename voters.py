"""Local CatMeows inference on isolated audio. No class denotes intent."""

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

CONTEXTS = ("brushing", "waiting_for_food", "isolation_unfamiliar_environment")
RATE = 8000
FRAME, HOP, FFT = 320, 80, 512
WINDOW = np.hanning(FRAME)
FREQ = np.fft.rfftfreq(FFT, 1 / RATE)
EDGES = 700 * np.expm1(np.linspace(np.log1p(100 / 700), np.log1p(3900 / 700), 34))
TRI = np.maximum(
    0,
    np.minimum(
        (FREQ[:, None] - EDGES[:-2]) / np.diff(EDGES)[:-1],
        (EDGES[2:] - FREQ[:, None]) / np.diff(EDGES)[1:],
    ),
)
DCT = np.cos(np.pi / 32 * (np.arange(32)[:, None] + 0.5) * np.arange(1, 16))
# Downsample the 16 kHz audio buffer used by LYNX. Filter before decimating.
FIR = np.sinc(0.47 * np.arange(-48, 49)) * np.hanning(97)
FIR /= FIR.sum()


def mono8(samples, rate):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or rate not in (8000, 16000) or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples at 8 or 16 kHz")
    if len(x) < rate * 0.08 or len(x) > rate * 10:
        raise ValueError("Supply one isolated call between 80 ms and 10 s")
    if rate == 16000:
        x = np.convolve(x, FIR, mode="same")[::2]
    x = x - x.mean()
    if np.max(abs(x)) < 1e-8:
        raise ValueError("Silent input")
    return x


def stft(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    p = abs(np.fft.rfft((frames - frames.mean(1, keepdims=True)) * WINDOW, n=FFT)) ** 2
    p[:, FREQ < 100] = 0
    return p


def pool(x):
    """Frame distributions plus early-to-late change and frame-to-frame motion."""
    d = np.diff(x, axis=0)
    if len(d) == 0:
        d = np.zeros_like(x)
    thirds = np.array_split(x, 3) if len(x) >= 3 else (x, x, x)
    q = np.percentile(x, [10, 50, 90], axis=0)
    return np.concatenate(
        [
            x.mean(0),
            x.std(0),
            q[1],
            q[2] - q[0],
            abs(d).mean(0),
            thirds[-1].mean(0) - thirds[0].mean(0),
        ]
    )


def spectral(x):
    """Pitch, timing, spectral shape and cepstral features of one call."""
    p = stft(x)
    total = p.sum(1)
    if total.max() < 1e-15:
        raise ValueError("No audio in frequency range")
    # Keep frames within 22 dB of the 98th percentile. Retain the temporal order.
    mask = total >= max(np.percentile(total, 98) * 10 ** (-2.2), total.max() * 1e-6)
    idx = np.flatnonzero(mask)
    p = p[mask]
    e = total[mask]
    ps = p / e[:, None]
    centroid = ps @ FREQ
    spread = np.sqrt(np.maximum(0, ps @ (FREQ**2) - centroid**2))
    peak = FREQ[ps.argmax(1)]
    entropy = -(ps * np.log(ps + 1e-12)).sum(1)
    flux = np.linalg.norm(np.diff(np.sqrt(ps), axis=0, prepend=np.sqrt(ps[:1])), axis=1)
    # Autocorrelation peaks, restricted to periods of roughly 150 to 1300 Hz.
    ac = np.fft.irfft(p, n=FFT)[:, :55]
    ac /= ac[:, :1].copy()
    peaks = (ac[:, 1:-1] >= ac[:, :-2]) & (ac[:, 1:-1] > ac[:, 2:])
    candidates = np.where(peaks[:, 5:], ac[:, 6:-1], -1.0)
    best = candidates.max(1)
    lag = (candidates >= np.maximum(0.3, best[:, None] - 0.08)).argmax(1) + 6
    row = np.arange(len(lag))
    mid = ac[row, lag]
    lo, hi = ac[row, lag - 1], ac[row, lag + 1]
    correction = np.clip(
        0.5 * (hi - lo) / np.maximum(2 * mid - lo - hi, 1e-8), -0.5, 0.5
    )
    valid = best >= 0.3
    f0 = RATE / (lag + correction)
    pitch = np.log2(f0[valid] / 440) * 12
    if not pitch.size:
        pitch = np.zeros(1)
    thirds = np.array_split(pitch, 3) if len(pitch) >= 3 else [pitch] * 3
    begin, center, end = [np.median(t) for t in thirds]
    span = idx[-1] - idx[0] + 1
    dur = np.array(
        [
            np.log((span - 1) * 0.01 + 0.04),
            len(idx) / span,
            valid.mean(),
            begin,
            center,
            end,
            end - begin,
            center - (begin + end) / 2,
        ]
    )
    coarse = np.column_stack(
        [
            10 * np.log10(e / e.max()),
            centroid,
            spread,
            peak,
            entropy,
            ps.max(1),
            flux,
            best,
            ps[:, FREQ < 800].sum(1),
            ps[:, FREQ > 2000].sum(1),
        ]
    )
    prosody = np.r_[dur, pool(pitch[:, None]), pool(coarse)]
    logmel = np.log(ps @ TRI + 1e-7)
    cepstra = logmel @ DCT
    spectral = np.r_[prosody, pool(cepstra), logmel.mean(0), logmel.std(0)]
    return spectral


def tree_scores(v, weights):
    left, right = weights["left"], weights["right"]
    cut, feature = weights["cut"], weights["feature"]
    v = v.astype(np.float32)
    pos = weights["roots"].copy()
    for _ in range(256):
        live = left[pos] >= 0
        if not live.any():
            return weights["leaf"][pos].mean(0)
        at = pos[live]
        pos[live] = np.where(v[feature[at]] <= cut[at], left[at], right[at])
    raise ValueError("Invalid tree")


def upsample(x, factor):
    # Kaiser-windowed interpolation used by the frozen encoders during evaluation.
    taps = np.sinc(np.arange(-10 * factor, 10 * factor + 1) / factor)
    taps *= np.kaiser(len(taps), 5.0)
    high = np.zeros(factor * len(x))
    high[::factor] = x
    return np.convolve(high, taps * (factor / taps.sum()), mode="same")


def window(x, width, offset=0):
    start = (len(x) - width) // 2 + offset
    left = max(0, -start)
    return np.pad(x, (left, max(0, start + width - len(x))))[
        start + left : start + left + width
    ]


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError("Invalid embedding")
    return vector / length


class Encoders:
    def __init__(self, models):
        # The detector uses the public output. This second instance needs the
        # pooled embedding inside the pinned YAMNet graph, before AudioSet logits.
        self.yam = Interpreter(
            model_path=str(models / "yamnet.tflite"),
            num_threads=1,
            experimental_preserve_all_tensors=True,
            experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        self.yam.allocate_tensors()
        self.perch = Interpreter(
            model_path=str(models / "perch_v2_backbone.tflite"), num_threads=1
        )
        self.perch.allocate_tensors()
        self.inp = self.perch.get_input_details()[0]["index"]
        self.out = self.perch.get_output_details()[0]["index"]

    def encode(self, x):
        high = upsample(x, 2)
        high = (high * (0.25 / np.max(abs(high)))).astype(np.float32)
        frames = []
        for offset in (-3840, 0, 3840):
            self.yam.set_tensor(0, window(high, 15600, offset))
            self.yam.invoke()
            frames.append(self.yam.get_tensor(123)[0])
        yam = np.sqrt(np.maximum(0, np.mean(frames, axis=0).astype(float)))

        high = window(upsample(x, 4), 160000)
        high -= high.mean()
        peak = np.max(abs(high))
        if peak <= 1e-12:
            raise ValueError("Silent center")
        self.perch.set_tensor(self.inp, (high * (0.25 / peak)).astype(np.float32)[None])
        self.perch.invoke()
        perch = self.perch.get_tensor(self.out)[0].astype(float)
        return unit(yam), unit(perch), spectral(x)


class Voters:
    """One instance per analysis worker. Only the training script needs sklearn."""

    def __init__(self, models):
        self.encoder = Encoders(models)
        with np.load(models / "voters-v1.npz", allow_pickle=False) as data:
            if tuple(data["classes"]) != CONTEXTS:
                raise ValueError("Unexpected voting labels")
            self.weights = dict(data)

    def predict(self, samples, rate=16000):
        yam, perch, acoustic = self.encoder.encode(mono8(samples, rate))
        w = self.weights
        return {
            "yamnet": CONTEXTS[(yam @ w["yam_coef"] + w["yam_bias"]).argmax()],
            "perch": CONTEXTS[(perch @ w["perch_coef"] + w["perch_bias"]).argmax()],
            "acoustic": CONTEXTS[tree_scores(acoustic, w).argmax()],
        }
