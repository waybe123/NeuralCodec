import torch as t
import numpy as np
import soundfile as sf
import hashlib
import zlib
import struct
import time
import csv
import json
import math
from pathlib import Path
from scipy.signal import resample_poly
from torch import nn
import matplotlib.pyplot as plt

RATE = 8000
HEADER = struct.Struct("<4sIBQ16sHBB")


def inspect(path):
    f = sf.info(path)
    return dict(
        rate=f.samplerate, frames=f.frames, channels=f.channels, format=f.format
    )


def audio(path, normalize=False):
    x, r = sf.read(path, dtype="float32", always_2d=True)
    if r != RATE:
        g = math.gcd(r, RATE)
        x = resample_poly(x, RATE // g, r // g, axis=0)
    if normalize:
        x = x / max(abs(x).max(), 1e-6)
    return t.from_numpy(x.T.copy())


def split(source):
    p = Path(source)
    if p.is_dir():
        rows = [
            dict(path=str(f))
            for f in sorted(p.rglob("*"))
            if f.suffix.lower() in (".wav", ".flac")
        ]
    elif p.suffix == ".json":
        rows = json.loads(p.read_text())
    else:
        with p.open(newline="") as f:
            rows = list(csv.DictReader(f))
    parts = [[], []]
    for row in rows:
        group = row.get("speaker") or row.get("source") or row["path"]
        parts[int(hashlib.sha256(group.encode()).hexdigest(), 16) % 5 == 0].append(
            row["path"]
        )
    return parts


def pack(ids, k: int):
    a = np.asarray(ids).flatten()
    if k < 2 or k > 65535 or np.any((a < 0) | (a >= k)) or a.dtype.kind not in "iu":
        raise ValueError("invalid index")
    return np.packbits(
        (a.astype(np.int64)[:, None] >> np.arange((k - 1).bit_length())) & 1
    ).tobytes()


def unpack(data, n, k):
    b = (k - 1).bit_length()
    if b < 1 or len(data) != (n * b + 7) // 8:
        raise ValueError("size")
    bits = np.unpackbits(np.frombuffer(data, np.uint8))
    ids = bits[: n * b].reshape(n, b) @ (1 << np.arange(b))
    if (ids >= k).any() or bits[n * b :].any():
        raise ValueError("bits")
    return ids


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(d, d, 3, padding=1), nn.SiLU(), nn.Conv1d(d, d, 1)
        )

    def forward(self, x):
        return x + self.block(x)


class Codec(nn.Module):
    def __init__(self, d=16, k=64, stages=2, stride=8, ema=False):
        super().__init__()
        if stride not in (2, 4, 8, 16) or not 2 <= k <= 65535 or not 1 <= stages <= 16:
            raise ValueError()
        self.stride = stride
        self.k = k
        self.ema = ema
        self.encoder = nn.Sequential(
            nn.Conv1d(1, d, stride * 2, stride, padding=stride // 2),
            Residual(d),
            nn.Conv1d(d, d, 1),
        )
        self.book = nn.Parameter(t.randn(stages, k, d) * 0.15, requires_grad=not ema)
        self.decoder = nn.Sequential(
            Residual(d),
            nn.ConvTranspose1d(d, 1, stride * 2, stride, padding=stride // 2),
            nn.Tanh(),
        )

    def quantize(self, x, stages):
        if not 1 <= stages <= len(self.book):
            raise ValueError("stage count")
        r = x.float()
        total = 0
        ids = []
        loss = 0
        for j in range(stages):
            b = self.book[j]
            idx = (
                t.cdist(r.detach().reshape(-1, r.size(-1)), b.detach())
                .argmin(-1)
                .view(r.shape[:-1])
            )
            q = b[idx]
            ids.append(idx)
            total = total + q
            loss = (
                loss
                + 0.25 * (r - q.detach()).square().mean()
                + (q - r.detach()).square().mean()
            )
            if self.ema and self.training:
                with t.no_grad():
                    sums = t.zeros_like(b).index_add_(0, idx.flatten(), r.flatten(0, 1))
                    counts = t.bincount(idx.flatten(), minlength=self.k)[:, None]
                    b.copy_(
                        t.where(
                            counts > 0, 0.95 * b + 0.05 * sums / counts.clamp_min(1), b
                        )
                    )
            r = r - q.detach()
        return x + (total - x).detach(), loss, t.stack(ids, -1)

    def forward(self, x, stages):
        z, loss, ids = self.quantize(self.encoder(x).transpose(1, 2), stages)
        return self.decoder(z.transpose(1, 2)), loss, ids


def spectral(x, y):
    losses = []
    for n in (64, 128, 256):
        a, b = [
            t.stft(
                z.float().squeeze(1),
                n,
                window=t.hann_window(n, device=x.device),
                return_complex=True,
            ).abs()
            for z in (x, y)
        ]
        losses.append(
            t.stack(
                [
                    (a - b).norm() / a.norm().clamp_min(1e-6),
                    ((a + 0.001).log() - (b + 0.001).log()).abs().mean(),
                ]
            )
        )
    return t.stack(losses).mean(0)


def train(
    steps=400,
    source=None,
    segment=1024,
    model="codec.pt",
    resume=False,
    device="cpu",
    d=16,
    k=64,
    stages=2,
    stride=8,
    ema=False,
    weights=(1, 1, 0.2, 0.1, 1),
):
    t.manual_seed(8)
    cfg = dict(d=d, k=k, stages=stages, stride=stride, ema=ema)
    state = t.load(model, weights_only=True, map_location="cpu") if resume else None
    if state:
        cfg = state["cfg"]
    m = Codec(**cfg).to(device)
    opt = t.optim.AdamW(m.parameters(), lr=0.003)
    if segment % m.stride or segment < 256:
        raise ValueError("segment")
    if state:
        m.load_state_dict(state["weights"])
        opt.load_state_dict(state["opt"])
        t.set_rng_state(state["rng"])
    files = split(source)[0] if source else None
    if source and not files:
        raise ValueError("empty train split")
    for i in range(steps):
        if files:
            x = audio(files[int(t.randint(len(files), ()))])
            start = int(t.randint(max(1, x.size(1) - segment + 1), ()))
            x = nn.functional.pad(
                x[:, start : start + segment], (0, max(0, segment - x.size(1)))
            )[:, None]
        else:
            f = t.randint(20, 130, (12, 1)) * 10
            u = t.arange(segment) / RATE
            x = (
                0.65 * t.sin(2 * t.pi * f * u + t.rand(12, 1) * 6)
                + 0.15 * t.sin(4 * t.pi * f * u)
            )[:, None]
        x = x.to(device)
        opt.zero_grad()
        with t.autocast(
            "cuda",
            dtype=t.bfloat16,
            enabled=device == "cuda" and t.cuda.is_bf16_supported(),
        ):
            y, q, _ = m(x, 1 + i % len(m.book))
        err = x - y
        sc, log = spectral(x, y)
        loss = sum(
            w * v
            for w, v in zip(
                weights,
                [err.abs().mean(), err.square().mean(), sc, log, q],
                strict=True,
            )
        )
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1)
        opt.step()
    t.save(
        dict(
            cfg=cfg, weights=m.state_dict(), opt=opt.state_dict(), rng=t.get_rng_state()
        ),
        model,
    )
    return float(loss.detach())


def load(model, device):
    state = t.load(model, map_location="cpu", weights_only=True)
    m = Codec(**state["cfg"])
    m.load_state_dict(state["weights"])
    return m.to(device).eval(), hashlib.sha256(Path(model).read_bytes()).digest()[:16]


@t.no_grad()
def encode(path, output="audio.nc", model="codec.pt", stages=2, device="cpu"):
    m, key = load(model, device)
    x = audio(path)
    c, n = x.shape
    if c not in (1, 2) or not 0 < n <= RATE * 600:
        raise ValueError("duration or channels")
    x = nn.functional.pad(x, (0, -n % m.stride))
    ids = t.cat(
        [
            m.quantize(m.encoder(z[:, None].to(device)).transpose(1, 2), stages)[
                2
            ].cpu()
            for z in x.split(8192, 1)
        ],
        1,
    ).numpy()
    data = HEADER.pack(b"NC01", RATE, c, n, key, m.k, stages, m.stride) + pack(ids, m.k)
    Path(output).write_bytes(data + struct.pack("<I", zlib.crc32(data)))
    return ids


def compress(path, output="audio.nc", **kwargs):
    encode(path, output, **kwargs)
    return Path(output).stat().st_size


@t.no_grad()
def decode(path="audio.nc", output="decoded.wav", model="codec.pt", device="cpu"):
    data = Path(path).read_bytes()
    if len(data) < HEADER.size + 4 or zlib.crc32(data[:-4]) != int.from_bytes(
        data[-4:], "little"
    ):
        raise ValueError("checksum")
    m, key = load(model, device)
    magic, r, c, n, h, k, s, u = HEADER.unpack_from(data)
    if (
        (magic, r, h, k, u) != (b"NC01", RATE, key, m.k, m.stride)
        or c not in (1, 2)
        or not 0 < n <= RATE * 600
        or not 1 <= s <= len(m.book)
    ):
        raise ValueError("incompatible header")
    ids = t.from_numpy(
        unpack(data[HEADER.size : -4], c * ((n + u - 1) // u) * s, k)
    ).reshape(c, -1, s)
    waves = []
    for chunk in ids.split(8192 // u, 1):
        z = sum(m.book[j, chunk[:, :, j].to(device)] for j in range(s))
        waves.append(m.decoder(z.transpose(1, 2)).cpu())
    sf.write(output, t.cat(waves, 2)[:, 0, :n].T.numpy(), r)
    return output


@t.no_grad()
def stream(blocks, m, stages=2):
    """Yield 50% overlap-add audio from equal non-overlapping [channels,hop] tensors."""
    prev = tail = None
    for block in blocks:
        if prev is None:
            prev = t.zeros_like(block)
            tail = prev
        y = m(t.cat([prev, block], 1)[:, None], stages)[0][:, 0]
        w = t.hann_window(y.shape[1], device=y.device)
        left, right = (y * w).chunk(2, 1)
        if prev is not tail:
            yield tail + left
        prev = block
        tail = right
    if prev is not None:
        y = m(t.cat([prev, t.zeros_like(prev)], 1)[:, None], stages)[0][:, 0]
        yield tail + (y * t.hann_window(y.shape[1], device=y.device)).chunk(2, 1)[0]


def evaluate(path, reconstructed, compressed):
    x = audio(path)
    y = audio(reconstructed)
    e = x - y
    sc, log = spectral(x[:, None], y[:, None])
    a = x - x.mean()
    b = y - y.mean()
    p = (a * b).sum() * a / (a.square().sum() + 1e-10)

    def db(u, v):
        return float(
            10 * t.log10((u.square().sum() + 1e-10) / (v.square().sum() + 1e-10))
        )

    size = Path(compressed).stat().st_size
    return dict(
        bytes=size,
        kbps=size * 8 * RATE / x.size(1) / 1000,
        ratio_pcm16=x.numel() * 2 / size,
        mse=float(e.square().mean()),
        snr=db(x, e),
        si_sdr=db(p, b - p),
        spectral_convergence=float(sc),
        log_spectral_mae=float(log),
        lsd_db=float(
            (
                (t.fft.rfft(x).abs() + 0.001).log10()
                - (t.fft.rfft(y).abs() + 0.001).log10()
            )
            .square()
            .mean()
            .sqrt()
            * 20
        ),
    )


def compare(path="original.wav", device="cpu"):
    out = {}
    duration = audio(path).size(1) / RATE
    for s in (1, 2):
        name = Path(path).stem + str(s)
        binary = name + ".nc"
        wav = name + ".wav"
        start = time.perf_counter()
        ids = encode(path, binary, stages=s, device=device)
        mid = time.perf_counter()
        decode(binary, wav, device=device)
        end = time.perf_counter()
        stats = []
        for j in range(s):
            p = np.bincount(ids[..., j].flatten(), minlength=64).astype(float)
            p /= p.sum()
            stats.append(
                dict(
                    dead=int((p == 0).sum()),
                    utilization=float((p > 0).mean()),
                    perplexity=float(np.exp(-(p * np.log(p + 1e-20)).sum())),
                )
            )
        out[s] = dict(
            **evaluate(path, wav, binary),
            encode_seconds=mid - start,
            decode_seconds=end - mid,
            rtf=(end - start) / duration,
            books=stats,
        )
    return out


def benchmark():
    dev = "cuda" if t.cuda.is_available() else "cpu"
    loss = train(device=dev)
    out = dict(last_loss=loss, checkpoint_bytes=Path("codec.pt").stat().st_size)
    u = np.arange(16000) / RATE
    sf.write("original.wav", 0.6 * np.sin(2 * np.pi * (273 * u + 157 * u * u)), RATE)
    for path in ["original.wav", "speech.wav"]:
        out[path] = {device: compare(path, device) for device in sorted({"cpu", dev})}
        ogg = path + ".ogg"
        sf.write(
            ogg, audio(path).T.numpy(), RATE, subtype="OPUS", compression_level=0.96
        )
        out[path]["opus"] = evaluate(path, ogg, ogg)
    fig, ax = plt.subplots(2, 2)
    for i, p in enumerate(["original.wav", "original2.wav"]):
        z = audio(p)[0].numpy()
        ax[i, 0].plot(z[:400])
        ax[i, 1].specgram(z, Fs=RATE)
    fig.tight_layout()
    fig.savefig("audio.png")
    plt.close(fig)
    return out
