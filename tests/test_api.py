from neuralcodec.api import Codec, train, compress, decode, pack, unpack, stream
import numpy as np
import pytest
import torch
import soundfile as sf


@pytest.mark.parametrize("k", [3, 64, 257])
def test_pack(k):
    a = np.arange(k)
    assert np.array_equal(unpack(pack(a, k), k, k), a)


def test_quantization():
    m = Codec(1, 2, 1)
    m.book.data.copy_(torch.tensor([[[0.0], [1.0]]]))
    x = torch.tensor([[[0.1], [0.7]]], requires_grad=True)
    z, _, ids = m.quantize(x, 1)
    assert ids.flatten().tolist() == [0, 1]
    z.sum().backward()
    assert torch.all(x.grad == 1)


def test_container(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    train(steps=1)
    sf.write("a.wav", np.zeros((521, 2)), 8000)
    compress("a.wav")
    assert sf.info(decode()).frames == 521
    train(steps=2, model="other.pt")
    with pytest.raises(ValueError):
        decode(model="other.pt")
    with open("audio.nc", "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        decode()


def test_stream():
    assert len(list(stream([torch.ones(1, 128)] * 3, Codec().eval()))) == 3


def test_ema():
    m = Codec(ema=True)
    before = m.book.detach().clone()
    m(torch.ones(1, 1, 128), 2)
    assert not torch.equal(m.book, before)
