# NeuralCodec

Install with `pip install .` and run `neuralcodec --help`. Tested locally on Windows with Python 3.12.9. The CLI exposes functions in `neuralcodec.api`. Use `neuralcodec COMMAND --help` for arguments. Commands include inspect train encode decode compress evaluate benchmark compare.

Run `python experiment.py > results.json` from a writable experiment directory containing the script after installation. This regenerates artifacts and may overwrite previous runs. See results.json for local measurements. CUDA memory counts PyTorch allocations only. Timings depend on hardware and include setup unless indicated.

## Residual vector quantization at 8 kHz

Download codec.pt from the release. Run `neuralcodec compress input.flac audio.nc` and `neuralcodec decode audio.nc output.wav`. Use the identical checkpoint for both. encode returns indices and writes a container. Inputs become mono or independent stereo channels at 8 kHz. Use small trusted files up to ten minutes. stream accepts equal hop tensors (hop divisible by stride) for an independent Hann overlap-add inference path. File compression uses independent 8192-sample blocks and may have boundary artifacts.

train starts with random convolution layers and alternates active stages. Use resume=True with the same model file to restore weights and AdamW. weights order is L1, MSE, spectral convergence, log magnitude and RVQ. The default uses gradient codebooks. ema=True uses moving averages of assigned centroids. For source, supply a WAV/FLAC folder or CSV/JSON rows with path and optional consistent speaker or source group IDs. split reserves hash bucket zero of five for evaluation. Paths are relative to working directory. Check split sizes before training.

## Binary specification

Little-endian header <4sIBQ16sHBB stores NC01, rate, channels, frame count after resampling, first 16 bytes of checkpoint SHA256, vocabulary size, stage count and stride. The payload orders channel, time (rounded up), then stage. Write ceil(log2 K) bits per code, least significant first, filling each byte from its high bit and zero padding the end. Append little-endian CRC32 over header and payload. CRC detects accidental damage only.

## Reproduction and limitations

Save [FSDD 7_jackson_0.wav](https://raw.githubusercontent.com/Jakobovski/free-spoken-digit-dataset/master/recordings/7_jackson_0.wav) as speech.wav before experiment.py. Credit [Jakobovski and FSDD contributors](https://github.com/Jakobovski/free-spoken-digit-dataset), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Speech derivatives generated locally are subject to that license. Release audio uses only the synthetic chirp. Use soundfile 0.14 with Opus support.

400 synthetic training updates. Compare assesses the default 64-code two-stage configuration. Rates include headers, PCM ratios use raw 16-bit samples and timings include model loading and disk access. Opus rates differ. One short speech clip reconstructed poorly. Waveform metrics do not establish listening quality.
