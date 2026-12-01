# `pyquist`

`pyquist` provides basic utilities for **low-level computer music programming in Python and NumPy**.

`pyquist` is **designed for learning** and is the teaching library for CMU's 15-322 Intro to Computer Music. Its primary purpose is to provide a _barebones foundation_ for working with audio in Python, e.g., allocating sample buffers, audio file decoding and playback. Accordingly, it intentionally lacks a lot of functionality found in full-fledged computer music programming frameworks, such as a rich collection of unit generators.

Want to try it without installing anything? [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gclef-cmu/pyquist/blob/main/examples/HelloPyquist.ipynb)

## Quick examples

```python
import numpy as np
import pyquist as pq

# A 1-second, 440 Hz sine wave at CD quality.
sr = 44100
t = np.arange(sr) / sr
audio = pq.Audio(0.5 * np.sin(2 * np.pi * 440 * t), sample_rate=sr)

pq.play(audio)        # play through default output (or notebook widget)
pq.plot(audio)        # waveform
pq.plot_spec(audio)   # spectrogram
```

**Loading and transforming**:

```python
from pyquist.paths import TEST_DATA_DIR

riff = pq.Audio.from_file(
    TEST_DATA_DIR / "388954__fullmetaljedi__blues-riff-in-g-nylon.wav"
)
clip = riff[5.0:8.0].resample(8000)   # 3 second slice
pq.play(clip)
```

**Slicing by samples or by seconds**

`int`s are sample numbers, `float`s are times in seconds*

```python
audio[10:100]         # samples 10 through 99 (90 samples)
audio[10.0:100.0]     # seconds 10 through 100, i.e. samples int(10.0 * sr) onward
audio[0.0:0.1] = 0.0  # silence the first 100 ms (writes work the same way)
audio[:2.5]           # first 2.5 seconds
audio[-1.0:]          # last second
audio[1.0:2.0, 0]     # left channel, one second in
```

**Symbolic scores and instruments**

Rendering a `Score` with a custom instrument. An instrument is called as `instrument(**event.kwargs)` — declare the kwargs you use and absorb the rest with `**kwargs`:

```python
from pyquist.score import Score, BasicMetronome
from pyquist.helper import pitch_to_frequency

def sine_instrument(pitch, duration, **kwargs):
    sr = 44100
    t = np.arange(int(duration * sr)) / sr
    freq = pitch_to_frequency(pitch)
    return pq.Audio(0.3 * np.sin(2 * np.pi * freq * t) * np.exp(-3 * t), sample_rate=sr)

score = Score([
    (0, {"pitch": 60, "duration": 0.5}),
    (1, {"pitch": 64, "duration": 0.5}),
    (2, {"pitch": 67, "duration": 0.5}),
])
pq.play(score.render(sine_instrument, metronome=BasicMetronome(bpm=120)))
```

Real-time audio with a `Stream`, which calls your function on each short block of audio as it plays. The callback fills `block` in place, at full scale: like `pq.play`, a stream is `safe=True` by default, which turns its output down to -20 dBFS.

```python
import time

class Sine:
    def __init__(self, frequency):
        self.frequency = frequency
        self.time = 0.0

    def callback(self, block):
        t = self.time + np.arange(len(block)) / block.sample_rate
        block.samples[:, 0] = np.sin(2 * np.pi * self.frequency * t)
        self.time += len(block) / block.sample_rate

with pq.Stream(Sine(440).callback):
    time.sleep(2.0)  # plays until the `with` block exits
```

With input channels, `block` arrives holding the microphone signal, so a callback that does nothing is a passthrough (use headphones): `pq.Stream(lambda block: None, num_input_channels=1)`.

For a guided walkthrough — visualization, MIDI parsing, scores, instruments, a real-time piano — open [`examples/HelloPyquist.ipynb`](examples/HelloPyquist.ipynb) or [run it in Colab](https://colab.research.google.com/github/gclef-cmu/pyquist/blob/main/examples/HelloPyquist.ipynb).

## Installation

Requires **Python 3.10 or later**.

### macOS

```sh
brew install python@3.10          # or 3.11, 3.12, 3.13
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pyquist
```

If `pq.play(...)` is silent, give Terminal (or your IDE) microphone/audio access in **System Settings → Privacy & Security → Microphone**.

### Linux

Install Python and the PortAudio system library that `sounddevice` wraps:

```sh
# Debian / Ubuntu
sudo apt install python3 python3-venv libportaudio2

# Fedora
sudo dnf install python3 python3-virtualenv portaudio

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pyquist
```

### Windows

Install [Python](https://www.python.org/downloads/) (3.10 or later, with "Add Python to PATH" checked), then open **Command Prompt**:

```bat
python -m venv .venv
.venv\Scripts\activate.bat
pip install --upgrade pyquist
```

### From source

For hacking on pyquist itself:

```sh
git clone https://github.com/gclef-cmu/pyquist.git
cd pyquist
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"
pre-commit install
```

### Pick default audio devices

Once installed, the `pyquist` CLI (also available as `pq`) lets you choose persistent default input/output devices (handy for laptops with multiple interfaces):

```sh
pyquist devices
pyquist play test
```

Or, from Python, for the current session only:

```python
pq.list_devices()
pq.set_output_device("Speakers")  # device ID, or part of its name
```

### Run notebooks

```sh
pip install jupyter ipykernel ipywidgets
python -m ipykernel install --user --name=pyquist --display-name "Pyquist"
cd examples
jupyter notebook
```

Then open [`HelloPyquist.ipynb`](examples/HelloPyquist.ipynb) and select the **Pyquist** kernel.

## Acknowledgements

Inspired in part by:

- [Nyquist](https://sourceforge.net/projects/nyquist/)
- [Tone.js](https://tonejs.github.io/)
- [JUCE](https://juce.com/)
