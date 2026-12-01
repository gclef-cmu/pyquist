"""Sounddevice integration: device selection, ``play``, and ``record``.

The user's chosen input/output devices are persisted as JSON under
``CACHE_DIR / "device_defaults.json"`` and applied to ``sounddevice.default``
once at module import time.
"""

import json
import sys
import time
from typing import Any, Optional, Tuple, Union

import numpy as np
import tqdm

from .audio import Audio
from .env import in_browser, in_ipython_notebook
from .helper import db_to_amplitude
from .paths import CACHE_DIR

if in_browser():
    # PortAudio can't exist in WebAssembly. browseraudio's drop-in module
    # plays through the Web Audio API instead (Stream needs browseraudio>=0.4).
    try:
        import browseraudio.sounddevice as sd  # type: ignore[import-not-found]
    except ImportError:
        import sounddevice as sd
else:
    import sounddevice as sd

_DEFAULTS_PATH = CACHE_DIR / "device_defaults.json"

DeviceRef = Union[int, str]

# Peak ceiling applied by ``play(safe=True)`` and ``Stream(safe=True)``.
SAFE_PEAK_DBFS = -20.0


def set_input_device(
    device_id_or_name: Optional[DeviceRef] = None,
    *,
    update_default: bool = False,
) -> None:
    """Selects the input device for the current Python session.

    Args:
        device_id_or_name: Device index, or a substring of the device name.
            If ``None``, prompts the user interactively.
        update_default: If ``False`` (default), the change applies only to
            this Python session. If ``True``, the choice is also persisted
            to the cache and reapplied next time pyquist is imported. The
            ``pyquist devices`` CLI command is the usual way to update the
            persistent default.
    """
    if device_id_or_name is None:
        device_id, device_name = _prompt_device("input", update_default=update_default)
    else:
        device_id, device_name = _resolve_device(device_id_or_name, "input")
    _set_device_slot(0, device_id)
    if update_default:
        defaults = _load_defaults()
        defaults["input"] = device_name
        _save_defaults(defaults)


def set_output_device(
    device_id_or_name: Optional[DeviceRef] = None,
    *,
    update_default: bool = False,
) -> None:
    """Selects the output device for the current Python session.

    Args:
        device_id_or_name: Device index, or a substring of the device name.
            If ``None``, prompts the user interactively.
        update_default: If ``False`` (default), the change applies only to
            this Python session. If ``True``, the choice is also persisted
            to the cache and reapplied next time pyquist is imported. The
            ``pyquist devices`` CLI command is the usual way to update the
            persistent default.
    """
    if device_id_or_name is None:
        device_id, device_name = _prompt_device("output", update_default=update_default)
    else:
        device_id, device_name = _resolve_device(device_id_or_name, "output")
    _set_device_slot(1, device_id)
    if update_default:
        defaults = _load_defaults()
        defaults["output"] = device_name
        _save_defaults(defaults)


def list_devices(kind: Optional[str] = None) -> None:
    """Prints the available audio devices.

    Each device is listed with the ID to pass to :func:`set_input_device` /
    :func:`set_output_device`, and tagged ``[current]`` if it is selected for
    this session and ``[default]`` if it is the persisted default.

    Args:
        kind: ``"input"`` or ``"output"`` to list only that kind; ``None``
            (default) lists both.
    """
    if kind not in (None, "input", "output"):
        raise ValueError(f"kind must be 'input', 'output', or None, got {kind!r}.")
    for k in ("input", "output") if kind is None else (kind,):
        _print_devices(k)


def has_audio_device(kind: str = "output") -> bool:
    """Returns True if an audio device of this ``kind`` is available.

    Use it to guard anything that needs a real sound card, like
    :class:`~pyquist.Stream` or :func:`record`. It's False in a browser
    (Pyodide / JupyterLite), on Google Colab, and on headless machines such
    as CI runners, where querying the device raises instead.

    Args:
        kind: ``"input"`` or ``"output"`` (default).
    """
    if kind not in ("input", "output"):
        raise ValueError(f"kind must be 'input' or 'output', got {kind!r}.")
    if in_browser():
        return False
    try:
        device = sd.query_devices(kind=kind)
    except Exception:
        return False
    return device[f"max_{kind}_channels"] > 0


def play(
    audio: Audio,
    *,
    safe: bool = True,
    normalize: bool = False,
    force_sounddevice: bool = False,
) -> None:
    """Plays an Audio.

    In a Jupyter / IPython notebook this renders an inline player widget via
    :class:`IPython.display.Audio`. Outside a notebook (or when
    ``force_sounddevice=True``) it plays through the default output device
    via :mod:`sounddevice`.

    Args:
        audio: The audio to play. Must have a ``sample_rate``.
        safe: If True (default), limits the peak amplitude to
            :data:`SAFE_PEAK_DBFS` (-20 dBFS) before playback to protect ears
            against accidentally hot signals.
        normalize: If True, normalizes the audio to 0 dBFS before playback.
        force_sounddevice: If True, always use sounddevice playback, even
            when called from a notebook. Useful when you want the audio
            played through the OS audio output rather than as an inline
            player widget.

    Raises:
        ValueError: If ``audio.sample_rate`` is ``None``.
    """
    if audio.sample_rate is None:
        raise ValueError("sample_rate is None; cannot play audio.")

    # Copy up front so the caller's Audio is never touched, then do every
    # level adjustment in place on that copy.
    audio = audio.copy()
    if normalize:
        audio.normalize()
    audio.clip()
    if safe and audio.peak_amplitude > db_to_amplitude(SAFE_PEAK_DBFS):
        audio.normalize(peak_dbfs=SAFE_PEAK_DBFS)

    if not force_sounddevice and in_ipython_notebook():
        # Imported lazily so headless / non-notebook usage doesn't need IPython.
        from IPython.display import Audio as IPythonAudio, display  # type: ignore[import-not-found] # noqa: I001

        display(
            IPythonAudio(
                audio.samples.swapaxes(0, 1),
                rate=audio.sample_rate,
                normalize=False,
            )
        )
    else:
        sd.play(audio, audio.sample_rate)
        sd.wait()


def record(
    duration: float,
    *,
    progress_bar: bool = True,
    **kwargs: Any,
) -> Audio:
    """Records audio from the default input device.

    Args:
        duration: Recording length in seconds.
        progress_bar: Whether to display a tqdm progress bar.

    Returns:
        The recorded Audio at the input device's native sample rate.
    """

    # :mod:`sounddevice` is not available when running in browser, handle separately.
    if in_browser():
        return _record_in_browser(duration)

    device_info = sd.query_devices(sd.default.device[0])
    sample_rate = round(device_info["default_samplerate"])
    num_channels = device_info["max_input_channels"]
    samples = sd.rec(
        frames=int(duration * sample_rate),
        channels=num_channels,
        samplerate=sample_rate,
        dtype="float32",
        **kwargs,
    )
    if progress_bar:
        with tqdm.tqdm(total=100, desc="Recording") as pbar:
            for _ in range(100):
                pbar.update(1)
                time.sleep(duration / 100)
    sd.wait()
    return Audio(samples, sample_rate=sample_rate)


def _record_in_browser(duration: float) -> Audio:
    """Records via ``browseraudio`` (the Web Audio backend for :func:`record`).

    Returns an empty ``Audio`` that fills in once the user clicks Record (read it
    in a later cell); failures are printed to stderr.
    """
    try:
        import browseraudio
    except ImportError as e:
        raise RuntimeError(
            "In-browser recording needs the 'browseraudio' package — install "
            "pyquist[browser] (or `pip install browseraudio`)."
        ) from e

    recorder = browseraudio.record(duration)
    audio = Audio(np.zeros((1, 1), dtype=np.float32), sample_rate=None)

    def _fill(rec) -> None:
        audio.samples = rec.samples
        audio.sample_rate = rec.sample_rate

    # TODO: Figure out how to make this a synchronous, blocking call.
    recorder.on_result(_fill)
    recorder.on_error(
        lambda msg: print(f"In-browser recording failed: {msg}", file=sys.stderr)
    )
    return audio


def _resolve_device(device_id_or_name: DeviceRef, kind: str) -> Tuple[int, str]:
    """Resolves an int ID or name substring to a ``(device_id, device_name)`` pair.

    Args:
        device_id_or_name: Device index, or a substring of the device name.
        kind: ``"input"`` or ``"output"``.

    Raises:
        TypeError: if ``device_id_or_name`` is not int or str.
        ValueError: if the ID is out of range, has no channels of the given
            kind, or if the name matches zero or multiple devices.
    """
    devices = sd.query_devices()
    chan_key = f"max_{kind}_channels"

    if isinstance(device_id_or_name, bool) or not isinstance(
        device_id_or_name, (int, str)
    ):
        raise TypeError(
            f"device must be an int ID or str name, "
            f"got {type(device_id_or_name).__name__}."
        )

    if isinstance(device_id_or_name, int):
        if not 0 <= device_id_or_name < len(devices):
            raise ValueError(f"Device ID {device_id_or_name} out of range.")
        dev = devices[device_id_or_name]
        if dev[chan_key] == 0:
            raise ValueError(
                f"Device {device_id_or_name} ('{dev['name']}') has no {kind} channels."
            )
        return device_id_or_name, dev["name"]

    matches = [
        (i, dev["name"])
        for i, dev in enumerate(devices)
        if device_id_or_name in dev["name"] and dev[chan_key] > 0
    ]
    if not matches:
        raise ValueError(f"No {kind} device matches '{device_id_or_name}'.")
    if len(matches) > 1:
        names = ", ".join(name for _, name in matches)
        raise ValueError(
            f"Multiple {kind} devices match '{device_id_or_name}': {names}."
        )
    return matches[0]


def _prompt_device(kind: str, *, update_default: bool = False) -> Tuple[int, str]:
    """Interactively prompt the user to pick a device of the given kind.

    Each device in the listing is annotated with ``[current]`` if it is the
    one currently active in ``sd.default``, and ``[default]`` if it is the
    persisted default for this kind. The prompt phrasing reflects whether
    the choice will be persisted (``update_default=True``) or applied for
    this session only.
    """
    # Bail out cleanly if there are no devices of this kind — otherwise we'd
    # print an empty listing and ask the user to pick anyway.
    if not _print_devices(kind):
        raise RuntimeError(f"No {kind} devices are available on this machine.")

    label = f"default {kind}" if update_default else kind
    choice = input(f"Select {label} device (ID or name): ").strip()
    if choice.isdigit() or (choice.startswith("-") and choice[1:].isdigit()):
        return _resolve_device(int(choice), kind)
    return _resolve_device(choice, kind)


def _print_devices(kind: str) -> bool:
    """Prints the devices of the given kind, returning False if there are none."""
    devices = sd.query_devices()
    slot = 0 if kind == "input" else 1

    eligible = [
        (i, dev) for i, dev in enumerate(devices) if dev[f"max_{kind}_channels"] > 0
    ]
    if not eligible:
        print(f"No {kind} devices available.")
        return False

    current_id = sd.default.device[slot]

    # Resolve the persisted default name (if any) to its current device ID.
    default_id: Optional[int] = None
    default_name = _load_defaults().get(kind)
    if default_name is not None:
        try:
            default_id, _ = _resolve_device(default_name, kind)
        except (ValueError, TypeError):
            pass  # Cached default no longer resolvable; just don't tag it.

    print(f"Available {kind} devices:")
    for i, dev in eligible:
        tags = []
        if i == current_id:
            tags.append("current")
        if i == default_id:
            tags.append("default")
        suffix = f" [{', '.join(tags)}]" if tags else ""
        print(f"  {i}: {dev['name']}{suffix}")
    return True


def _set_device_slot(slot: int, device_id: int) -> None:
    """Updates one half of ``sd.default.device`` without disturbing the other."""
    current = list(sd.default.device)
    current[slot] = device_id
    sd.default.device = tuple(current)


def _load_defaults() -> dict:
    if not _DEFAULTS_PATH.exists():
        return {}
    try:
        with open(_DEFAULTS_PATH, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"warning: could not read device defaults cache: {e}", file=sys.stderr)
        return {}


def _save_defaults(defaults: dict) -> None:
    _DEFAULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_DEFAULTS_PATH, "w") as f:
        json.dump(defaults, f)


def _apply_persisted_defaults() -> None:
    """Applies cached input/output device choices to ``sd.default``.

    Called once at module import. Any failure (cached device no longer
    exists, audio backend uninitialized, no devices at all, ...) logs a
    warning to stderr and is skipped — module import must never fail just
    because audio is unavailable, since the rest of pyquist is still useful
    on a headless machine.
    """
    defaults = _load_defaults()
    for kind, slot in [("input", 0), ("output", 1)]:
        name = defaults.get(kind)
        if name is None:
            continue
        try:
            device_id, _ = _resolve_device(name, kind)
            _set_device_slot(slot, device_id)
        except Exception as e:
            print(
                f"warning: could not restore {kind} device {name!r}: {e} "
                f"To pick a different default, run `pyquist devices`. "
                f"To suppress this warning, delete {_DEFAULTS_PATH}.",
                file=sys.stderr,
            )


# ---------------------------------------------------------------------------
# Module init
# ---------------------------------------------------------------------------

_apply_persisted_defaults()
