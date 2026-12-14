#!/usr/bin/env python3
"""transcribe.py - Speech-to-Text transcriber.

Backends:
  * whisper - faster-whisper (CTranslate2) local inference, e.g. large-v3-turbo.
  * cohere  - Cohere Transcribe 2 through Hugging Face Transformers (CPU or GPU).

Supports multiple YouTube URLs, local audio files/folders/globs, and outputs SRT, TXT, and CSV.
"""

from __future__ import annotations

import argparse
import csv
import gc
import glob
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

# Map user-friendly Whisper model names to faster-whisper model identifiers.
MODEL_MAP = {
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "large-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "large-v3": "large-v3",
    "large-v2": "large-v2",
    "large": "large-v3",
    "medium": "medium",
    "small": "small",
    "base": "base",
    "tiny": "tiny",
}

# Cohere Transcribe 2 checkpoints, run locally through Transformers.
COHERE_MODEL_MAP = {
    "cohere-transcribe-2.0": "CohereLabs/cohere-transcribe-2.0",
    "cohere-transcribe-2.0-nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "cohere-2b": "CohereLabs/cohere-transcribe-2.0",
    "cohere-nano": "CohereLabs/cohere-transcribe-2.0-nano",
}
COHERE_DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0"
COHERE_LANGUAGES = {
    "ar", "de", "el", "en", "es", "fr", "it", "ja",
    "ko", "nl", "pl", "pt", "vi", "zh",
}
# Formats the Transformers audio loader (soundfile backend) can decode directly.
COHERE_NATIVE_EXTS = {".wav", ".flac", ".ogg", ".opus", ".mp3"}
SUPPORTED_AUDIO_EXTS = {
    ".ogg", ".wav", ".mp3", ".m4a", ".aac", ".flac", ".wma", ".opus",
    ".mp4", ".mkv", ".webm",
}
VALID_FORMATS = ("srt", "txt", "csv")

# Subtitle layout targets, roughly following Netflix/BBC/EBU guidance.
# Latin scripts use at most 42 columns per line; CJK uses 15 full-width
# characters per line (30 display columns).
LATIN_LINE_WIDTH = 42
CJK_LINE_WIDTH = 30
MAX_CUE_LINES = 2
MIN_CUE_DURATION = 0.85
MAX_CUE_DURATION = 6.5
MIN_CUE_GAP = 0.05
GAP_BRIDGE_THRESHOLD = 0.25
MAX_CPS_LATIN = 20.0
MAX_CPS_CJK = 9.0
MAX_CPS_BY_LANGUAGE = {"ja": 5.0, "zh": 8.0, "ko": 12.0}

# Unicode character classes for CJK-aware tokenization and layout.
_CJK_CHARS = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_HANGUL_CHARS = r"\uac00-\ud7af"
_FULLWIDTH_PUNCT_CHARS = r"\u3000-\u303f\uff00-\uffef"
_CLOSING_QUOTES_BRACKETS = (
    "\"'()[]{}\u201c\u201d\u2018\u2019"
    "\u300c\u300d\u300e\u300f\u3010\u3011\u3014\u3015\u3008\u3009\u300a\u300b"
)

# Han and kana do not use word spaces; Hangul uses wide glyphs with spaces.
_CJK_RE = re.compile(f"[{_CJK_CHARS}]")
_FULLWIDTH_PUNCT_RE = re.compile(f"[{_FULLWIDTH_PUNCT_CHARS}]")
_CJK_SCRIPT_RE = re.compile(f"[{_CJK_CHARS}{_HANGUL_CHARS}]")
_MIXED_CJK_TOKEN_RE = re.compile(
    f"[{_CJK_CHARS}]"
    f"|[{_FULLWIDTH_PUNCT_CHARS}]"
    rf"|[^\s{_CJK_CHARS}{_FULLWIDTH_PUNCT_CHARS}]+"
)
_SENTENCE_END_RE = re.compile(
    r"[.!?。！？…][\"')\]\u201d\u2019\u300d\u300f\u3011\u3015\u3009\u300b]*$"
)
_CLAUSE_END_RE = re.compile(r"[,;:—–]$")
_PUNCT_ONLY_RE = re.compile(r"^[\s.,!?;:%…—)\]}，。！？；：、）】」』]+$")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_ABBREVIATIONS = frozenset(
    {
        "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "mt.",
        "vs.", "etc.", "e.g.", "i.e.", "u.s.", "u.k.", "a.m.", "p.m.",
        "no.", "fig.", "al.", "approx.", "dept.", "est.", "inc.", "ltd.",
        "vol.", "ph.d.",
    }
)
_CLOSING_PUNCT = frozenset("、。，．！？：；）〕］｝〉》」』】…—")
_CJK_BREAK_AFTER = frozenset("、。，．！？：；…—")
_NO_SPACE_BEFORE = frozenset(".,!?;:%…—)]}，。！？；：、）】」』")
_NO_SPACE_AFTER = frozenset("([{（【「『")
_CONJUNCTIONS = frozenset(
    {
        "and", "but", "or", "because", "so", "if", "when", "while", "that",
        "which", "who", "whom", "whose", "although", "though", "unless",
        "until", "since", "as", "at", "by", "for", "from", "in", "into",
        "on", "with", "without",
    }
)
_NO_BREAK_AFTER = frozenset(
    {
        "the", "a", "an", "my", "your", "his", "her", "its", "our", "their",
        "this", "that", "these", "those", "not",
    }
)


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    segments: list[Segment]
    text: str
    language: str | None = None
    language_probability: float | None = None


@dataclass
class BackendHandles:
    engine: str
    task: str
    whisper_model: Any = None
    cohere_processor: Any = None
    cohere_model: Any = None


def _parse_span(raw_start: Any, raw_end: Any) -> tuple[float, float] | None:
    """Parse and validate a (start, end) timestamp pair; return None if invalid."""
    if raw_start is None or raw_end is None:
        return None
    try:
        start = float(raw_start)
        end = float(raw_end)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(start) and math.isfinite(end)):
        return None
    return max(0.0, start), max(0.0, end)


# ---------------------------------------------------------------------------
# Filenames and output writers
# ---------------------------------------------------------------------------


def sanitize_filename(name: str) -> str:
    """Sanitize a video title into a safe portable filename stem."""
    name = str(name or "")
    name = re.sub(r'[\\/*?:"<>|]', "", name)
    name = _CONTROL_RE.sub("", name)
    name = re.sub(r"\s+", " ", name).strip().strip(".")
    if not name or name in {".", ".."}:
        return "transcript"
    if name.split(".")[0].strip().upper() in _WINDOWS_RESERVED:
        name = "_" + name
    # Linux NAME_MAX is 255 bytes; leave room for ".srt"/".csv"/".txt".
    encoded = name.encode("utf-8")
    if len(encoded) > 200:
        name = encoded[:200].decode("utf-8", "ignore").rstrip(" .")
    return name or "transcript"


def _format_millis_srt(millis: int) -> str:
    """Format non-negative integer milliseconds into SRT HH:MM:SS,mmm."""
    millis = max(0, int(millis))
    hours = millis // 3600000
    millis %= 3600000
    minutes = millis // 60000
    millis %= 60000
    secs = millis // 1000
    millis %= 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds into SRT timestamp HH:MM:SS,mmm."""
    seconds = float(seconds)
    if not math.isfinite(seconds):
        seconds = 0.0
    return _format_millis_srt(max(0, round(seconds * 1000)))


def write_srt(segments: list[Any], filepath: str) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        number = 0
        for seg in segments:
            text = _sanitize_cue_text(seg.text)
            span = _parse_span(seg.start, seg.end)
            if not text or span is None:
                continue
            start, end = span
            start_ms = max(0, round(start * 1000))
            end_ms = max(start_ms + 1, round(end * 1000))
            number += 1
            f.write(
                f"{number}\n{_format_millis_srt(start_ms)} --> "
                f"{_format_millis_srt(end_ms)}\n{text}\n\n"
            )


def write_txt(text: str, filepath: str) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        if text:
            f.write(text.strip() + "\n")


def write_csv(segments: list[Any], filepath: str) -> None:
    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "text"])
        for seg in segments:
            text = _sanitize_plain_text(seg.text)
            span = _parse_span(seg.start, seg.end)
            if not text or span is None:
                continue
            start, end = span
            writer.writerow([round(start, 2), round(end, 2), text])


def write_outputs(
    result: Transcript,
    base_path: str,
    requested_formats: list[str],
) -> None:
    """Write all requested output formats for one transcript."""
    writers: dict[str, Callable[[str], None]] = {
        "srt": lambda path: write_srt(result.segments, path),
        "txt": lambda path: write_txt(result.text, path),
        "csv": lambda path: write_csv(result.segments, path),
    }
    for fmt in VALID_FORMATS:
        if fmt in requested_formats:
            out_path = f"{base_path}.{fmt}"
            writers[fmt](out_path)
            print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Input resolution, media probing, and diagnostics
# ---------------------------------------------------------------------------


def parse_urls(raw_urls: str) -> list[str]:
    """Parse comma, newline, or space separated URLs while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for line in raw_urls.replace(",", "\n").splitlines():
        for part in line.split():
            url = part.strip()
            if url.startswith(("http://", "https://")) and url not in seen:
                seen.add(url)
                result.append(url)
    return result


def download_audio(url: str, temp_dir: str) -> dict[str, str]:
    """Download audio from a YouTube URL using yt-dlp."""
    import yt_dlp

    ydl_opts = {
        "format": "ba/b",
        "outtmpl": os.path.join(temp_dir, "audio.%(ext)s"),
        "noplaylist": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": False,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True) or {}
        title = info.get("title", "audio")
        expected_wav = os.path.join(temp_dir, "audio.wav")
        if not os.path.exists(expected_wav):
            wav_files = sorted(f for f in os.listdir(temp_dir) if f.endswith(".wav"))
            if not wav_files:
                raise RuntimeError("yt-dlp did not produce a WAV file.")
            expected_wav = os.path.join(temp_dir, wav_files[0])
        return {"title": title, "audio_path": expected_wav}


def resolve_audio_files(path_expr: str) -> list[str]:
    """Resolve a path, glob, directory, or comma-separated list into audio files."""
    if not path_expr:
        return []
    # Treat an existing exact path as a single target so commas in filenames work.
    if os.path.exists(path_expr):
        parts = [path_expr]
    else:
        parts = [p.strip() for p in path_expr.replace("\n", ",").split(",") if p.strip()]

    files: list[str] = []
    for part in parts:
        if os.path.isdir(part):
            for root, _, filenames in os.walk(part):
                for filename in sorted(filenames):
                    if os.path.splitext(filename)[1].lower() in SUPPORTED_AUDIO_EXTS:
                        files.append(os.path.join(root, filename))
        else:
            matches = [m for m in sorted(glob.glob(part)) if os.path.isfile(m)]
            if matches:
                files.extend(matches)
            elif os.path.isfile(part):
                files.append(part)

    seen: set[str] = set()
    result: list[str] = []
    for filepath in files:
        key = os.path.normcase(os.path.abspath(filepath))
        if key not in seen:
            seen.add(key)
            result.append(filepath)
    return result


def normalize_language(language: str | None) -> str | None:
    """Treat empty values and 'auto' as automatic language detection."""
    if language is None:
        return None
    lang = language.strip().lower()
    return None if lang in ("", "auto") else lang


def filter_pending_audio_files(
    candidates: list[str],
    formats: list[str],
    output_root: str = "",
) -> list[str]:
    """Return candidates that are missing at least one requested output file."""
    expanded = list(VALID_FORMATS) if "all" in formats else [f.strip().lower() for f in formats if f.strip()]
    pending: list[str] = []
    for path in candidates:
        parent = os.path.dirname(path)
        stem = sanitize_filename(os.path.splitext(os.path.basename(path))[0])
        if output_root:
            rel_parent = os.path.splitdrive(parent)[1].lstrip("/\\")
            out_dir = os.path.join(output_root, rel_parent) if rel_parent else output_root
        else:
            out_dir = parent
        base = os.path.join(out_dir, stem) if out_dir else stem
        if not all(os.path.isfile(f"{base}.{fmt}") for fmt in expanded):
            pending.append(path)
    return pending


def resolve_cohere_model(model_arg: str, cohere_model_arg: str) -> str:
    """Resolve a Cohere model alias or Hugging Face repo id."""
    explicit = (cohere_model_arg or "").strip()
    if explicit:
        return COHERE_MODEL_MAP.get(explicit.lower(), explicit)

    fallback = (model_arg or "").strip()
    if fallback:
        key = fallback.lower()
        if key in COHERE_MODEL_MAP:
            return COHERE_MODEL_MAP[key]
        if "cohere" in key:
            return fallback
    return COHERE_DEFAULT_MODEL


def log_memory(stage: str) -> None:
    """Log process RSS and system memory so CI logs show pressure before an OOM kill."""
    parts = [f"[memory] {stage}"]
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts.append(f"rss={int(line.split()[1]) / 1048576:.2f}GB")
                    break
    except (OSError, ValueError, IndexError):
        pass
    try:
        values: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                key, _, rest = line.partition(":")
                values[key] = int(rest.split()[0])
        parts.append(f"available={values.get('MemAvailable', 0) / 1048576:.2f}GB")
        swap_used = values.get("SwapTotal", 0) - values.get("SwapFree", 0)
        parts.append(f"swap_used={swap_used / 1048576:.2f}GB")
    except (OSError, ValueError, IndexError):
        pass
    print(" ".join(parts), flush=True)


def get_cpu_flags() -> set[str]:
    """Return lowercase CPU feature flags from /proc/cpuinfo (Linux) or empty set."""
    flags: set[str] = set()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                key, _, value = line.partition(":")
                if key.strip().lower() in {"flags", "features"}:
                    flags.update(token.lower() for token in value.split())
    except OSError:
        pass
    return flags


def cpu_has_native_bf16(flags: set[str] | None = None) -> bool:
    """Return True when the CPU exposes hardware bfloat16 acceleration flags."""
    if flags is None:
        if platform.system() == "Darwin":
            try:
                res = subprocess.run(
                    ["sysctl", "-n", "hw.optional.arm.FEAT_BF16"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                return res.returncode == 0 and res.stdout.strip() == "1"
            except OSError:
                return False
        flags = get_cpu_flags()
    return bool(flags & {"amx_bf16", "avx512_bf16", "bf16"})


def resolve_cohere_dtype(
    dtype_name: str,
    device: str,
    bf16_supported: bool | None = None,
    cuda_bf16_supported: bool = True,
) -> str:
    """Resolve the Cohere dtype for the active CPU/GPU hardware."""
    dtype_key = (dtype_name or "auto").strip().lower()
    is_cpu = device.startswith("cpu")

    if dtype_key not in {"auto", "bfloat16", "float16", "float32"}:
        raise ValueError(f"Unsupported Cohere dtype: {dtype_name!r}")

    if dtype_key == "float16":
        if is_cpu:
            raise SystemExit("Error: --dtype float16 is only supported on GPU (e.g. --device cuda).")
        return "float16"

    detectable_cpu = platform.system() in {"Linux", "Darwin"}
    if bf16_supported is None and is_cpu and detectable_cpu:
        bf16_supported = cpu_has_native_bf16()

    if dtype_key == "auto":
        if not is_cpu:
            return "bfloat16" if cuda_bf16_supported else "float16"
        if bf16_supported is True:
            return "bfloat16"
        if bf16_supported is None:
            print(
                f"[cohere] Warning: unable to verify native CPU bfloat16 on {platform.system()}; "
                "using bfloat16 (pass --dtype float32 if slow).",
                flush=True,
            )
            return "bfloat16"
        raise SystemExit(
            "Error: CPU lacks native bfloat16 (avx512_bf16/amx_bf16/bf16); "
            "pass --dtype float32 to run on this CPU."
        )

    if dtype_key == "bfloat16":
        if is_cpu and bf16_supported is False:
            print(
                "[cohere] Warning: CPU lacks native bfloat16 (avx512_bf16/amx_bf16); "
                "bfloat16 inference may be extremely slow.",
                flush=True,
            )
        return "bfloat16"

    return "float32"


def log_runtime_info() -> None:
    """Log the host CPU and torch threading setup to explain slow CI runners."""
    cpu = ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.partition(":")[2].strip()
                    break
    except OSError:
        pass
    flags = get_cpu_flags()
    print(
        f"[runtime] python={platform.python_version()} platform={platform.platform()} "
        f"cpu={cpu or 'unknown'} native_bf16={cpu_has_native_bf16(flags)}",
        flush=True,
    )
    try:
        import torch

        print(
            f"[runtime] torch={torch.__version__} "
            f"cpu_count={os.cpu_count()} "
            f"threads={torch.get_num_threads()} "
            f"interop_threads={torch.get_num_interop_threads()} "
            f"mkldnn={torch.backends.mkldnn.is_available()}",
            flush=True,
        )
        print(
            f"[runtime] OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', '')} "
            f"MKL_NUM_THREADS={os.environ.get('MKL_NUM_THREADS', '')} "
            f"OPENBLAS_NUM_THREADS={os.environ.get('OPENBLAS_NUM_THREADS', '')}",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics must never abort transcription
        print(f"[runtime] torch info unavailable: {exc}", flush=True)


def prepare_audio_for_cohere(audio_path: str) -> tuple[str, str | None]:
    """Convert formats the Transformers audio loader cannot decode to 16 kHz mono WAV."""
    ext = os.path.splitext(audio_path)[1].lower()
    if ext in COHERE_NATIVE_EXTS:
        return audio_path, None

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"ffmpeg is required to convert '{ext}' audio for the Cohere backend."
        )

    fd, tmp_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-i", audio_path,
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                tmp_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as exc:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        detail = exc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg failed to convert {audio_path}: {detail}") from exc
    return tmp_path, tmp_path


def get_audio_duration(path: str) -> float:
    """Best-effort audio duration in seconds."""
    try:
        import soundfile as sf

        duration = float(sf.info(path).duration)
        if math.isfinite(duration) and duration > 0:
            return duration
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    try:
        import torchaudio

        info = torchaudio.info(path)
        duration = float(info.num_frames) / float(info.sample_rate)
        if math.isfinite(duration) and duration > 0:
            return duration
    except (ImportError, OSError, RuntimeError, ValueError, ZeroDivisionError):
        pass
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            completed = subprocess.run(
                [
                    ffprobe,
                    "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    path,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
            duration = float(completed.stdout.strip())
            if math.isfinite(duration) and duration > 0:
                return duration
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return 0.0


# ---------------------------------------------------------------------------
# Subtitle script detection, tokenization, wrapping, and splitting
# ---------------------------------------------------------------------------


def _has_unspaced_cjk(text: str) -> bool:
    """Return True for Han/kana text, which does not use word spaces."""
    return bool(_CJK_RE.search(text))


def _is_cjk_boundary_char(ch: str) -> bool:
    """Return True for Han/kana or full-width punctuation that needs no ASCII space."""
    return bool(ch) and bool(_CJK_RE.match(ch) or _FULLWIDTH_PUNCT_RE.match(ch))


def _is_cjk_text(texts: list[str]) -> bool:
    """Detect CJK scripts (including Hangul) by counting letters only."""
    text = "".join(texts)
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    cjk = sum(1 for c in letters if _CJK_SCRIPT_RE.match(c))
    return cjk / len(letters) > 0.5


def _is_cjk_language(language: str | None, texts: list[str]) -> bool:
    """Return True when the CJK layout rules should be used for this text."""
    text = "".join(texts)
    if _is_cjk_text(texts):
        return True
    # Numbers/punctuation carry no script information; follow the requested
    # language. A cue with any non-CJK letters (Latin, Cyrillic, Greek, ...)
    # always uses the Latin budget, even if the user forced a CJK language.
    has_non_cjk_letter = any(
        ch.isalpha() and not _CJK_SCRIPT_RE.match(ch) for ch in text
    )
    if not has_non_cjk_letter:
        return (language or "").strip().lower() in ("zh", "ja", "ko")
    return False


def _use_cjk_layout(language: str | None, text: str) -> bool:
    return _is_cjk_language(language, [text])


def _line_width_for(language: str | None, text: str) -> int:
    return CJK_LINE_WIDTH if _use_cjk_layout(language, text) else LATIN_LINE_WIDTH


def _char_width(char: str) -> int:
    """Display columns for one character (East Asian Wide/Fullwidth = 2)."""
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def _visual_width(text: str) -> int:
    """Approximate display columns; CJK and Hangul are twice as wide."""
    return sum(_char_width(ch) for ch in text)


def _sanitize_text(text: str) -> str:
    """Collapse whitespace and control characters into one safe line."""
    text = str(text or "")
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = text.replace("\t", " ").replace("\u00a0", " ").replace("\u200b", "")
    text = _CONTROL_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def _sanitize_plain_text(text: str) -> str:
    """Sanitize text for CSV/TXT without SRT markup escaping or CJK spaces."""
    lines = [line for line in (_sanitize_text(ln) for ln in str(text or "").splitlines()) if line]
    if not lines:
        return ""
    if len(lines) == 1:
        return lines[0]
    # Rejoin wrapped cues without an artificial space across CJK boundaries.
    cjk_unspaced = _is_cjk_text(lines) and _has_unspaced_cjk("".join(lines))
    return _join_words(lines, cjk=cjk_unspaced)


def _sanitize_cue_text(text: str) -> str:
    """Sanitize SRT cue text, escaping angle brackets and keeping 2 lines."""
    lines = [
        _sanitize_text(line).replace("<", "\u2039").replace(">", "\u203a")
        for line in str(text or "").splitlines()
    ]
    lines = [line for line in lines if line][:MAX_CUE_LINES]
    return "\n".join(lines)


def _has_sentence_end(text: str) -> bool:
    """Sentence-end check that ignores abbreviations, initials, and list numbers."""
    token = text.strip()
    if not token or not _SENTENCE_END_RE.search(token):
        return False
    words = token.split()
    last_word = (words[-1] if words else token).strip(_CLOSING_QUOTES_BRACKETS)
    # Extract the trailing Latin/numeric token so mixed CJK like "彼はU.S." is checked.
    latin_match = re.search(r"([A-Za-z0-9.]+)$", last_word)
    candidate = latin_match.group(1) if latin_match else last_word
    if candidate.lower() in _ABBREVIATIONS:
        return False
    # "A.", "J.", "U.S.", "Ph.D." and similar are not sentence ends.
    if re.fullmatch(r"(?:[A-Za-z]\.){1,4}", candidate):
        return False
    # Standalone numbered list markers ("1.", "2.") are not sentence ends,
    # whereas "We launched in 2026." is a real sentence end.
    return not (len(words) == 1 and re.fullmatch(r"\d{1,3}\.", candidate))


def _join_words(texts: list[str], *, cjk: bool | None = None) -> str:
    """Join word tokens, omitting spaces only across CJK boundaries."""
    parts = [t.strip() for t in texts if t and t.strip()]
    if not parts:
        return ""
    if cjk is None:
        cjk = _has_unspaced_cjk("".join(parts))
    if not cjk:
        return " ".join(parts)

    result = parts[0]
    for part in parts[1:]:
        prev = result[-1] if result else ""
        first = part[0] if part else ""
        if (
            first in _NO_SPACE_BEFORE
            or prev in _NO_SPACE_AFTER
            or _is_cjk_boundary_char(prev)
            or _is_cjk_boundary_char(first)
        ):
            result += part
        else:
            # Keep spaces between two Latin tokens embedded in CJK text.
            result += " " + part
    return result


def _tokenize(text: str, *, unspaced_cjk: bool | None = None) -> tuple[list[str], str]:
    """Split text into tokens and return (tokens, separator)."""
    if unspaced_cjk is None:
        unspaced_cjk = _has_unspaced_cjk(text)
    if unspaced_cjk:
        return _MIXED_CJK_TOKEN_RE.findall(text), ""
    return text.split(), " "


def _join_tokens(tokens: list[str], separator: str) -> str:
    if separator == "":
        return _join_words(tokens, cjk=True)
    return separator.join(tokens)


def _char_prefix_at_width(text: str, limit: int) -> int:
    """Return the number of characters that fit within a visual-width budget."""
    width = 0
    for index, char in enumerate(text):
        char_width = _char_width(char)
        if width + char_width > limit:
            return max(1, index)
        width += char_width
    return len(text)


def _best_two_line_split(
    tokens: list[str],
    separator: str,
    budget: int,
    penalty_fn: Callable[[int, int, int, str], float | None],
) -> tuple[str, str] | None:
    """Find the lowest-cost 2-line split where both lines fit within budget."""
    best_score: float | None = None
    best_pair: tuple[str, str] | None = None
    for index in range(1, len(tokens)):
        left_text = _join_tokens(tokens[:index], separator)
        right_text = _join_tokens(tokens[index:], separator)
        left = _visual_width(left_text)
        right = _visual_width(right_text)
        if left > budget or right > budget:
            continue
        penalty = penalty_fn(index, left, right, right_text)
        if penalty is None:
            continue
        score = abs(left - right) + penalty
        if best_score is None or score < best_score:
            best_score = score
            best_pair = (left_text, right_text)
    return best_pair


def _wrap_cjk_text(text: str, budget: int) -> str:
    """Wrap mixed CJK text at a natural token break near the middle."""
    text = _sanitize_text(text)
    if _visual_width(text) <= budget:
        return text
    tokens, separator = _tokenize(text)
    if len(tokens) < 2:
        return text

    def penalty(index: int, left: int, right: int, right_text: str) -> float | None:
        if right_text and right_text[0] in _CLOSING_PUNCT:
            return None
        cost = 0.0
        previous = tokens[index - 1]
        if previous and previous[-1] in _CJK_BREAK_AFTER:
            cost -= 8.0
        elif _CLAUSE_END_RE.search(previous) or _SENTENCE_END_RE.search(previous):
            cost -= 6.0
        if left < budget / 3:
            cost += 6.0
        if right < budget / 3:
            cost += 6.0
        return cost

    pair = _best_two_line_split(tokens, separator, budget, penalty)
    if pair is None:
        cut = _char_prefix_at_width(text, budget)
        if cut <= 0 or cut >= len(text):
            return text
        return text[:cut].rstrip() + "\n" + text[cut:].lstrip()
    return f"{pair[0]}\n{pair[1]}"


def _wrap_words(text: str, budget: int) -> str:
    """Balance a spaced-script cue over two lines, preferring clause breaks."""
    tokens = text.split()
    if len(tokens) < 2:
        return text

    def penalty(index: int, left: int, right: int, _right_text: str) -> float:
        cost = 0.0
        prev_raw = tokens[index - 1]
        if _CLAUSE_END_RE.search(prev_raw) or _SENTENCE_END_RE.search(prev_raw):
            cost -= 8.0
        prev_word = prev_raw.strip(".,!?;:\"'()[]{}，。！？；：、").lower()
        if prev_word in _NO_BREAK_AFTER:
            cost += 12.0
        next_word = tokens[index].strip(".,!?;:\"'()[]{}，。！？；：、").lower()
        if next_word in _CONJUNCTIONS:
            cost -= 4.0
        if index == 1 and len(tokens) > 2:
            cost += 15.0
        if index == len(tokens) - 1 and len(tokens) > 2:
            cost += 25.0
        if left > right:
            cost += 2.0
        return cost

    pair = _best_two_line_split(tokens, " ", budget, penalty)
    if pair is not None:
        return f"{pair[0]}\n{pair[1]}"

    # Fallback when no balanced split fits within budget.
    lines: list[str] = []
    current = ""
    for token in tokens:
        candidate = token if not current else f"{current} {token}"
        if current and _visual_width(candidate) > budget:
            lines.append(current)
            current = token
        else:
            current = candidate
    if current:
        lines.append(current)
    if len(lines) <= 2:
        return "\n".join(lines)
    return lines[0] + "\n" + " ".join(lines[1:])


def _wrap_text(text: str, language: str | None) -> str:
    """Wrap one cue to at most two display lines."""
    text = _sanitize_text(text)
    if not text:
        return ""
    budget = _line_width_for(language, text)
    if _visual_width(text) <= budget:
        return text
    if _use_cjk_layout(language, text) and _has_unspaced_cjk(text):
        return _wrap_cjk_text(text, budget)
    return _wrap_words(text, budget)


def _fits_two_lines(text: str, language: str | None) -> bool:
    """Return True when text can be wrapped into two lines within budget."""
    text = _sanitize_text(text)
    if not text:
        return True
    budget = _line_width_for(language, text)
    if _visual_width(text) <= budget:
        return True
    wrapped = _wrap_text(text, language)
    return all(_visual_width(line) <= budget for line in wrapped.split("\n"))


def _sentence_units(text: str, language: str | None = None) -> list[str]:
    """Split text at sentence-ending punctuation, preserving abbreviations."""
    text = _sanitize_text(text)
    if not text:
        return []
    unspaced = _use_cjk_layout(language, text) and _has_unspaced_cjk(text)
    tokens, separator = _tokenize(text, unspaced_cjk=unspaced)
    units: list[str] = []
    current: list[str] = []
    for token in tokens:
        current.append(token)
        joined = _join_tokens(current, separator)
        if _has_sentence_end(joined):
            units.append(joined)
            current = []
    if current:
        units.append(_join_tokens(current, separator))
    return [unit for unit in units if unit]


def _split_text_evenly(
    text: str,
    count: int,
    language: str | None = None,
) -> list[str]:
    """Split text into roughly equal-width parts, used for long-duration cues."""
    text = _sanitize_text(text)
    if not text or count <= 1:
        return [text] if text else []
    unspaced = _use_cjk_layout(language, text) and _has_unspaced_cjk(text)
    tokens, separator = _tokenize(text, unspaced_cjk=unspaced)
    target = _visual_width(text) / count
    parts: list[str] = []
    current: list[str] = []

    for token in tokens:
        if current and len(parts) < count - 1:
            candidate = _join_tokens([*current, token], separator)
            if _visual_width(candidate) > target:
                parts.append(_join_tokens(current, separator))
                current = []
        current.append(token)

    if current:
        parts.append(_join_tokens(current, separator))
    return [part for part in parts if part]


def _pack_chunks(
    chunks: list[str],
    fits: Callable[[str], bool],
) -> list[str]:
    """Greedily pack consecutive chunks while they still fit one cue."""
    packed: list[str] = []
    current = ""
    for chunk in chunks:
        if not current:
            current = chunk
            continue
        candidate = _join_words([current, chunk])
        if fits(candidate):
            current = candidate
        else:
            packed.append(current)
            current = chunk
    if current:
        packed.append(current)
    return packed


def _hard_split_to_line_limit(
    part: str,
    hard_line_limit: int,
    language: str | None = None,
) -> list[str]:
    """Split an oversized cue at word boundaries first, hard-cutting only oversized tokens."""
    unspaced = _use_cjk_layout(language, part) and _has_unspaced_cjk(part)
    tokens, separator = _tokenize(part, unspaced_cjk=unspaced)
    lines: list[str] = []
    current: list[str] = []

    for token in tokens:
        if current:
            candidate = _join_tokens([*current, token], separator)
            if _visual_width(candidate) <= hard_line_limit:
                current.append(token)
                continue
            lines.append(_join_tokens(current, separator))
            current = []

        remaining = token
        while _visual_width(remaining) > hard_line_limit:
            cut = _char_prefix_at_width(remaining, hard_line_limit)
            if cut <= 0:
                break
            chunk = remaining[:cut].strip()
            if chunk:
                lines.append(chunk)
            remaining = remaining[cut:].strip()
        if remaining:
            current.append(remaining)

    if current:
        lines.append(_join_tokens(current, separator))
    return [line for line in lines if line]


def _split_text_for_cues(
    text: str,
    language: str | None,
    max_width: int | None = None,
) -> list[str]:
    """Split text into chunks that fit a two-line cue, keeping words intact."""
    text = _sanitize_text(text)
    if not text:
        return []
    line_width = _line_width_for(language, text)
    limit = max_width or line_width * MAX_CUE_LINES
    hard_line_limit = min(line_width, limit)

    def fits(candidate: str) -> bool:
        return _visual_width(candidate) <= limit and _fits_two_lines(candidate, language)

    if fits(text):
        return [text]

    # Preserve sentence boundaries first: pack consecutive short complete
    # sentences together, but keep split oversized sentences separate.
    units = _sentence_units(text, language)
    if len(units) > 1:
        packed_units: list[str] = []
        short_buf: list[str] = []
        for unit in units:
            if fits(unit):
                short_buf.append(unit)
            else:
                if short_buf:
                    packed_units.extend(_pack_chunks(short_buf, fits))
                    short_buf.clear()
                packed_units.extend(_split_text_for_cues(unit, language, max_width=limit))
        if short_buf:
            packed_units.extend(_pack_chunks(short_buf, fits))
        return packed_units

    unspaced = _use_cjk_layout(language, text) and _has_unspaced_cjk(text)
    tokens, separator = _tokenize(text, unspaced_cjk=unspaced)
    total = _visual_width(text)
    part_count = max(2, math.ceil(total / limit))
    target = total / part_count
    parts: list[str] = []
    current: list[str] = []

    for token in tokens:
        candidate = _join_tokens([*current, token], separator) if current else token
        current_width = _visual_width(_join_tokens(current, separator)) if current else 0
        if current and (_visual_width(candidate) > limit or current_width >= target):
            parts.append(_join_tokens(current, separator))
            current = []

        while _visual_width(token) > limit:
            cut = _char_prefix_at_width(token, limit)
            if cut <= 0:
                break
            if current:
                parts.append(_join_tokens(current, separator))
                current = []
            parts.append(token[:cut])
            token = token[cut:]
        if token:
            current.append(token)

    if current:
        parts.append(_join_tokens(current, separator))

    # Avoid leaving a tiny orphan tail when it can fit cleanly in the previous cue.
    while len(parts) > 1 and _visual_width(parts[-1]) < line_width / 2:
        combined = _join_tokens([parts[-2], parts[-1]], separator)
        if fits(combined):
            parts[-2:] = [combined]
        else:
            break

    refined: list[str] = []
    for part in parts:
        if fits(part):
            refined.append(part)
        else:
            refined.extend(_split_text_evenly(part, 2, language))

    final: list[str] = []
    for part in refined:
        part = part.strip()
        if not part:
            continue
        if fits(part):
            final.append(part)
        else:
            final.extend(_hard_split_to_line_limit(part, hard_line_limit, language))
    return final


# ---------------------------------------------------------------------------
# Segment construction and broadcast-style normalization
# ---------------------------------------------------------------------------


def segments_from_text(
    text: str,
    duration: float,
    language: str | None,
) -> list[Segment]:
    """Build watchable cues from text without word timestamps."""
    text = _sanitize_text(text)
    if not text:
        return []
    parts: list[str] = []
    for unit in _sentence_units(text, language):
        parts.extend(_split_text_for_cues(unit, language))
    if not parts:
        return []
    if not math.isfinite(duration) or duration <= 0:
        return [
            Segment(index * 3.0, index * 3.0 + 2.9, part)
            for index, part in enumerate(parts)
        ]

    total_width = sum(_visual_width(part) for part in parts) or 1
    cues: list[Segment] = []
    cursor = 0.0
    for index, part in enumerate(parts):
        share = duration * _visual_width(part) / total_width
        start = cursor
        end = duration if index == len(parts) - 1 else min(duration, cursor + share)
        cursor = end
        cues.append(Segment(start, end, part))
    return cues


def _prepare_segments(
    segments: list[Segment],
    language: str | None,
    audio_duration: float = 0.0,
) -> tuple[list[Segment], int]:
    """Validate timestamps and split oversized cues proportionally."""
    validated: list[Segment] = []
    invalid_inputs = 0

    for seg in segments:
        text = _sanitize_text(seg.text)
        if not text:
            continue
        span = _parse_span(seg.start, seg.end)
        if span is None:
            invalid_inputs += 1
            continue
        start, end = span
        if end < start:
            start, end = end, start
        validated.append(Segment(start, end, text))

    validated.sort(key=lambda s: (s.start, s.end))
    prepared: list[Segment] = []

    for idx, seg in enumerate(validated):
        start, end, text = seg.start, seg.end, seg.text
        duration = end - start

        line_width = _line_width_for(language, text)
        text_parts = _split_text_for_cues(text, language)
        count = len(text_parts)

        # Only force-split a cue for duration when there is enough text for
        # each part to be readable; otherwise let the duration cap trim it.
        if duration > MAX_CUE_DURATION + 1e-6:
            desired_count = math.ceil(duration / MAX_CUE_DURATION)
            sentence_count = len(_sentence_units(text, language)) or 1
            width_capacity = max(1, _visual_width(text) // max(10, line_width // 2))
            max_sensible = max(1, sentence_count, width_capacity)
            count = max(count, min(desired_count, max_sensible))

        if count <= 1:
            prepared.append(Segment(start, end, text))
            continue

        parts = text_parts
        if len(parts) < count:
            sentence_parts: list[str] = []
            for unit in _sentence_units(text, language):
                sentence_parts.extend(_split_text_for_cues(unit, language))
            parts = (
                sentence_parts
                if len(sentence_parts) > len(parts)
                else _split_text_evenly(text, count, language)
            )
        if len(parts) <= 1:
            prepared.append(Segment(start, end, text))
            continue

        effective_end = end
        min_group_span = len(parts) * MIN_CUE_DURATION + (len(parts) - 1) * MIN_CUE_GAP
        if duration < min_group_span:
            if idx + 1 < len(validated):
                ceiling = max(end, validated[idx + 1].start - MIN_CUE_GAP)
            else:
                ceiling = max(end, start + len(parts) * max(MIN_CUE_DURATION, 2.0))
            if audio_duration > start:
                ceiling = min(ceiling, audio_duration)
            effective_end = max(end, min(ceiling, start + len(parts) * MAX_CUE_DURATION))

        effective_duration = effective_end - start
        widths = [_visual_width(part) or 1 for part in parts]
        total_width = sum(widths)
        gap_total = MIN_CUE_GAP * (len(parts) - 1)
        if effective_duration > gap_total + 0.005 * len(parts):
            usable = effective_duration - gap_total
            cursor = start
            for index, (part, part_width) in enumerate(zip(parts, widths)):
                part_start = cursor
                part_end = (
                    effective_end
                    if index == len(parts) - 1
                    else cursor + usable * part_width / total_width
                )
                prepared.append(Segment(part_start, part_end, part))
                cursor = part_end + MIN_CUE_GAP
        else:
            cursor = start
            for index, (part, part_width) in enumerate(zip(parts, widths)):
                part_start = cursor
                part_end = (
                    effective_end
                    if index == len(parts) - 1
                    else cursor + effective_duration * part_width / total_width
                )
                prepared.append(Segment(part_start, part_end, part))
                cursor = part_end

    return prepared, invalid_inputs


def _merge_micro_cues(cues: list[Segment], language: str | None) -> list[Segment]:
    """Merge short flashing fragments into a neighbor."""
    if len(cues) < 2:
        return cues

    def try_merge(first: Segment, second: Segment, short_duration: float) -> Segment | None:
        gap = second.start - first.end
        first_text = _sanitize_text(first.text)
        second_text = _sanitize_text(second.text)
        if _has_sentence_end(first_text) and short_duration >= 0.5:
            return None
        combined = _join_words([first_text, second_text])
        if not (_use_cjk_layout(language, combined) and _has_unspaced_cjk(combined)):
            combined = _join_words([first_text, second_text], cjk=False)
        combined_end = max(first.end, second.end)
        if (
            -MIN_CUE_GAP <= gap <= GAP_BRIDGE_THRESHOLD
            and combined_end - first.start <= MAX_CUE_DURATION
            and _fits_two_lines(combined, language)
        ):
            return Segment(first.start, combined_end, combined)
        return None

    result: list[Segment] = []
    index = 0
    while index < len(cues):
        cue = cues[index]
        cue_dur = cue.end - cue.start
        is_tiny = cue_dur < MIN_CUE_DURATION - 1e-6

        if is_tiny and index + 1 < len(cues):
            merged = try_merge(cue, cues[index + 1], cue_dur)
            if merged is not None:
                result.append(merged)
                index += 2
                continue

        if is_tiny and result:
            merged = try_merge(result[-1], cue, cue_dur)
            if merged is not None:
                result[-1] = merged
                index += 1
                continue

        result.append(cue)
        index += 1
    return result


def _resolve_overlaps(cues: list[Segment]) -> None:
    """Enforce strict monotonicity and MIN_CUE_GAP without cascading delays."""
    if not cues:
        return
    cues[0].end = max(cues[0].end, cues[0].start + 0.001)
    for index in range(1, len(cues)):
        previous = cues[index - 1]
        cue = cues[index]
        if cue.start < previous.end + MIN_CUE_GAP:
            trim_to = cue.start - MIN_CUE_GAP
            if trim_to > previous.start + 0.001:
                previous.end = trim_to
            else:
                # Simultaneous or swallowed overlap: split the shared span
                # instead of letting one cue crush subsequent cues.
                span_end = min(previous.end, max(cue.end, cue.start + MIN_CUE_DURATION))
                if span_end - previous.start > MIN_CUE_GAP + 0.002:
                    midpoint = (previous.start + span_end) / 2.0
                    previous.end = max(previous.start + 0.001, midpoint - MIN_CUE_GAP / 2.0)
                cue.start = previous.end + MIN_CUE_GAP
        cue.end = max(cue.end, cue.start + 0.001)


def _bridge_small_gaps(cues: list[Segment]) -> None:
    """Close brief inter-cue flickers while keeping real pauses visible."""
    for index in range(len(cues) - 1):
        gap = cues[index + 1].start - cues[index].end
        if MIN_CUE_GAP < gap < GAP_BRIDGE_THRESHOLD:
            cues[index].end = cues[index + 1].start - MIN_CUE_GAP


def _max_cps_for(language: str | None, text: str) -> float:
    """Return reading-speed CPS budget for Latin, zh, ja, or ko."""
    if not _use_cjk_layout(language, text):
        return MAX_CPS_LATIN
    lang = (language or "").strip().lower()
    if lang in MAX_CPS_BY_LANGUAGE:
        return MAX_CPS_BY_LANGUAGE[lang]
    if any("\uac00" <= ch <= "\ud7af" for ch in text):
        return MAX_CPS_BY_LANGUAGE["ko"]
    if any("\u3040" <= ch <= "\u30ff" for ch in text):
        return MAX_CPS_BY_LANGUAGE["ja"]
    return MAX_CPS_BY_LANGUAGE["zh"]


def _extend_into_silence(
    cues: list[Segment],
    language: str | None,
    audio_duration: float,
) -> None:
    """Extend cue tails into available silence without shifting cue starts."""
    for index, cue in enumerate(cues):
        cue.end = max(cue.end, cue.start + 0.001)
        cap = cue.start + MAX_CUE_DURATION
        if index + 1 < len(cues):
            cap = min(cap, cues[index + 1].start - MIN_CUE_GAP)
        if audio_duration > 0:
            cap = min(cap, audio_duration)

        max_cps = _max_cps_for(language, cue.text)
        desired_end = max(cue.end, cue.start + MIN_CUE_DURATION)
        if max_cps > 0:
            desired_end = max(desired_end, cue.start + len(cue.text) / max_cps)
        desired_end = min(desired_end, cue.start + MAX_CUE_DURATION)

        if cap > cue.start:
            cue.end = min(desired_end, cap)


def normalize_segments(
    segments: list[Segment],
    language: str | None = None,
    audio_duration: float = 0.0,
) -> list[Segment]:
    """Apply broadcast-style validity and readability rules to any backend.

    Steps: validate and split oversized cues, merge tiny fragments, remove
    overlaps with a minimum gap, bridge tiny gaps, extend tails into silence
    for min-duration/CPS, clamp to media duration, and wrap into <= 2 lines.
    """
    if not math.isfinite(audio_duration):
        audio_duration = 0.0
    source_count = len(segments)
    prepared, invalid_inputs = _prepare_segments(segments, language, audio_duration=audio_duration)
    if not prepared:
        if invalid_inputs:
            print(
                f"[subtitles] Warning: dropped {invalid_inputs} cue(s) with invalid timestamps.",
                file=sys.stderr,
            )
        return []

    # Sort before merging so micro-cue merging compares true neighbors.
    prepared.sort(key=lambda cue: (cue.start, cue.end))
    prepared = _merge_micro_cues(prepared, language)
    prepared.sort(key=lambda cue: (cue.start, cue.end))
    if audio_duration > 0:
        in_range = [cue for cue in prepared if cue.start < audio_duration]
        dropped = len(prepared) - len(in_range)
        prepared = in_range
    else:
        dropped = 0

    if not prepared:
        if dropped or invalid_inputs:
            print(
                f"[subtitles] Warning: dropped {dropped + invalid_inputs} cue(s) "
                "outside the media range or with invalid timestamps.",
                file=sys.stderr,
            )
        return []

    _resolve_overlaps(prepared)
    _bridge_small_gaps(prepared)
    _extend_into_silence(prepared, language, audio_duration)

    result: list[Segment] = []
    for cue in prepared:
        if cue.end <= cue.start:
            dropped += 1
            continue
        if audio_duration > 0 and (
            cue.start >= audio_duration or audio_duration - cue.start < 0.001
        ):
            dropped += 1
            continue
        text = _wrap_text(cue.text, language)
        if not text:
            continue
        result.append(Segment(cue.start, cue.end, text))

    if dropped or invalid_inputs:
        print(
            f"[subtitles] Warning: dropped {dropped + invalid_inputs} cue(s) "
            "outside the media range or with invalid timestamps.",
            file=sys.stderr,
        )
    if not result:
        return []
    print(
        f"[subtitles] normalized {source_count} segment(s) into {len(result)} cue(s)",
        flush=True,
    )
    return result


def _choose_cue_backtrack_split(
    current: list[tuple[float, float, str]],
    incoming: tuple[float, float, str],
    language: str | None,
    unspaced_cjk: bool,
    line_width: int,
    max_width: int,
    max_duration: float,
    max_lines: int,
) -> int:
    """Return split index k in current (or len(current) to flush all) on overflow."""
    if len(current) < 2:
        return len(current)

    def clean_word(tok: str) -> str:
        return tok.strip(".,!?;:\"'()[]{}，。！？；：、").lower()

    def fits_items(items: list[tuple[float, float, str]]) -> bool:
        joined = _join_words([w[2] for w in items], cjk=unspaced_cjk)
        if not joined:
            return False
        span_start = min(w[0] for w in items)
        span_end = max(w[1] for w in items)
        if max_duration > 0 and (span_end - span_start) > max_duration:
            return False
        if _visual_width(joined) > max_width:
            return False
        return max_lines != MAX_CUE_LINES or _fits_two_lines(joined, language)

    def boundary_score(prev_tok: str, next_tok: str | None, pause: float, width: int) -> float:
        score = 5.0 * (width / max(1, max_width))
        if prev_tok and (
            _CLAUSE_END_RE.search(prev_tok)
            or prev_tok[-1] in _CJK_BREAK_AFTER
            or _has_sentence_end(prev_tok)
        ):
            score += 30.0
        if pause >= 0.20:
            score += 15.0 + min(10.0, pause * 10.0)
        if next_tok is not None and clean_word(next_tok) in _CONJUNCTIONS:
            score += 8.0
        if clean_word(prev_tok) in _NO_BREAK_AFTER:
            score -= 25.0
        return score

    full_text = _join_words([w[2] for w in current], cjk=unspaced_cjk)
    base_bad = clean_word(current[-1][2]) in _NO_BREAK_AFTER
    base_pause = incoming[0] - current[-1][1]
    best_k = len(current)
    best_score = boundary_score(current[-1][2], incoming[2], base_pause, _visual_width(full_text))

    for k in range(1, len(current)):
        left = current[:k]
        right = current[k:] + [incoming]
        if not fits_items(right):
            continue
        left_text = _join_words([w[2] for w in left], cjk=unspaced_cjk)
        left_width = _visual_width(left_text)
        normal_ok = left_width >= line_width * 0.55 and (unspaced_cjk or len(left) >= 2)
        escape_bad = base_bad and (len(current) - k) <= 2 and left_width >= line_width * 0.35
        if not (normal_ok or escape_bad):
            continue
        pause = current[k][0] - current[k - 1][1]
        score = boundary_score(current[k - 1][2], current[k][2], pause, left_width)
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


def words_to_segments(
    words: list[dict[str, Any]],
    language: str | None,
    max_gap: float = 0.65,
    max_duration: float = MAX_CUE_DURATION,
    max_lines: int = MAX_CUE_LINES,
) -> list[Segment]:
    """Group word-level timestamps into subtitle-sized segments.

    Returns [] if no words carry usable timestamps so callers can fall back to
    proportional text timing.
    """
    word_texts = [_sanitize_text(word.get("text") or "") for word in words]
    cjk = _is_cjk_language(language, [text for text in word_texts if text])
    unspaced_cjk = cjk and _has_unspaced_cjk("".join(word_texts))
    line_width = CJK_LINE_WIDTH if cjk else LATIN_LINE_WIDTH
    max_width = line_width * max_lines

    segments: list[Segment] = []
    current: list[tuple[float, float, str]] = []
    pending_prefix: list[str] = []
    has_any_timestamp = False

    def current_text() -> str:
        return _join_words([word[2] for word in current], cjk=unspaced_cjk)

    def current_bounds() -> tuple[float, float]:
        return min(word[0] for word in current), max(word[1] for word in current)

    def flush() -> None:
        if not current:
            return
        text = current_text()
        if text:
            start, end = current_bounds()
            start = max(0.0, start)
            if max_duration > 0:
                end = min(end, start + max_duration)
            segments.append(Segment(start, max(start, end), text))
        current.clear()

    def sentence_flush() -> None:
        if not current:
            return
        text = current_text()
        if not _has_sentence_end(text):
            return
        cue_start, cue_end = current_bounds()
        # Keep tiny interjections ("Wait.") with the following sentence.
        if len(current) > 1 or _visual_width(text) >= 12 or (cue_end - cue_start) >= MIN_CUE_DURATION:
            flush()

    for word in words:
        text = _sanitize_text(word.get("text") or "")
        if not text:
            continue
        timestamp = word.get("timestamp")
        span = _parse_span(timestamp[0], timestamp[1]) if timestamp and len(timestamp) == 2 else None
        start, end = (span[0], max(span[0], span[1])) if span is not None else (None, None)

        if _PUNCT_ONLY_RE.match(text):
            if current:
                cue_start, cue_end, existing = current[-1]
                if end is not None:
                    cue_end = max(cue_end, end)
                current[-1] = (cue_start, cue_end, existing + text)
                sentence_flush()
            elif pending_prefix:
                pending_prefix[-1] += text
            elif segments:
                last = segments[-1]
                last.text += text
                if end is not None and (end - last.end) <= max_gap:
                    extended = max(last.end, end)
                    if max_duration > 0:
                        extended = min(extended, last.start + max_duration)
                    last.end = extended
            continue

        if start is None or end is None:
            if current:
                _, cur_end = current_bounds()
                current.append((cur_end, cur_end, text))
                sentence_flush()
            else:
                pending_prefix.append(text)
            continue

        has_any_timestamp = True
        incoming_text = text
        if pending_prefix:
            incoming_text = _join_words([*pending_prefix, text], cjk=unspaced_cjk)
            pending_prefix.clear()

        if current:
            cur_start, cur_end = current_bounds()
            candidate = _join_words(
                [word[2] for word in current] + [incoming_text],
                cjk=unspaced_cjk,
            )
            exceeds_lines = max_lines == MAX_CUE_LINES and not _fits_two_lines(candidate, language)
            gap_overflow = (start - cur_end) > max_gap
            size_overflow = (
                (end - cur_start) > max_duration
                or _visual_width(candidate) > max_width
                or exceeds_lines
            )
            if gap_overflow:
                flush()
            elif size_overflow:
                split_k = _choose_cue_backtrack_split(
                    current,
                    (start, end, incoming_text),
                    language,
                    unspaced_cjk,
                    line_width,
                    max_width,
                    max_duration,
                    max_lines,
                )
                if split_k < len(current):
                    remainder = current[split_k:]
                    del current[split_k:]
                    flush()
                    current.extend(remainder)
                else:
                    flush()

        current.append((start, end, incoming_text))
        sentence_flush()

    if not has_any_timestamp:
        return []

    if pending_prefix:
        prefix = _join_words(pending_prefix, cjk=unspaced_cjk)
        if current:
            _, cur_end = current_bounds()
            current.append((cur_end, cur_end, prefix))
        elif segments:
            last = segments[-1]
            last.text = _join_words([last.text, prefix], cjk=unspaced_cjk)

    flush()
    return segments


# ---------------------------------------------------------------------------
# Whisper and Cohere transcription backends
# ---------------------------------------------------------------------------


def _whisper_segments_to_words(raw_segments: list[Any]) -> list[dict[str, Any]]:
    """Flatten faster-whisper segment.words into words_to_segments() format."""
    if not any(getattr(seg, "words", None) for seg in raw_segments):
        return []

    words: list[dict[str, Any]] = []
    for seg_idx, seg in enumerate(raw_segments):
        seg_words = getattr(seg, "words", None) or []
        if not seg_words:
            seg_text = _sanitize_text(getattr(seg, "text", "") or "")
            span = _parse_span(getattr(seg, "start", None), getattr(seg, "end", None))
            if seg_text and span is not None:
                words.append({"text": seg_text, "timestamp": (span[0], max(span))})
            continue

        for word_idx, word in enumerate(seg_words):
            raw = getattr(word, "word", "") or ""
            text = _sanitize_text(raw)
            if not text:
                continue
            raw_start = getattr(word, "start", None)
            raw_end = getattr(word, "end", None)
            span = _parse_span(raw_start, raw_end)
            start, end = span if span is not None else (None, None)

            # Whisper splits contractions/subwords without a leading space within a
            # segment (e.g. " don" + "'t"). Never glue across segment boundaries or
            # after a completed sentence unless it is an apostrophe contraction.
            is_contraction = text.startswith(("'", "\u2019"))
            can_attach = (
                bool(words)
                and bool(raw)
                and not raw[0].isspace()
                and not _has_unspaced_cjk(text)
                and not _PUNCT_ONLY_RE.match(text)
                and (word_idx > 0 or seg_idx == 0 or is_contraction)
                and (is_contraction or not _has_sentence_end(words[-1]["text"]))
            )
            if can_attach:
                previous = words[-1]
                previous["text"] += text
                prev_start, prev_end = previous["timestamp"]
                merged_start = start if prev_start is None else prev_start
                if end is not None:
                    merged_end = end if prev_end is None else max(float(prev_end), end)
                    previous["timestamp"] = (merged_start, merged_end)
                elif prev_start is None and start is not None:
                    previous["timestamp"] = (start, prev_end)
                continue
            words.append({"text": text, "timestamp": (start, end)})
    return words


def transcribe_with_whisper(
    model: Any,
    audio_path: str,
    task: str,
    language: str | None,
    word_timestamps: bool = True,
) -> Transcript:
    transcribe_kwargs: dict[str, Any] = {
        "task": task,
        "language": language,
        "vad_filter": True,
    }
    if word_timestamps:
        transcribe_kwargs["word_timestamps"] = True

    segments_iter, info = model.transcribe(audio_path, **transcribe_kwargs)
    print(
        f"Detected language: '{info.language}' "
        f"(probability: {info.language_probability:.2f})"
    )

    raw_segments = list(segments_iter)
    full_text = "\n".join(
        seg_text for seg in raw_segments if (seg_text := (seg.text or "").strip())
    )
    layout_lang = "en" if task == "translate" else info.language

    segments: list[Segment] = []
    if word_timestamps:
        words = _whisper_segments_to_words(raw_segments)
        if words:
            segments = words_to_segments(words, layout_lang)

    if not segments:
        for seg in raw_segments:
            seg_text = (seg.text or "").strip()
            span = _parse_span(seg.start, seg.end)
            if seg_text and span is not None:
                start, end = span
                segments.append(Segment(start, max(start, end), seg_text))

    return Transcript(
        segments=segments,
        text=full_text,
        language=info.language,
        language_probability=info.language_probability,
    )


def load_cohere_model(
    model_id: str,
    device: str,
    dtype_name: str = "auto",
    threads: int = 0,
) -> tuple[Any, Any]:
    """Load Cohere Transcribe 2 with Transformers."""
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as exc:
        raise SystemExit(
            "Error: the Cohere backend requires torch, torchaudio and transformers.\n"
            "Install them first:\n"
            "  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu\n"
            "  pip install -r requirements-cohere.txt"
        ) from exc

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("Error: --device cuda was requested but CUDA is not available.")

    if threads > 0 and device.startswith("cpu"):
        torch.set_num_threads(threads)

    cuda_bf16 = True
    if device.startswith("cuda") and hasattr(torch.cuda, "is_bf16_supported"):
        cuda_bf16 = bool(torch.cuda.is_bf16_supported())

    resolved_dtype_name = resolve_cohere_dtype(
        dtype_name,
        device,
        cuda_bf16_supported=cuda_bf16,
    )
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map[resolved_dtype_name]

    log_runtime_info()
    size_hint = "~0.9 GB" if "nano" in model_id.lower() else "~4.3 GB"
    print(
        f"Loading Cohere Transcribe model: {model_id} "
        f"(device={device}, dtype={resolved_dtype_name}->{dtype})...",
        flush=True,
    )
    print(f"The first run downloads {size_hint} of weights from Hugging Face (if not cached).", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    log_memory("before Cohere weights load")
    load_kwargs: dict[str, Any] = {"dtype": dtype}
    if not device.startswith("cpu"):
        load_kwargs["device_map"] = device
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, **load_kwargs)
    model.eval()
    log_memory("Cohere model loaded")
    return processor, model


def _slice_cohere_batch(
    inputs: dict[str, Any],
    start: int,
    end: int,
    total_chunks: int,
    model: Any,
    torch_mod: Any,
) -> dict[str, Any]:
    """Slice one chunk range from Cohere processor inputs onto model.device/dtype."""
    batch_inputs: dict[str, Any] = {}
    for key, value in inputs.items():
        if torch_mod.is_tensor(value):
            if value.shape and value.shape[0] == total_chunks:
                value = value[start:end]
            value = value.to(model.device)
            if value.is_floating_point():
                value = value.to(dtype=model.dtype)
            batch_inputs[key] = value
        elif isinstance(value, list) and len(value) == total_chunks:
            batch_inputs[key] = value[start:end]
        else:
            batch_inputs[key] = value
    return batch_inputs


def _concat_cohere_batches(
    sequence_parts: list[Any],
    word_timestamp_parts: list[Any],
    word_boundary_parts: list[Any],
    pad_token_id: int,
    torch_mod: Any,
) -> SimpleNamespace:
    """Pad variable-length sequences and concatenate per-batch CPU outputs."""
    max_seq_len = max(part.shape[1] for part in sequence_parts)
    sequences = torch_mod.cat(
        [
            torch_mod.nn.functional.pad(part, (0, max_seq_len - part.shape[1]), value=pad_token_id)
            for part in sequence_parts
        ],
        dim=0,
    )
    sequence_parts.clear()

    alignment_logits = None
    if word_timestamp_parts:
        has_boundaries = len(word_boundary_parts) == len(word_timestamp_parts)
        word_timestamp_logits = torch_mod.cat(word_timestamp_parts, dim=0)
        word_timestamp_parts.clear()
        word_boundary_logits = (
            torch_mod.cat(word_boundary_parts, dim=0) if has_boundaries else None
        )
        word_boundary_parts.clear()
        alignment_logits = SimpleNamespace(
            word_timestamp_logits=word_timestamp_logits,
            word_boundary_logits=word_boundary_logits,
        )
    return SimpleNamespace(sequences=sequences, alignment_logits=alignment_logits)


def transcribe_with_cohere(
    processor: Any,
    model: Any,
    audio_path: str,
    language: str | None,
    transcript_mode: str,
    device: str,
    batch_size: int = 8,
    audio_duration: float = 0.0,
) -> Transcript:
    import torch

    print("Preparing audio and running Cohere Transcribe 2...", flush=True)
    if device.startswith("cpu"):
        print("CPU inference with Cohere Transcribe 2 can be slow on long files.", flush=True)

    inputs = processor.apply_transcription_request(
        audio_path,
        language=language,
        transcript_mode=transcript_mode,
    )
    total_chunks = len(inputs["audio_chunk_index"])
    if total_chunks == 0:
        raise RuntimeError("Cohere processor returned no audio chunks.")
    batch_size = max(1, min(int(batch_size), total_chunks))
    num_batches = (total_chunks + batch_size - 1) // batch_size
    log_memory(f"Cohere inputs ready ({total_chunks} chunks, batch_size={batch_size})")

    sequence_parts: list[Any] = []
    word_timestamp_parts: list[Any] = []
    word_boundary_parts: list[Any] = []
    generation_started = time.monotonic()
    with torch.inference_mode():
        for batch_index, start in enumerate(range(0, total_chunks, batch_size), start=1):
            end = min(start + batch_size, total_chunks)
            batch_inputs = _slice_cohere_batch(inputs, start, end, total_chunks, model, torch)
            print(
                f"[cohere] batch {batch_index}/{num_batches}: chunks {start + 1}-{end}/{total_chunks}",
                flush=True,
            )
            started = time.monotonic()
            batch_output = model.generate(**batch_inputs, return_alignment_logits=True)
            elapsed = time.monotonic() - started
            # Move outputs off GPU immediately so VRAM stays bounded on long files.
            sequence_parts.append(batch_output.sequences.detach().to("cpu"))
            alignment = getattr(batch_output, "alignment_logits", None)
            if alignment is not None:
                if alignment.word_timestamp_logits is not None:
                    word_timestamp_parts.append(alignment.word_timestamp_logits.detach().to("cpu"))
                if getattr(alignment, "word_boundary_logits", None) is not None:
                    word_boundary_parts.append(alignment.word_boundary_logits.detach().to("cpu"))
            seq_len = batch_output.sequences.shape[1]
            del batch_output, batch_inputs, alignment
            gc.collect()
            print(
                f"[cohere] batch {batch_index}/{num_batches} done in {elapsed:.1f}s "
                f"({elapsed / (end - start):.1f}s/chunk, seq_len={seq_len})",
                flush=True,
            )
            log_memory(f"Cohere batch {batch_index}/{num_batches} done")

    generation_elapsed = time.monotonic() - generation_started
    print(
        f"[cohere] generation total {generation_elapsed:.1f}s for {total_chunks} chunks "
        f"({generation_elapsed / total_chunks:.1f}s/chunk)",
        flush=True,
    )
    log_memory("Cohere generation done")

    pad_token_id = processor.tokenizer.pad_token_id or 0
    outputs = _concat_cohere_batches(
        sequence_parts, word_timestamp_parts, word_boundary_parts, pad_token_id, torch
    )
    chunk_texts = processor.decode(outputs.sequences, skip_special_tokens=True)
    decoded_texts = processor.decode(
        outputs.sequences,
        skip_special_tokens=True,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
    text = decoded_texts[0] if decoded_texts else ""

    aligned: dict[str, Any] = {}
    if outputs.alignment_logits is not None:
        aligned_batch = processor.align_word_timestamps(
            chunk_texts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        if aligned_batch:
            aligned = aligned_batch[0]
    del outputs

    words = aligned.get("chunks") or []
    segments = words_to_segments(words, language)
    if aligned.get("unaligned_words"):
        print(
            f"Warning: {len(aligned['unaligned_words'])} word(s) could not be timestamped.",
            file=sys.stderr,
        )
    if aligned.get("alignment_error"):
        print(f"Warning: word alignment: {aligned['alignment_error']}", file=sys.stderr)
    if not segments and text:
        segments = segments_from_text(
            text,
            audio_duration or get_audio_duration(audio_path),
            language,
        )

    return Transcript(
        segments=segments,
        text=text,
        language=language or "auto",
    )


# ---------------------------------------------------------------------------
# CLI orchestration
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe YouTube videos or local audio")
    parser.add_argument("--urls", type=str, default="", help="YouTube video URL(s)")
    parser.add_argument("--audio-path", type=str, default="", help="Local audio file path")
    parser.add_argument(
        "--engine",
        type=str,
        default="whisper",
        choices=["whisper", "cohere"],
        help="Inference backend: faster-whisper or Cohere Transcribe 2 via Transformers",
    )
    parser.add_argument("--model", type=str, default="large-v3-turbo", help="Whisper model name")
    parser.add_argument(
        "--cohere-model",
        type=str,
        default="",
        help="Cohere Transcribe checkpoint (cohere-transcribe-2.0 or cohere-transcribe-2.0-nano)",
    )
    parser.add_argument(
        "--cohere-batch-size",
        type=int,
        default=8,
        help="Audio chunks per Cohere generate() call; smaller values log progress more often",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: youtube/ for URLs, next to local audio)",
    )
    parser.add_argument("--output-filename", type=str, default="", help="Custom output filename without extension")
    parser.add_argument("--format", type=str, default="txt,srt,csv", help="Comma-separated output formats (txt,srt,csv,all)")
    parser.add_argument("--translate", action="store_true", help="Translate source language to English")
    parser.add_argument("--compute-type", type=str, default="int8", help="Whisper quantization compute type (int8, float16, etc.)")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use (cpu, cuda)")
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float32", "bfloat16", "float16"],
        help="Cohere parameter dtype (auto requires native bfloat16 on Linux/macOS CPU or GPU)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="CPU intra-op threads for PyTorch/Whisper (0 = library default)",
    )
    parser.add_argument("--language", type=str, default=None, help="Spoken language code, or auto to detect")
    parser.add_argument(
        "--transcript-mode",
        type=str,
        default="verbatim",
        choices=["verbatim", "clean"],
        help="Cohere transcript style (verbatim keeps fillers, clean removes them)",
    )
    parser.add_argument(
        "--word-timestamps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use word-level timestamps on Whisper for tighter SRT cues (default: enabled)",
    )
    return parser


def parse_formats(raw_format: str, parser: argparse.ArgumentParser) -> list[str]:
    """Parse and validate the --format CLI option."""
    requested: list[str] = []
    for part in raw_format.split(","):
        fmt = part.strip().lower()
        if fmt and fmt not in requested:
            requested.append(fmt)
    if "all" in requested:
        return list(VALID_FORMATS)
    invalid = [fmt for fmt in requested if fmt not in VALID_FORMATS]
    if not requested or invalid:
        parser.error(
            f"invalid --format value(s): {', '.join(invalid) or raw_format!r}; "
            "choose from txt,srt,csv,all"
        )
    return requested


def validate_cohere_options(language: str | None, translate: bool) -> None:
    """Exit with a clear message if Cohere-incompatible options were requested."""
    if translate:
        print(
            "Error: --translate is not supported by the Cohere backend; "
            "Cohere Transcribe 2 transcribes but does not translate.",
            file=sys.stderr,
        )
        sys.exit(1)
    if language is not None and language not in COHERE_LANGUAGES:
        supported = ", ".join(sorted(COHERE_LANGUAGES))
        print(
            f"Error: language '{language}' is not supported by Cohere Transcribe 2. "
            f"Supported languages: {supported} (or 'auto').",
            file=sys.stderr,
        )
        sys.exit(1)


def load_backend(args: argparse.Namespace) -> BackendHandles:
    """Load the configured ASR backend model and processor."""
    engine = args.engine.lower()
    task = "translate" if args.translate else "transcribe"
    if engine == "cohere":
        cohere_model_id = resolve_cohere_model(args.model, args.cohere_model)
        processor, model = load_cohere_model(
            cohere_model_id,
            args.device,
            args.dtype,
            threads=args.threads,
        )
        return BackendHandles(
            engine=engine,
            task=task,
            cohere_processor=processor,
            cohere_model=model,
        )

    model_key = args.model.lower().strip()
    model_id = MODEL_MAP.get(model_key, args.model)
    print(f"Loading Whisper model: {model_id} (device={args.device}, compute_type={args.compute_type})...")
    from faster_whisper import WhisperModel

    whisper_kwargs: dict[str, Any] = {
        "device": args.device,
        "compute_type": args.compute_type,
    }
    if args.threads > 0 and args.device.startswith("cpu"):
        whisper_kwargs["cpu_threads"] = args.threads
    whisper_model = WhisperModel(model_id, **whisper_kwargs)
    return BackendHandles(engine=engine, task=task, whisper_model=whisper_model)


def _resolve_layout_language(
    engine: str,
    task: str,
    detected_language: str | None,
    requested_language: str | None,
) -> str | None:
    if engine == "whisper" and task == "translate":
        return "en"
    if not detected_language or detected_language == "auto":
        return requested_language
    return detected_language


def transcribe_file(
    backend: BackendHandles,
    audio_file: str,
    args: argparse.Namespace,
    language: str | None,
) -> Transcript:
    """Run the active backend on one audio file and normalize subtitle cues."""
    if backend.engine == "cohere":
        prepared_path, temp_path = prepare_audio_for_cohere(audio_file)
        try:
            # Probe the converted WAV first; container duration may need ffprobe.
            audio_duration = get_audio_duration(prepared_path)
            if audio_duration <= 0:
                audio_duration = get_audio_duration(audio_file)
            result = transcribe_with_cohere(
                backend.cohere_processor,
                backend.cohere_model,
                prepared_path,
                language,
                args.transcript_mode,
                args.device,
                args.cohere_batch_size,
                audio_duration=audio_duration,
            )
        finally:
            if temp_path:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
    else:
        audio_duration = get_audio_duration(audio_file)
        result = transcribe_with_whisper(
            backend.whisper_model,
            audio_file,
            backend.task,
            language,
            word_timestamps=args.word_timestamps,
        )

    layout_language = _resolve_layout_language(
        backend.engine, backend.task, result.language, language
    )
    result.segments = normalize_segments(result.segments, layout_language, audio_duration)
    for seg in result.segments:
        print(
            f"[{format_timestamp_srt(seg.start)} --> "
            f"{format_timestamp_srt(seg.end)}] {seg.text}"
        )
    return result


def unique_base_path(base_path: str, used_base_paths: set[str]) -> str:
    """Return a collision-free output path stem within the current batch."""
    candidate = base_path
    suffix = 2
    while os.path.normcase(os.path.abspath(candidate)) in used_base_paths:
        candidate = f"{base_path}_{suffix}"
        suffix += 1
    used_base_paths.add(os.path.normcase(os.path.abspath(candidate)))
    return candidate


def process_local_files(
    audio_files: list[str],
    backend: BackendHandles,
    args: argparse.Namespace,
    language: str | None,
    requested_formats: list[str],
    used_base_paths: set[str],
) -> int:
    success_count = 0
    for idx, audio_file in enumerate(audio_files, start=1):
        raw_base = (
            args.output_filename
            if (args.output_filename and len(audio_files) == 1)
            else os.path.splitext(os.path.basename(audio_file))[0]
        )
        target_dir = args.output_dir or os.path.dirname(audio_file) or "."
        os.makedirs(target_dir, exist_ok=True)
        print("\n" + "=" * 60)
        print(f"[{idx}/{len(audio_files)}] Processing audio file: {audio_file}")
        print("=" * 60)
        try:
            result = transcribe_file(backend, audio_file, args, language)
        except Exception as exc:  # noqa: BLE001 - continue remaining files in batch
            print(f"Failed to process {audio_file}: {exc}", file=sys.stderr)
            traceback.print_exc()
            continue

        base_path = unique_base_path(
            os.path.join(target_dir, sanitize_filename(raw_base)),
            used_base_paths,
        )
        write_outputs(result, base_path, requested_formats)
        success_count += 1
    return success_count


def process_urls(
    urls: list[str],
    backend: BackendHandles,
    args: argparse.Namespace,
    language: str | None,
    requested_formats: list[str],
    used_base_paths: set[str],
) -> int:
    url_output_dir = args.output_dir or "youtube"
    os.makedirs(url_output_dir, exist_ok=True)
    success_count = 0

    for idx, url in enumerate(urls, start=1):
        print("\n" + "=" * 60)
        print(f"[{idx}/{len(urls)}] Processing YouTube URL: {url}")
        print("=" * 60)
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                print("Downloading audio with yt-dlp...")
                download_res = download_audio(url, temp_dir)
                title = download_res["title"]
                audio_file = download_res["audio_path"]
                print(f"Video Title: {title}")
                print(f"Audio file extracted: {audio_file}")

                result = transcribe_file(backend, audio_file, args, language)
                base_path = unique_base_path(
                    os.path.join(url_output_dir, sanitize_filename(title)),
                    used_base_paths,
                )
                write_outputs(result, base_path, requested_formats)
                success_count += 1
                print(f"Finished transcribing: {title}")
            except Exception as exc:  # noqa: BLE001 - continue remaining URLs in batch
                print(f"Failed to process {url}: {exc}", file=sys.stderr)
                traceback.print_exc()
    return success_count


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    requested_formats = parse_formats(args.format, parser)

    urls = parse_urls(args.urls) if args.urls else []
    if not urls and not args.audio_path:
        print("Error: No URLs or --audio-path provided.", file=sys.stderr)
        sys.exit(1)

    language = normalize_language(args.language)
    if args.engine.lower() == "cohere":
        validate_cohere_options(language, args.translate)

    audio_files: list[str] = []
    if args.audio_path:
        audio_files = resolve_audio_files(args.audio_path)
        if not audio_files:
            print(f"Error: No audio files found matching: {args.audio_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Found {len(audio_files)} audio file(s) to transcribe.")

    backend = load_backend(args)
    used_base_paths: set[str] = set()
    success_count = 0
    if audio_files:
        success_count += process_local_files(
            audio_files, backend, args, language, requested_formats, used_base_paths
        )
    if urls:
        success_count += process_urls(
            urls, backend, args, language, requested_formats, used_base_paths
        )

    total_targets = len(audio_files) + len(urls)
    print("\n" + "=" * 60)
    print(f"Batch transcription complete. Succeeded: {success_count}/{total_targets}")
    print("=" * 60)
    if success_count == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
