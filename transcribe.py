#!/usr/bin/env python3
"""
transcribe.py - Speech-to-Text transcriber.

Backends:
  * whisper - faster-whisper (CTranslate2) local inference, e.g. large-v3-turbo.
  * cohere  - Cohere Transcribe 2 through Hugging Face Transformers (CPU or GPU).

Supports multiple YouTube URLs, local audio files/folders/globs, and outputs SRT, TXT, and CSV.
"""

import argparse
import csv
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

# Map user-friendly Whisper model names to faster-whisper model identifiers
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

# Cohere Transcribe 2 checkpoints, run locally through Transformers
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
# Formats the Transformers audio loader (soundfile backend) can decode directly
COHERE_NATIVE_EXTS = {".wav", ".flac", ".ogg", ".opus", ".mp3"}


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    segments: List[Segment]
    text: str
    language: Optional[str] = None
    language_probability: Optional[float] = None


_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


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


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds into SRT timestamp HH:MM:SS,mmm."""
    seconds = float(seconds)
    if not math.isfinite(seconds):
        seconds = 0.0
    millis = max(0, round(seconds * 1000))
    hours = millis // 3600000
    millis %= 3600000
    minutes = millis // 60000
    millis %= 60000
    secs = millis // 1000
    millis %= 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(segments: List[Any], filepath: str):
    with open(filepath, "w", encoding="utf-8") as f:
        number = 0
        for seg in segments:
            text = _sanitize_cue_text(seg.text)
            if not text:
                continue
            try:
                start = float(seg.start)
                end = float(seg.end)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(start) and math.isfinite(end)):
                continue
            start = max(0.0, start)
            end = max(start + 0.001, end)
            number += 1
            f.write(
                f"{number}\n{format_timestamp_srt(start)} --> "
                f"{format_timestamp_srt(end)}\n{text}\n\n"
            )


def write_txt(text: str, filepath: str):
    with open(filepath, "w", encoding="utf-8") as f:
        if text:
            f.write(text.strip() + "\n")


def write_csv(segments: List[Any], filepath: str):
    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "text"])
        for seg in segments:
            writer.writerow(
                [
                    round(seg.start, 2),
                    round(seg.end, 2),
                    _sanitize_plain_text(seg.text),
                ]
            )


def parse_urls(raw_urls: str) -> List[str]:
    """Parse comma, newline, or space separated URLs."""
    raw = raw_urls.replace(",", "\n")
    urls = []
    for line in raw.splitlines():
        line = line.strip()
        if line:
            for part in line.split():
                part = part.strip()
                if part.startswith("http://") or part.startswith("https://"):
                    urls.append(part)
    # Deduplicate while preserving order
    seen = set()
    result = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            result.append(u)
    return result


def download_audio(url: str, temp_dir: str) -> Dict[str, str]:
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
        # yt-dlp creates a .wav file after postprocessing.
        expected_wav = os.path.join(temp_dir, "audio.wav")
        if not os.path.exists(expected_wav):
            wav_files = [f for f in os.listdir(temp_dir) if f.endswith(".wav")]
            if not wav_files:
                raise RuntimeError("yt-dlp did not produce a WAV file.")
            expected_wav = os.path.join(temp_dir, wav_files[0])
        return {"title": title, "audio_path": expected_wav}


def resolve_audio_files(path_expr: str) -> List[str]:
    """Resolve a path, glob expression, directory, or comma-separated list into audio filepaths."""
    import glob
    SUPPORTED_EXTS = {".ogg", ".wav", ".mp3", ".m4a", ".aac", ".flac", ".wma", ".opus", ".mp4", ".mkv", ".webm"}
    files = []
    # If the exact path exists on disk, treat it as a single target to allow commas in filenames
    if os.path.exists(path_expr):
        parts = [path_expr]
    else:
        parts = [p.strip() for p in path_expr.replace("\n", ",").split(",") if p.strip()]
    for part in parts:
        if os.path.isdir(part):
            for root, _, filenames in os.walk(part):
                for f in sorted(filenames):
                    if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS:
                        files.append(os.path.join(root, f))
        else:
            matches = glob.glob(part)
            if matches:
                for m in sorted(matches):
                    if os.path.isfile(m):
                        files.append(m)
            elif os.path.isfile(part):
                files.append(part)
    # Deduplicate while preserving order
    seen = set()
    result = []
    for f in files:
        abs_p = os.path.abspath(f)
        if abs_p not in seen:
            seen.add(abs_p)
            result.append(f)
    return result


def normalize_language(language: Optional[str]) -> Optional[str]:
    """Treat empty values and 'auto' as automatic language detection."""
    if language is None:
        return None
    lang = language.strip().lower()
    if lang in ("", "auto"):
        return None
    return lang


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
    except OSError:
        pass
    try:
        values = {}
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
    print(
        f"[runtime] python={platform.python_version()} platform={platform.platform()} "
        f"cpu={cpu or 'unknown'}",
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
    except Exception as exc:  # pragma: no cover - diagnostics must never stop a job
        print(f"[runtime] torch info unavailable: {exc}", flush=True)


def load_cohere_model(model_id: str, device: str, dtype_name: str = "auto"):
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

    # The checkpoint is bf16. Loading it as fp32 doubles the 2B weights to ~8.6 GB,
    # which, with activations, overruns a 16 GB GitHub runner and kills the VM.
    # bf16 is the native dtype, so it keeps the footprint at ~4.3 GB.
    if dtype_name == "auto":
        dtype = torch.bfloat16
    else:
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[dtype_name]

    log_runtime_info()
    size_hint = "~0.9 GB" if "nano" in model_id.lower() else "~4.3 GB"
    print(f"Loading Cohere Transcribe model: {model_id} (device={device}, dtype={dtype})...", flush=True)
    print(f"The first run downloads {size_hint} of weights from Hugging Face (if not cached).", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    log_memory("before Cohere weights load")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device,
    )
    model.eval()
    log_memory("Cohere model loaded")
    return processor, model


def prepare_audio_for_cohere(audio_path: str):
    """Convert formats the Transformers audio loader cannot decode (e.g. m4a) to 16 kHz mono WAV.

    Returns (path_to_use, temp_path_to_clean_up_or_None).
    """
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
        os.unlink(tmp_path)
        detail = exc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg failed to convert {audio_path}: {detail}") from exc
    return tmp_path, tmp_path


def get_audio_duration(path: str) -> float:
    """Best-effort audio duration in seconds."""
    try:
        import soundfile as sf
        return float(sf.info(path).duration)
    except Exception:
        pass
    try:
        import torchaudio
        info = torchaudio.info(path)
        return float(info.num_frames) / float(info.sample_rate)
    except Exception:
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
            if duration > 0:
                return duration
        except Exception:
            pass
    return 0.0


# CJK scripts that do not use spaces between words (Han, kana). Hangul is
# measured as full-width but keeps its spaces, so it is handled separately.
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_CJK_SCRIPT_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)
_MIXED_CJK_TOKEN_RE = re.compile(
    r"[A-Za-z0-9]+(?:[.'\u2019\-][A-Za-z0-9]+)*"
    r"|[\uac00-\ud7af]+"
    r"|[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
    r"|[^\s]"
)
_SENTENCE_END_RE = re.compile(
    r"[.!?。！？…][\"')\]\u201d\u2019\u300d\u300f\u3011\u3015\u3009\u300b]*$"
)
_CLAUSE_END_RE = re.compile(r"[,;:—–]$")
_PUNCT_ONLY_RE = re.compile(r"^[\s.,!?;:%…—)\]}，。！？；：、）】」』]+$")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Subtitle layout targets, roughly following Netflix/BBC/EBU guidance.
# Latin scripts use at most 42 columns per line; CJK uses 15 full-width
# characters per line. A CJK character counts as two columns, so both fit
# inside the same visual budget when text is mixed.
LATIN_LINE_WIDTH = 42
CJK_LINE_WIDTH = 30
MAX_CUE_LINES = 2
MIN_CUE_DURATION = 0.85
MAX_CUE_DURATION = 6.5
MIN_CUE_GAP = 0.05
GAP_BRIDGE_THRESHOLD = 0.25
MAX_CPS_LATIN = 20.0
MAX_CPS_CJK = 9.0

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
        "of", "on", "to", "with", "without",
    }
)


def _has_unspaced_cjk(text: str) -> bool:
    """Return True for Han/kana text, which does not use word spaces."""
    return bool(_CJK_RE.search(text))


def _is_cjk_text(texts: List[str]) -> bool:
    """Detect CJK scripts (including Hangul) by counting letters only."""
    text = "".join(texts)
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    cjk = sum(1 for c in letters if _CJK_SCRIPT_RE.match(c))
    return cjk / len(letters) > 0.5


def _is_cjk_language(language: Optional[str], texts: List[str]) -> bool:
    """Return True when the CJK layout rules should be used for this text."""
    text = "".join(texts)
    if _is_cjk_text(texts):
        return True
    # Numbers/punctuation carry no script information; follow the requested
    # language. A cue with Latin letters always uses the Latin budget, even if
    # the user forced a CJK language (bilingual audio).
    if not re.search(r"[A-Za-z\u00c0-\u024f]", text):
        return (language or "").strip().lower() in ("zh", "ja", "ko")
    return False


def _use_cjk_layout(language: Optional[str], text: str) -> bool:
    return _is_cjk_language(language, [text])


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
    lines = [_sanitize_text(line) for line in str(text or "").splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""
    if len(lines) == 1:
        return lines[0]
    # A cue wrapped across lines should rejoin without an artificial space
    # when the line break falls between two CJK characters.
    return _join_words(lines, cjk=_has_unspaced_cjk("".join(lines)))


def _sanitize_cue_text(text: str) -> str:
    """Sanitize SRT cue text, escaping angle brackets and keeping 2 lines."""
    lines = [
        _sanitize_text(line).replace("<", "\u2039").replace(">", "\u203a")
        for line in str(text or "").splitlines()
    ]
    lines = [line for line in lines if line][:MAX_CUE_LINES]
    return "\n".join(lines)


def _has_sentence_end(text: str) -> bool:
    """Sentence-end check that ignores common abbreviations and initials."""
    token = text.strip()
    if not token or not _SENTENCE_END_RE.search(token):
        return False
    words = token.split()
    last_word = words[-1] if words else token
    last_word = last_word.strip(
        "\"'()[]{}\u201c\u201d\u2018\u2019\u300c\u300d\u300e\u300f\u3010\u3011\u3015\u3009\u300b"
    )
    if last_word.lower() in _ABBREVIATIONS:
        return False
    # "A.", "J.", "U.S.", "Ph.D." and similar are not sentence ends.
    if re.fullmatch(r"(?:[A-Za-z]\.){1,4}", last_word):
        return False
    return True


def _join_words(
    texts: List[str],
    language: Optional[str] = None,
    cjk: Optional[bool] = None,
) -> str:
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
            or (prev and _CJK_RE.match(prev))
            or (first and _CJK_RE.match(first))
        ):
            result += part
        else:
            # Keep spaces between two Latin tokens embedded in CJK text.
            result += " " + part
    return result


def _tokenize(text: str, cjk: bool):
    """Split mixed CJK text into characters/words and describe the separator."""
    if _has_unspaced_cjk(text):
        return _MIXED_CJK_TOKEN_RE.findall(text), ""
    return text.split(), " "


def _join_tokens(tokens: List[str], separator: str) -> str:
    if separator == "":
        # CJK-aware joining keeps Latin words spaced and CJK runs unspaced.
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


def _fits_two_lines(text: str, language: Optional[str]) -> bool:
    """Return True when text can be wrapped into two lines within budget."""
    text = _sanitize_text(text)
    if not text:
        return True
    cjk = _use_cjk_layout(language, text)
    budget = CJK_LINE_WIDTH if cjk else LATIN_LINE_WIDTH
    if _visual_width(text) <= budget:
        return True
    wrapped = _wrap_text(text, language)
    return all(_visual_width(line) <= budget for line in wrapped.split("\n"))


def _split_text_for_cues(
    text: str,
    language: Optional[str],
    max_width: Optional[int] = None,
) -> List[str]:
    """Split text into chunks that fit a two-line cue, keeping words intact."""
    text = _sanitize_text(text)
    if not text:
        return []
    cjk = _use_cjk_layout(language, text)
    line_width = CJK_LINE_WIDTH if cjk else LATIN_LINE_WIDTH
    limit = max_width or line_width * MAX_CUE_LINES
    total = _visual_width(text)
    if _fits_two_lines(text, language):
        return [text]

    # Prefer whole sentences: pack them into cues instead of cutting through
    # a word or clause. Fall through if a single sentence is too large.
    units = _sentence_units(text, language)
    if len(units) > 1:
        packed: List[str] = []
        current = ""
        for unit in units:
            if not current:
                current = unit
                continue
            candidate = _join_words([current, unit], language)
            if (
                _visual_width(candidate) > limit
                or not _fits_two_lines(candidate, language)
            ):
                packed.append(current)
                current = unit
            else:
                current = candidate
        if current:
            packed.append(current)
        if all(_fits_two_lines(part, language) for part in packed):
            return packed

    tokens, separator = _tokenize(text, cjk)
    part_count = max(2, math.ceil(total / limit))
    target = total / part_count
    parts: List[str] = []
    current: List[str] = []

    for token in tokens:
        token_width = _visual_width(token)
        candidate = _join_tokens(current + [token], separator) if current else token
        current_width = _visual_width(_join_tokens(current, separator)) if current else 0

        if current and (_visual_width(candidate) > limit or current_width >= target):
            parts.append(_join_tokens(current, separator))
            current = []
            candidate = token

        # A single unbroken token wider than a whole cue has to be cut.
        while token_width > limit:
            cut = _char_prefix_at_width(token, limit)
            if cut <= 0:
                break
            if current:
                parts.append(_join_tokens(current, separator))
                current = []
            parts.append(token[:cut])
            token = token[cut:]
            token_width = _visual_width(token)

        if token:
            current.append(token)

    if current:
        parts.append(_join_tokens(current, separator))

    # Avoid leaving a tiny orphan tail when it can fit in the previous cue.
    while len(parts) > 1 and _visual_width(parts[-1]) < line_width / 2:
        combined = _join_tokens([parts[-2], parts[-1]], separator)
        if _visual_width(combined) <= limit and _fits_two_lines(combined, language):
            parts[-2:] = [combined]
        else:
            break

    refined: List[str] = []
    for part in parts:
        if _fits_two_lines(part, language):
            refined.append(part)
        else:
            refined.extend(_split_text_evenly(part, 2, language))

    # A token wider than a whole line (long URL, chemical name) cannot be
    # wrapped at spaces; cut it at the line budget as a last resort.
    final: List[str] = []
    for part in refined:
        part = part.strip()
        if not part:
            continue
        if _fits_two_lines(part, language):
            final.append(part)
            continue
        remaining = part
        while _visual_width(remaining) > line_width:
            cut = _char_prefix_at_width(remaining, line_width)
            if cut <= 0:
                break
            chunk = remaining[:cut].strip()
            if chunk:
                final.append(chunk)
            remaining = remaining[cut:].strip()
        if remaining:
            final.append(remaining)
    return final


def _split_text_evenly(
    text: str,
    count: int,
    language: Optional[str],
) -> List[str]:
    """Split text into roughly equal-width parts, used for long-duration cues."""
    text = _sanitize_text(text)
    if not text or count <= 1:
        return [text] if text else []
    cjk = _use_cjk_layout(language, text)
    tokens, separator = _tokenize(text, cjk)
    target = _visual_width(text) / count
    parts: List[str] = []
    current: List[str] = []

    for token in tokens:
        if current and len(parts) < count - 1:
            candidate = _join_tokens(current + [token], separator)
            if _visual_width(candidate) > target:
                parts.append(_join_tokens(current, separator))
                current = []
        current.append(token)

    if current:
        parts.append(_join_tokens(current, separator))
    return [part for part in parts if part]


def _sentence_units(text: str, language: Optional[str]) -> List[str]:
    """Split text at sentence-ending punctuation, preserving abbreviations."""
    text = _sanitize_text(text)
    if not text:
        return []
    cjk = _use_cjk_layout(language, text)
    tokens, separator = _tokenize(text, cjk)
    units: List[str] = []
    current: List[str] = []
    for token in tokens:
        current.append(token)
        joined = _join_tokens(current, separator)
        if _has_sentence_end(joined):
            units.append(joined)
            current = []
    if current:
        units.append(_join_tokens(current, separator))
    return [unit for unit in units if unit]


def _merge_micro_cues(cues: List[Segment], language: Optional[str]) -> List[Segment]:
    """Merge tiny fragments into a neighbor so they do not flash on screen."""
    if len(cues) < 2:
        return cues
    result: List[Segment] = []
    index = 0
    while index < len(cues):
        cue = cues[index]
        text = _sanitize_text(cue.text)
        duration = cue.end - cue.start
        is_tiny = (
            duration < MIN_CUE_DURATION - 1e-6
            or _visual_width(text) <= 8
        )

        if is_tiny and index + 1 < len(cues):
            next_cue = cues[index + 1]
            gap = next_cue.start - cue.end
            combined = _join_words([text, _sanitize_text(next_cue.text)], language)
            combined_end = max(cue.end, next_cue.end)
            if (
                -MIN_CUE_GAP <= gap <= GAP_BRIDGE_THRESHOLD
                and combined_end - cue.start <= MAX_CUE_DURATION
                and _fits_two_lines(combined, language)
            ):
                result.append(Segment(cue.start, combined_end, combined))
                index += 2
                continue

        if is_tiny and result:
            previous = result[-1]
            gap = cue.start - previous.end
            combined = _join_words(
                [_sanitize_text(previous.text), text], language
            )
            combined_end = max(previous.end, cue.end)
            if (
                -MIN_CUE_GAP <= gap <= GAP_BRIDGE_THRESHOLD
                and combined_end - previous.start <= MAX_CUE_DURATION
                and _fits_two_lines(combined, language)
            ):
                result[-1] = Segment(previous.start, combined_end, combined)
                index += 1
                continue

        result.append(cue)
        index += 1
    return result


def _wrap_cjk_text(text: str, budget: int) -> str:
    """Wrap mixed CJK text at a natural token break near the middle."""
    text = _sanitize_text(text)
    if _visual_width(text) <= budget:
        return text
    tokens, separator = _tokenize(text, True)
    if len(tokens) < 2:
        return text

    best_score = None
    best_split = None
    for index in range(1, len(tokens)):
        left_text = _join_tokens(tokens[:index], separator)
        right_text = _join_tokens(tokens[index:], separator)
        left = _visual_width(left_text)
        right = _visual_width(right_text)
        if left > budget or right > budget:
            continue
        # Do not start a line with closing punctuation.
        if right_text and right_text[0] in _CLOSING_PUNCT:
            continue
        score = abs(left - right)
        previous = tokens[index - 1]
        if previous and previous[-1] in _CJK_BREAK_AFTER:
            score -= 8
        elif _CLAUSE_END_RE.search(previous) or _SENTENCE_END_RE.search(previous):
            score -= 6
        # Prefer not to leave a very short orphan on either line.
        if left < budget / 3:
            score += 6
        if right < budget / 3:
            score += 6
        if best_score is None or score < best_score:
            best_score = score
            best_split = index

    if best_split is None:
        cut = _char_prefix_at_width(text, budget)
        if cut <= 0 or cut >= len(text):
            return text
        return text[:cut].rstrip() + "\n" + text[cut:].lstrip()
    left_text = _join_tokens(tokens[:best_split], separator)
    right_text = _join_tokens(tokens[best_split:], separator)
    return left_text + "\n" + right_text


def _wrap_words(text: str, budget: int) -> str:
    """Balance a spaced-script cue over two lines, preferring clause breaks."""
    tokens = text.split()
    if len(tokens) < 2:
        return text

    best_score = None
    best_split = None
    for index in range(1, len(tokens)):
        left_text = " ".join(tokens[:index])
        right_text = " ".join(tokens[index:])
        left = _visual_width(left_text)
        right = _visual_width(right_text)
        if left > budget or right > budget:
            continue

        score = abs(left - right)
        if _CLAUSE_END_RE.search(tokens[index - 1]) or _SENTENCE_END_RE.search(
            tokens[index - 1]
        ):
            score -= 8
        next_word = tokens[index].strip(".,!?;:\"'()[]{}，。！？；：、").lower()
        if next_word in _CONJUNCTIONS:
            score -= 4
        # Penalize widows and orphan first words.
        if index == 1 and len(tokens) > 2:
            score += 15
        if index == len(tokens) - 1 and len(tokens) > 2:
            score += 25
        # Slightly prefer a bottom-heavy pyramid.
        if left > right:
            score += 2

        if best_score is None or score < best_score:
            best_score = score
            best_split = index

    if best_split is None:
        # A single long word or an unbreakable cue: fall back to greedy filling.
        lines: List[str] = []
        current = ""
        for token in tokens:
            candidate = token if not current else current + " " + token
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

    return " ".join(tokens[:best_split]) + "\n" + " ".join(tokens[best_split:])


def _wrap_text(text: str, language: Optional[str]) -> str:
    """Wrap one cue to at most two display lines."""
    text = _sanitize_text(text)
    if not text:
        return ""
    cjk = _use_cjk_layout(language, text)
    budget = CJK_LINE_WIDTH if cjk else LATIN_LINE_WIDTH
    if _visual_width(text) <= budget:
        return text
    if _has_unspaced_cjk(text):
        return _wrap_cjk_text(text, budget)
    return _wrap_words(text, budget)


def segments_from_text(
    text: str,
    duration: float,
    language: Optional[str],
) -> List[Segment]:
    """Build watchable cues from text without word timestamps.

    Timing is proportional to character width, which is only an approximation
    but keeps long fallback transcripts from becoming one giant cue.
    """
    text = _sanitize_text(text)
    if not text:
        return []
    parts: List[str] = []
    for unit in _sentence_units(text, language):
        parts.extend(_split_text_for_cues(unit, language))
    if not parts:
        return []
    if duration <= 0:
        return [
            Segment(index * 3.0, index * 3.0 + 2.9, part)
            for index, part in enumerate(parts)
        ]

    total_width = sum(_visual_width(part) for part in parts) or 1
    cues: List[Segment] = []
    cursor = 0.0
    for index, part in enumerate(parts):
        share = duration * _visual_width(part) / total_width
        start = cursor
        end = duration if index == len(parts) - 1 else min(duration, cursor + share)
        cursor = end
        cues.append(Segment(start, end, part))
    return cues


def normalize_segments(
    segments: List[Segment],
    language: Optional[str] = None,
    audio_duration: float = 0.0,
) -> List[Segment]:
    """Apply broadcast-style validity and readability rules to any backend.

    Steps: split oversized cues, remove overlaps, keep a minimum gap, bridge
    tiny gaps, enforce duration/reading-speed limits, clamp to the media, and
    wrap each cue into at most two lines.
    """
    source_count = len(segments)
    prepared: List[Segment] = []
    invalid_inputs = 0

    for seg in segments:
        text = _sanitize_text(seg.text)
        if not text:
            continue
        try:
            start = float(seg.start)
            end = float(seg.end)
        except (TypeError, ValueError):
            invalid_inputs += 1
            continue
        if not (math.isfinite(start) and math.isfinite(end)):
            invalid_inputs += 1
            continue
        if end < start:
            start, end = end, start
        start = max(0.0, start)
        end = max(start, end)
        duration = end - start

        text_parts = _split_text_for_cues(text, language)
        count = len(text_parts)
        if duration > MAX_CUE_DURATION + 1e-6:
            count = max(count, math.ceil(duration / MAX_CUE_DURATION))

        if count <= 1:
            prepared.append(Segment(start, end, text))
            continue

        parts = text_parts
        if len(parts) < count:
            sentence_parts: List[str] = []
            for unit in _sentence_units(text, language):
                sentence_parts.extend(_split_text_for_cues(unit, language))
            if len(sentence_parts) > len(parts):
                parts = sentence_parts
            else:
                parts = _split_text_evenly(text, count, language)
        if len(parts) <= 1:
            prepared.append(Segment(start, end, text))
            continue

        widths = [_visual_width(part) or 1 for part in parts]
        total_width = sum(widths)
        cursor = start
        for index, (part, part_width) in enumerate(zip(parts, widths)):
            part_start = cursor
            if index == len(parts) - 1:
                part_end = end
            else:
                part_end = cursor + duration * part_width / total_width
            prepared.append(Segment(part_start, part_end, part))
            cursor = part_end

    if not prepared:
        if invalid_inputs:
            print(
                f"[subtitles] Warning: dropped {invalid_inputs} cue(s) with invalid timestamps.",
                file=sys.stderr,
            )
        return []

    if not math.isfinite(audio_duration):
        audio_duration = 0.0

    # Sort first so micro-cue merging compares true neighbors, then sort again
    # because merging uses the later cue's end time.
    prepared.sort(key=lambda cue: (cue.start, cue.end))
    prepared = _merge_micro_cues(prepared, language)
    prepared.sort(key=lambda cue: (cue.start, cue.end))
    if audio_duration > 0:
        prepared = [cue for cue in prepared if cue.start < audio_duration]
        if not prepared:
            return []

    # Remove overlaps and enforce the minimum inter-cue gap. Trim the tail of
    # the earlier cue first so small shifts do not cascade through the file.
    for index in range(1, len(prepared)):
        previous = prepared[index - 1]
        cue = prepared[index]
        if cue.start < previous.end + MIN_CUE_GAP:
            trim_to = cue.start - MIN_CUE_GAP
            if trim_to > previous.start + 0.001:
                previous.end = trim_to
            else:
                cue.start = previous.end + MIN_CUE_GAP
                cue.end = max(cue.end, cue.start + 0.001)
        if cue.end <= cue.start:
            cue.end = cue.start + 0.001

    # Bridge only very small gaps; longer pauses should remain visible.
    for index in range(len(prepared) - 1):
        gap = prepared[index + 1].start - prepared[index].end
        if MIN_CUE_GAP < gap < GAP_BRIDGE_THRESHOLD:
            prepared[index].end = prepared[index + 1].start - MIN_CUE_GAP

    # Enforce minimum duration and reading speed by extending into available
    # silence only. Cue starts are never moved later: subtitles must stay
    # anchored to the speech onset or the whole file drifts out of sync.
    for index, cue in enumerate(prepared):
        cue.end = max(cue.end, cue.start + 0.001)

        cap = cue.start + MAX_CUE_DURATION
        if index + 1 < len(prepared):
            cap = min(cap, prepared[index + 1].start - MIN_CUE_GAP)
        if audio_duration > 0:
            cap = min(cap, audio_duration)

        cjk = _use_cjk_layout(language, cue.text)
        max_cps = MAX_CPS_CJK if cjk else MAX_CPS_LATIN
        desired_end = max(cue.end, cue.start + MIN_CUE_DURATION)
        if max_cps > 0:
            desired_end = max(desired_end, cue.start + len(cue.text) / max_cps)
        desired_end = min(desired_end, cue.start + MAX_CUE_DURATION)

        if cap > cue.start:
            cue.end = min(desired_end, cap)
        else:
            cue.end = max(cue.end, cue.start + 0.001)

    result: List[Segment] = []
    dropped = 0
    for cue in prepared:
        if cue.end <= cue.start:
            dropped += 1
            continue
        if audio_duration > 0 and cue.start >= audio_duration:
            dropped += 1
            continue
        text = _wrap_text(cue.text, language)
        if not text:
            continue
        result.append(Segment(cue.start, cue.end, text))

    if not result:
        return []
    if dropped or invalid_inputs:
        print(
            f"[subtitles] Warning: dropped {dropped + invalid_inputs} cue(s) "
            "outside the media range or with invalid timestamps.",
            file=sys.stderr,
        )
    print(
        f"[subtitles] normalized {source_count} segment(s) into {len(result)} cue(s)",
        flush=True,
    )
    return result


def words_to_segments(
    words: List[Dict[str, Any]],
    language: Optional[str],
    max_gap: float = 1.0,
    max_duration: float = MAX_CUE_DURATION,
    max_lines: int = MAX_CUE_LINES,
) -> List[Segment]:
    """Group word-level timestamps into subtitle-sized segments."""
    word_texts = [(word.get("text") or "").strip() for word in words]
    cjk = _is_cjk_language(language, [text for text in word_texts if text])
    unspaced_cjk = _has_unspaced_cjk("".join(word_texts))
    line_width = CJK_LINE_WIDTH if cjk else LATIN_LINE_WIDTH
    max_width = line_width * max_lines

    segments: List[Segment] = []
    current: List[Any] = []  # (start, end, text)
    pending_prefix: List[str] = []

    def current_text() -> str:
        return _join_words(
            [word[2] for word in current], language, cjk=unspaced_cjk
        )

    def flush():
        if not current:
            return
        text = current_text()
        if text:
            start = min(float(word[0]) for word in current)
            end = max(float(word[1]) for word in current)
            start = max(0.0, start)
            segments.append(Segment(start, max(start, end), text))
        current.clear()

    def sentence_flush():
        if not current:
            return
        text = current_text()
        if not _has_sentence_end(text):
            return
        cue_width = _visual_width(text)
        cue_duration = max(float(word[1]) for word in current) - min(
            float(word[0]) for word in current
        )
        # Keep tiny interjections ("Wait.") with the following sentence instead
        # of flashing them on screen alone.
        if len(current) > 1 or cue_width >= 12 or cue_duration >= MIN_CUE_DURATION:
            flush()

    for word in words:
        text = (word.get("text") or "").strip()
        if not text:
            continue
        is_punctuation = bool(_PUNCT_ONLY_RE.match(text))
        timestamp = word.get("timestamp")

        start = None
        end = None
        if timestamp and len(timestamp) == 2:
            raw_start, raw_end = timestamp
            if raw_start is not None and raw_end is not None:
                try:
                    start = max(0.0, float(raw_start))
                    end = max(start, float(raw_end))
                except (TypeError, ValueError):
                    start = end = None
                if start is not None and not (
                    math.isfinite(start) and math.isfinite(end)
                ):
                    start = end = None

        # A standalone punctuation token belongs to the previous word/prefix.
        if is_punctuation:
            if current:
                cue_start, cue_end, existing = current[-1]
                if end is not None:
                    cue_end = max(cue_end, end)
                current[-1] = (cue_start, cue_end, existing + text)
                sentence_flush()
            elif pending_prefix:
                pending_prefix[-1] += text
            continue

        if start is None or end is None:
            if current:
                previous_end = max(float(word[1]) for word in current)
                current.append((previous_end, previous_end, text))
                sentence_flush()
            else:
                # Keep leading unaligned words so they are not silently lost.
                pending_prefix.append(text)
            continue

        if pending_prefix:
            prefix = _join_words(
                pending_prefix, language, cjk=unspaced_cjk
            )
            current.append((start, start, prefix))
            pending_prefix = []

        if current:
            gap = start - max(float(word[1]) for word in current)
            duration = end - min(float(word[0]) for word in current)
            candidate = _join_words(
                [word[2] for word in current] + [text],
                language,
                cjk=unspaced_cjk,
            )
            if (
                gap > max_gap
                or duration > max_duration
                or _visual_width(candidate) > max_width
                or not _fits_two_lines(candidate, language)
            ):
                flush()

        current.append((start, end, text))
        sentence_flush()

    if pending_prefix:
        prefix = _join_words(pending_prefix, language, cjk=unspaced_cjk)
        if current:
            current.append((current[-1][1], current[-1][1], prefix))
        elif segments:
            last = segments[-1]
            last.text = _join_words(
                [last.text, prefix], language, cjk=unspaced_cjk
            )
        else:
            segments.append(Segment(0.0, 0.0, prefix))

    flush()
    return segments


def transcribe_with_whisper(model, audio_path: str, task: str, language: Optional[str]) -> Transcript:
    segments_iter, info = model.transcribe(
        audio_path,
        task=task,
        language=language,
        vad_filter=True,
    )
    print(f"Detected language: '{info.language}' (probability: {info.language_probability:.2f})")
    segments = []
    for seg in segments_iter:
        segment = Segment(float(seg.start), float(seg.end), seg.text.strip())
        segments.append(segment)
        print(f"[{format_timestamp_srt(segment.start)} --> {format_timestamp_srt(segment.end)}] {segment.text}")
    text = "\n".join(seg.text for seg in segments)
    return Transcript(
        segments=segments,
        text=text,
        language=info.language,
        language_probability=info.language_probability,
    )


def transcribe_with_cohere(
    processor,
    model,
    audio_path: str,
    language: Optional[str],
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

    # Run in small batches so the logs show progress and a slow chunk/host is visible
    # without waiting for the entire file. Greedy decoding is per row, so batching
    # does not change the transcript.
    sequence_parts = []
    word_timestamp_parts = []
    word_boundary_parts = []
    generation_started = time.monotonic()
    with torch.inference_mode():
        for batch_index, start in enumerate(range(0, total_chunks, batch_size), start=1):
            end = min(start + batch_size, total_chunks)
            batch_inputs = {}
            for key, value in inputs.items():
                if torch.is_tensor(value):
                    # Only slice genuinely batched tensors; leave per-request
                    # tensors untouched.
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

            print(
                f"[cohere] batch {batch_index}/{num_batches}: "
                f"chunks {start + 1}-{end}/{total_chunks}",
                flush=True,
            )
            started = time.monotonic()
            batch_output = model.generate(**batch_inputs, return_alignment_logits=True)
            elapsed = time.monotonic() - started
            # Keep sequences and alignment logits on CPU: align_word_timestamps
            # runs on CPU, and holding one file's logits in VRAM can add
            # several GB on long transcripts.
            sequence_parts.append(batch_output.sequences.detach().to("cpu"))
            alignment = getattr(batch_output, "alignment_logits", None)
            if alignment is not None:
                if alignment.word_timestamp_logits is not None:
                    word_timestamp_parts.append(
                        alignment.word_timestamp_logits.detach().to("cpu")
                    )
                if getattr(alignment, "word_boundary_logits", None) is not None:
                    word_boundary_parts.append(
                        alignment.word_boundary_logits.detach().to("cpu")
                    )
            print(
                f"[cohere] batch {batch_index}/{num_batches} done in {elapsed:.1f}s "
                f"({elapsed / (end - start):.1f}s/chunk, "
                f"seq_len={batch_output.sequences.shape[1]})",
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

    # A batch that stops early can be shorter than the others; pad before joining.
    pad_token_id = processor.tokenizer.pad_token_id or 0
    max_sequence_length = max(part.shape[1] for part in sequence_parts)
    sequences = torch.cat(
        [
            torch.nn.functional.pad(
                part,
                (0, max_sequence_length - part.shape[1]),
                value=pad_token_id,
            )
            for part in sequence_parts
        ],
        dim=0,
    )
    alignment_logits = None
    if word_timestamp_parts:
        alignment_logits = SimpleNamespace(
            word_timestamp_logits=torch.cat(word_timestamp_parts, dim=0),
            word_boundary_logits=(
                torch.cat(word_boundary_parts, dim=0)
                if len(word_boundary_parts) == len(word_timestamp_parts)
                else None
            ),
        )
    outputs = SimpleNamespace(sequences=sequences, alignment_logits=alignment_logits)

    chunk_texts = processor.decode(outputs.sequences, skip_special_tokens=True)
    decoded_texts = processor.decode(
        outputs.sequences,
        skip_special_tokens=True,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
    text = decoded_texts[0] if decoded_texts else ""

    aligned: Dict[str, Any] = {}
    alignment_logits = getattr(outputs, "alignment_logits", None)
    if alignment_logits is not None:
        aligned_batch = processor.align_word_timestamps(
            chunk_texts,
            alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        if aligned_batch:
            aligned = aligned_batch[0]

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

    for seg in segments:
        print(f"[{format_timestamp_srt(seg.start)} --> {format_timestamp_srt(seg.end)}] {seg.text}")

    return Transcript(
        segments=segments,
        text=text,
        language=language or "auto",
    )


def main():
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
        choices=["auto", "float32", "bfloat16"],
        help="Cohere parameter dtype (auto: bfloat16, the checkpoint dtype)",
    )
    parser.add_argument("--language", type=str, default=None, help="Spoken language code, or auto to detect")
    parser.add_argument(
        "--transcript-mode",
        type=str,
        default="verbatim",
        choices=["verbatim", "clean"],
        help="Cohere transcript style (verbatim keeps fillers, clean removes them)",
    )

    args = parser.parse_args()

    requested_formats: List[str] = []
    for part in args.format.split(","):
        fmt = part.strip().lower()
        if fmt and fmt not in requested_formats:
            requested_formats.append(fmt)
    if "all" in requested_formats:
        requested_formats = ["srt", "txt", "csv"]
    invalid_formats = [
        fmt for fmt in requested_formats if fmt not in {"srt", "txt", "csv"}
    ]
    if not requested_formats or invalid_formats:
        parser.error(
            f"invalid --format value(s): {', '.join(invalid_formats) or args.format!r}; "
            "choose from txt,srt,csv,all"
        )

    urls = parse_urls(args.urls) if args.urls else []
    if not urls and not args.audio_path:
        print("Error: No URLs or --audio-path provided.", file=sys.stderr)
        sys.exit(1)

    engine = args.engine.lower()
    language = normalize_language(args.language)
    url_output_dir = args.output_dir or "youtube"

    if engine == "cohere":
        if args.translate:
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

    audio_files: List[str] = []
    if args.audio_path:
        audio_files = resolve_audio_files(args.audio_path)
        if not audio_files:
            print(f"Error: No audio files found matching: {args.audio_path}", file=sys.stderr)
            sys.exit(1)
        print(f"Found {len(audio_files)} audio file(s) to transcribe.")

    whisper_model = None
    cohere_processor = None
    cohere_model = None

    if engine == "cohere":
        cohere_model_id = resolve_cohere_model(args.model, args.cohere_model)
        cohere_processor, cohere_model = load_cohere_model(cohere_model_id, args.device, args.dtype)
    else:
        # Resolve model
        model_key = args.model.lower().strip()
        model_id = MODEL_MAP.get(model_key, args.model)
        print(f"Loading Whisper model: {model_id} (device={args.device}, compute_type={args.compute_type})...")
        from faster_whisper import WhisperModel
        whisper_model = WhisperModel(model_id, device=args.device, compute_type=args.compute_type)

    task = "translate" if args.translate else "transcribe"

    def transcribe_audio_file(audio_file: str) -> Transcript:
        if engine == "cohere":
            prepared_path, temp_path = prepare_audio_for_cohere(audio_file)
            try:
                # Probe the converted file too: m4a/mp4 duration is often
                # unavailable without ffprobe, but the WAV conversion succeeds.
                audio_duration = get_audio_duration(prepared_path)
                if audio_duration <= 0:
                    audio_duration = get_audio_duration(audio_file)
                result = transcribe_with_cohere(
                    cohere_processor,
                    cohere_model,
                    prepared_path,
                    language,
                    args.transcript_mode,
                    args.device,
                    args.cohere_batch_size,
                    audio_duration=audio_duration,
                )
            finally:
                if temp_path:
                    os.unlink(temp_path)
        else:
            audio_duration = get_audio_duration(audio_file)
            result = transcribe_with_whisper(whisper_model, audio_file, task, language)

        layout_language = result.language
        if engine == "whisper" and task == "translate":
            # Whisper translation always emits English, regardless of the
            # detected source language.
            layout_language = "en"
        elif not layout_language or layout_language == "auto":
            layout_language = language
        result.segments = normalize_segments(
            result.segments, layout_language, audio_duration
        )
        return result

    success_count = 0
    used_base_paths = set()

    def unique_base_path(base_path: str) -> str:
        candidate = base_path
        suffix = 2
        while candidate in used_base_paths:
            candidate = f"{base_path}_{suffix}"
            suffix += 1
        used_base_paths.add(candidate)
        return candidate

    # Process local audio file(s) if provided
    if args.audio_path:
        for idx, audio_file in enumerate(audio_files, start=1):
            raw_base = (
                args.output_filename
                if (args.output_filename and len(audio_files) == 1)
                else os.path.splitext(os.path.basename(audio_file))[0]
            )
            base_name = sanitize_filename(raw_base)
            audio_dir = os.path.dirname(audio_file)
            target_dir = args.output_dir or audio_dir or "."
            os.makedirs(target_dir, exist_ok=True)
            print("\n" + "=" * 60)
            print(f"[{idx}/{len(audio_files)}] Processing audio file: {audio_file}")
            print("=" * 60)
            try:
                result = transcribe_audio_file(audio_file)
            except Exception as e:
                print(f"Failed to process {audio_file}: {e}", file=sys.stderr)
                import traceback
                traceback.print_exc()
                continue

            base_path = unique_base_path(os.path.join(target_dir, base_name))
            if "srt" in requested_formats:
                write_srt(result.segments, f"{base_path}.srt")
                print(f"Saved: {base_path}.srt")
            if "txt" in requested_formats:
                write_txt(result.text, f"{base_path}.txt")
                print(f"Saved: {base_path}.txt")
            if "csv" in requested_formats:
                write_csv(result.segments, f"{base_path}.csv")
                print(f"Saved: {base_path}.csv")
            success_count += 1

    if urls:
        os.makedirs(url_output_dir, exist_ok=True)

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
                safe_title = sanitize_filename(title)
                print(f"Video Title: {title}")
                print(f"Audio file extracted: {audio_file}")

                result = transcribe_audio_file(audio_file)
                base_path = unique_base_path(
                    os.path.join(url_output_dir, safe_title)
                )

                if "srt" in requested_formats:
                    srt_path = f"{base_path}.srt"
                    write_srt(result.segments, srt_path)
                    print(f"Saved: {srt_path}")

                if "txt" in requested_formats:
                    txt_path = f"{base_path}.txt"
                    write_txt(result.text, txt_path)
                    print(f"Saved: {txt_path}")

                if "csv" in requested_formats:
                    csv_path = f"{base_path}.csv"
                    write_csv(result.segments, csv_path)
                    print(f"Saved: {csv_path}")

                success_count += 1
                print(f"Finished transcribing: {title}")

            except Exception as e:
                print(f"Failed to process {url}: {e}", file=sys.stderr)
                import traceback
                traceback.print_exc()

    total_targets = len(audio_files) + len(urls)
    print("\n" + "=" * 60)
    print(f"Batch transcription complete. Succeeded: {success_count}/{total_targets}")
    print("=" * 60)

    if success_count == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
