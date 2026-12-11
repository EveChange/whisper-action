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
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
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


def sanitize_filename(name: str) -> str:
    """Sanitize video title for use as a filesystem filename."""
    name = re.sub(r'[\\/*?:"<>|]', "", name)
    name = name.strip()
    return name if name else "transcript"


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds into SRT timestamp HH:MM:SS,mmm."""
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
        for i, seg in enumerate(segments, start=1):
            start = format_timestamp_srt(seg.start)
            end = format_timestamp_srt(seg.end)
            text = seg.text.strip()
            f.write(f"{i}\n{start} --> {end}\n{text}\n\n")


def write_txt(text: str, filepath: str):
    with open(filepath, "w", encoding="utf-8") as f:
        if text:
            f.write(text.strip() + "\n")


def write_csv(segments: List[Any], filepath: str):
    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "end", "text"])
        for seg in segments:
            writer.writerow([round(seg.start, 2), round(seg.end, 2), seg.text.strip()])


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
        "outtmpl": os.path.join(temp_dir, "%(title)s.%(ext)s"),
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
        info = ydl.extract_info(url, download=True)
        title = info.get("title", "audio")
        # yt-dlp creates a .wav file after postprocessing
        expected_wav = os.path.join(temp_dir, f"{title}.wav")
        if not os.path.exists(expected_wav):
            # Find any .wav in temp_dir
            for f in os.listdir(temp_dir):
                if f.endswith(".wav"):
                    expected_wav = os.path.join(temp_dir, f)
                    break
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
        return 0.0


_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_SENTENCE_END_RE = re.compile(r"[.!?。！？…][\"')\]]*$")


def _is_cjk_text(texts: List[str]) -> bool:
    text = "".join(texts)
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return False
    cjk = sum(1 for c in chars if _CJK_RE.match(c))
    return cjk / len(chars) > 0.5


def _join_words(texts: List[str], language: Optional[str]) -> str:
    """Join word tokens with spaces, except for Chinese/Japanese which are unspaced."""
    if language in ("zh", "ja") or (language is None and _is_cjk_text(texts)):
        return "".join(texts)
    return " ".join(texts)


def words_to_segments(
    words: List[Dict[str, Any]],
    language: Optional[str],
    max_gap: float = 1.0,
    max_duration: float = 10.0,
    max_chars: int = 84,
) -> List[Segment]:
    """Group word-level timestamps into subtitle-sized segments."""
    segments: List[Segment] = []
    current: List[Any] = []  # (start, end, text)

    def flush():
        if not current:
            return
        text = _join_words([w[2] for w in current], language)
        segments.append(Segment(float(current[0][0]), float(current[-1][1]), text))
        current.clear()

    for word in words:
        text = (word.get("text") or "").strip()
        if not text:
            continue
        ts = word.get("timestamp")
        if not ts or len(ts) != 2 or ts[0] is None or ts[1] is None:
            if current:
                prev_end = current[-1][1]
                current.append((prev_end, prev_end, text))
                if _SENTENCE_END_RE.search(text):
                    flush()
            continue
        start = max(0.0, float(ts[0]))
        end = max(start, float(ts[1]))
        if current:
            gap = start - float(current[-1][1])
            duration = end - float(current[0][0])
            chars = len(_join_words([w[2] for w in current] + [text], language))
            if gap > max_gap or duration > max_duration or chars > max_chars:
                flush()
        current.append((start, end, text))
        if _SENTENCE_END_RE.search(text):
            flush()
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
    inputs = inputs.to(model.device, dtype=model.dtype)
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
                    batch_inputs[key] = value[start:end]
                elif isinstance(value, list):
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
            sequence_parts.append(batch_output.sequences)
            alignment = getattr(batch_output, "alignment_logits", None)
            if alignment is not None:
                if alignment.word_timestamp_logits is not None:
                    word_timestamp_parts.append(alignment.word_timestamp_logits)
                if getattr(alignment, "word_boundary_logits", None) is not None:
                    word_boundary_parts.append(alignment.word_boundary_logits)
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
                torch.cat(word_boundary_parts, dim=0) if word_boundary_parts else None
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
        segments = [Segment(0.0, get_audio_duration(audio_path), text)]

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
    parser.add_argument("--output-dir", type=str, default="youtube", help="Output directory")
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

    urls = parse_urls(args.urls) if args.urls else []
    if not urls and not args.audio_path:
        print("Error: No URLs or --audio-path provided.", file=sys.stderr)
        sys.exit(1)

    engine = args.engine.lower()
    language = normalize_language(args.language)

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

    os.makedirs(args.output_dir, exist_ok=True)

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

    requested_formats = [f.strip().lower() for f in args.format.split(",")]
    if "all" in requested_formats:
        requested_formats = ["srt", "txt", "csv"]

    task = "translate" if args.translate else "transcribe"

    def transcribe_audio_file(audio_file: str) -> Transcript:
        if engine == "cohere":
            prepared_path, temp_path = prepare_audio_for_cohere(audio_file)
            try:
                return transcribe_with_cohere(
                    cohere_processor,
                    cohere_model,
                    prepared_path,
                    language,
                    args.transcript_mode,
                    args.device,
                    args.cohere_batch_size,
                )
            finally:
                if temp_path:
                    os.unlink(temp_path)
        return transcribe_with_whisper(whisper_model, audio_file, task, language)

    success_count = 0

    # Process local audio file(s) if provided
    if args.audio_path:
        for idx, audio_file in enumerate(audio_files, start=1):
            base_name = args.output_filename if (args.output_filename and len(audio_files) == 1) else os.path.splitext(os.path.basename(audio_file))[0]
            audio_dir = os.path.dirname(audio_file)
            target_dir = args.output_dir if (args.output_dir and args.output_dir != "youtube") else (audio_dir or ".")
            os.makedirs(target_dir, exist_ok=True)
            print("\n" + "=" * 60)
            print(f"[{idx}/{len(audio_files)}] Processing audio file: {audio_file}")
            print("=" * 60)
            result = transcribe_audio_file(audio_file)

            base_path = os.path.join(target_dir, base_name)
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
                base_path = os.path.join(args.output_dir, safe_title)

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
