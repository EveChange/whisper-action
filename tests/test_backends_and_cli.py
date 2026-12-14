"""Unit tests for Whisper/Cohere backend helpers and CLI utilities."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import transcribe as t


class _FakeTensor:
    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = rows

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.rows[0]) if self.rows else 0)

    def __getitem__(self, item: slice) -> _FakeTensor:
        return _FakeTensor(self.rows[item])

    def to(self, *args: object, **kwargs: object) -> _FakeTensor:
        return self

    def detach(self) -> _FakeTensor:
        return self

    def is_floating_point(self) -> bool:
        return False


def _build_fake_torch() -> types.ModuleType:
    from contextlib import nullcontext

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTensor
    fake_torch.is_tensor = lambda value: isinstance(value, _FakeTensor)
    fake_torch.cat = lambda parts, dim=0: _FakeTensor(
        [row for part in parts for row in part.rows]
    )
    fake_torch.nn = SimpleNamespace(
        functional=SimpleNamespace(
            pad=lambda tensor, padding, value=0: _FakeTensor(
                [row + [value] * padding[1] for row in tensor.rows]
            )
        )
    )
    fake_torch.inference_mode = nullcontext
    return fake_torch


class BackendAndCliTests(unittest.TestCase):
    def test_cohere_batching_with_fake_torch(self) -> None:
        class FakeProcessor:
            def __init__(self) -> None:
                self.tokenizer = SimpleNamespace(pad_token_id=2)

            def apply_transcription_request(
                self, audio_path: str, language: str | None = None, transcript_mode: str | None = None
            ) -> dict[str, object]:
                return {
                    "input_features": _FakeTensor([[i] for i in range(10)]),
                    "attention_mask": _FakeTensor([[1] for _ in range(10)]),
                    "decoder_input_ids": _FakeTensor([[7] for _ in range(10)]),
                    "audio_chunk_index": [(0, i) for i in range(10)],
                }

            def decode(
                self, sequences: _FakeTensor, *args: object, audio_chunk_index: object = None, **kwargs: object
            ) -> list[str]:
                self.assert_seq_count = len(sequences.rows)
                if audio_chunk_index is None:
                    return ["word"] * 10
                return ["word " * 10]

            def align_word_timestamps(
                self,
                texts: list[str],
                logits: SimpleNamespace,
                attention_mask: _FakeTensor,
                language: str | None = None,
                audio_chunk_index: list[tuple[int, int]] | None = None,
            ) -> list[dict[str, object]]:
                assert len(texts) == 10
                assert len(logits.word_timestamp_logits.rows) == 10
                assert len(attention_mask.rows) == 10
                assert audio_chunk_index is not None and len(audio_chunk_index) == 10
                return [{"chunks": [{"text": "word", "timestamp": (10.0, 11.0)}]}]

        class FakeModel:
            device = "cpu"
            dtype = None

            def __init__(self) -> None:
                self.calls: list[int] = []

            def generate(self, **batch: object) -> SimpleNamespace:
                chunk_idx = batch["audio_chunk_index"]
                assert isinstance(chunk_idx, list)
                n = len(chunk_idx)
                self.calls.append(n)
                seq_len = 5 if n == 3 else 3
                return SimpleNamespace(
                    sequences=_FakeTensor([[1] * seq_len for _ in range(n)]),
                    alignment_logits=SimpleNamespace(
                        word_timestamp_logits=_FakeTensor([[0] for _ in range(n)]),
                        word_boundary_logits=_FakeTensor([[0, 0] for _ in range(n)]),
                    ),
                )

        model = FakeModel()
        with patch.dict(sys.modules, {"torch": _build_fake_torch()}):
            result = t.transcribe_with_cohere(
                FakeProcessor(),
                model,
                "fake.ogg",
                "en",
                "clean",
                "cpu",
                batch_size=3,
            )
        self.assertEqual(model.calls, [3, 3, 3, 1])
        self.assertEqual(len(result.segments), 1)

    def test_whisper_preserves_full_text_without_word_timestamps(self) -> None:
        class FakeWhisperModel:
            def transcribe(self, audio_path: str, **kwargs: object) -> tuple[list[SimpleNamespace], SimpleNamespace]:
                self.kwargs = kwargs
                segs = [
                    SimpleNamespace(start=0.0, end=1.0, text=" First sentence. ", words=None),
                    SimpleNamespace(start=1.2, end=2.4, text=" Second sentence. ", words=None),
                ]
                info = SimpleNamespace(language="en", language_probability=0.99)
                return segs, info

        fake_model = FakeWhisperModel()
        result = t.transcribe_with_whisper(
            fake_model,
            "audio.wav",
            "transcribe",
            "en",
            word_timestamps=False,
        )
        self.assertNotIn("word_timestamps", fake_model.kwargs)
        self.assertEqual(result.text, "First sentence.\nSecond sentence.")
        self.assertEqual(len(result.segments), 2)

    def test_whisper_segments_to_words_does_not_glue_across_segments_or_sentences(self) -> None:
        raw_segments = [
            SimpleNamespace(
                start=0.0,
                end=1.0,
                text="I don't know.",
                words=[
                    SimpleNamespace(word=" I", start=0.0, end=0.2),
                    SimpleNamespace(word=" don", start=0.2, end=0.4),
                    SimpleNamespace(word="'t", start=0.4, end=0.5),
                    SimpleNamespace(word=" know.", start=0.5, end=0.9),
                ],
            ),
            SimpleNamespace(
                start=1.1,
                end=2.0,
                text="Goodbye",
                words=[
                    SimpleNamespace(word="Goodbye", start=1.1, end=1.5),
                ],
            ),
            SimpleNamespace(
                start=2.2,
                end=3.0,
                text="Fallback segment",
                words=[],
            ),
        ]
        words = t._whisper_segments_to_words(raw_segments)
        self.assertEqual(
            [w["text"] for w in words],
            ["I", "don't", "know.", "Goodbye", "Fallback segment"],
        )
        self.assertEqual(words[1]["timestamp"], (0.2, 0.5))

    def test_whisper_subword_merge_preserves_start_when_prev_start_is_none(self) -> None:
        raw_segments = [
            SimpleNamespace(
                start=0.0,
                end=1.5,
                text="don't",
                words=[
                    SimpleNamespace(word=" don", start=None, end=None),
                    SimpleNamespace(word="'t", start=1.0, end=1.4),
                ],
            )
        ]
        words = t._whisper_segments_to_words(raw_segments)
        self.assertEqual(words, [{"text": "don't", "timestamp": (1.0, 1.4)}])

    def test_transcribe_file_ignores_missing_temp_cleanup_error(self) -> None:
        class FakeBackend:
            engine = "cohere"
            task = "transcribe"
            cohere_processor = None
            cohere_model = None

        args = SimpleNamespace(
            transcript_mode="clean",
            device="cpu",
            cohere_batch_size=8,
            word_timestamps=True,
        )
        with (
            patch.object(t, "prepare_audio_for_cohere", return_value=("/tmp/missing.wav", "/tmp/missing.wav")),
            patch.object(t, "get_audio_duration", return_value=1.0),
            patch.object(
                t,
                "transcribe_with_cohere",
                return_value=t.Transcript(segments=[t.Segment(0.0, 1.0, "Hi.")], text="Hi.", language="en"),
            ),
            patch("os.unlink", side_effect=FileNotFoundError("already removed")),
        ):
            result = t.transcribe_file(FakeBackend(), "in.m4a", args, "en")
        self.assertEqual(result.text, "Hi.")

    def test_cli_helpers_and_filenames(self) -> None:
        self.assertEqual(t.sanitize_filename("CON"), "_CON")
        self.assertEqual(t.sanitize_filename("..."), "transcript")
        self.assertEqual(t.sanitize_filename("a/b:c?d"), "abcd")

        self.assertIsNone(t.normalize_language("auto"))
        self.assertIsNone(t.normalize_language("  "))
        self.assertEqual(t.normalize_language(" JA "), "ja")

        self.assertEqual(
            t.parse_urls("https://a.com, https://b.com\nhttps://a.com http://c.com"),
            ["https://a.com", "https://b.com", "http://c.com"],
        )

        self.assertEqual(
            t.resolve_cohere_model("", "cohere-nano"),
            "CohereLabs/cohere-transcribe-2.0-nano",
        )
        self.assertEqual(
            t.resolve_cohere_model("cohere-2b", ""),
            "CohereLabs/cohere-transcribe-2.0",
        )

        parser = t.build_parser()
        self.assertEqual(t.parse_formats("all", parser), ["srt", "txt", "csv"])
        self.assertEqual(t.parse_formats("srt,txt,srt", parser), ["srt", "txt"])

        used: set[str] = set()
        self.assertEqual(t.unique_base_path("/tmp/out", used), "/tmp/out")
        self.assertEqual(t.unique_base_path("/tmp/out", used), "/tmp/out_2")

    def test_write_outputs_and_resolve_audio_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio_a = os.path.join(tmp, "a.wav")
            audio_b = os.path.join(tmp, "b.mp3")
            ignored = os.path.join(tmp, "notes.txt")
            for p in (audio_a, audio_b, ignored):
                with open(p, "wb") as f:
                    f.write(b"0")

            resolved = t.resolve_audio_files(tmp)
            self.assertEqual(resolved, [audio_a, audio_b])

            transcript = t.Transcript(
                segments=[t.Segment(0.0, 1.0, "Hello world.")],
                text="Hello world.",
            )
            base = os.path.join(tmp, "out")
            t.write_outputs(transcript, base, ["srt", "txt", "csv"])
            for ext in ("srt", "txt", "csv"):
                self.assertTrue(os.path.isfile(f"{base}.{ext}"))

    def test_cpu_bf16_detection_and_cohere_dtype_resolution(self) -> None:
        self.assertTrue(t.cpu_has_native_bf16({"avx2", "avx512_bf16"}))
        self.assertTrue(t.cpu_has_native_bf16({"avx2", "amx_bf16"}))
        self.assertFalse(t.cpu_has_native_bf16({"avx2", "fma"}))

        self.assertEqual(
            t.resolve_cohere_dtype("auto", "cpu", bf16_supported=True),
            "bfloat16",
        )
        with self.assertRaises(SystemExit):
            t.resolve_cohere_dtype("auto", "cpu", bf16_supported=False)
        self.assertEqual(
            t.resolve_cohere_dtype("float32", "cpu", bf16_supported=False),
            "float32",
        )
        self.assertEqual(
            t.resolve_cohere_dtype("auto", "cuda", cuda_bf16_supported=True),
            "bfloat16",
        )
        self.assertEqual(
            t.resolve_cohere_dtype("auto", "cuda", cuda_bf16_supported=False),
            "float16",
        )
        self.assertEqual(
            t.resolve_cohere_dtype("float16", "cuda"),
            "float16",
        )
        with self.assertRaises(SystemExit):
            t.resolve_cohere_dtype("float16", "cpu")
        with self.assertRaises(ValueError):
            t.resolve_cohere_dtype("fp16", "cpu")

        with patch.object(t.platform, "system", return_value="Windows"):
            self.assertEqual(t.resolve_cohere_dtype("auto", "cpu"), "bfloat16")

        with (
            patch.object(t.platform, "system", return_value="Darwin"),
            patch.object(
                t.subprocess,
                "run",
                return_value=SimpleNamespace(returncode=0, stdout="1\n"),
            ),
        ):
            self.assertTrue(t.cpu_has_native_bf16())

        fake_cpuinfo = io.StringIO("processor\t: 0\nflags\t\t: fpu avx2 avx512_bf16\n")
        with patch("builtins.open", return_value=fake_cpuinfo):
            self.assertEqual(t.get_cpu_flags(), {"fpu", "avx2", "avx512_bf16"})

    def test_filter_pending_audio_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "audio"), exist_ok=True)
            for ext in ("srt", "txt", "csv"):
                with open(os.path.join(tmp, "audio", f"a b.{ext}"), "w", encoding="utf-8") as f:
                    f.write("ok")
            candidates = ["/audio/a  b?.ogg", "/audio/2.ogg"]
            self.assertEqual(
                t.filter_pending_audio_files(candidates, ["all"], output_root=tmp),
                ["/audio/2.ogg"],
            )
            self.assertEqual(
                t.filter_pending_audio_files(["audio/a  b?.ogg"], ["srt"], output_root=tmp),
                [],
            )

    def test_load_cohere_model_threads_and_device_map(self) -> None:
        class FakeModel:
            def eval(self) -> None:
                pass

        calls: dict[str, object] = {}

        fake_torch = _build_fake_torch()
        fake_torch.bfloat16 = "bf16"
        fake_torch.float16 = "fp16"
        fake_torch.float32 = "fp32"
        fake_torch.cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: False)
        fake_torch.set_num_threads = lambda n: calls.__setitem__("threads", n)
        fake_torch.get_num_threads = lambda: calls.get("threads", 2)
        fake_torch.get_num_interop_threads = lambda: 2
        fake_torch.backends = SimpleNamespace(mkldnn=SimpleNamespace(is_available=lambda: True))

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoProcessor = SimpleNamespace(from_pretrained=lambda model_id: "proc")
        fake_transformers.AutoModelForSpeechSeq2Seq = SimpleNamespace(
            from_pretrained=lambda model_id, **kwargs: (
                calls.__setitem__("from_pretrained", (model_id, kwargs)) or FakeModel()
            )
        )

        with patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}):
            proc, _ = t.load_cohere_model("CohereLabs/cohere-transcribe-2.0", "cpu", "float32", threads=4)
            self.assertEqual(proc, "proc")
            self.assertEqual(calls["threads"], 4)
            self.assertEqual(
                calls["from_pretrained"],
                ("CohereLabs/cohere-transcribe-2.0", {"dtype": "fp32"}),
            )

            t.load_cohere_model("CohereLabs/cohere-transcribe-2.0", "cuda", "auto")
            self.assertEqual(
                calls["from_pretrained"],
                ("CohereLabs/cohere-transcribe-2.0", {"dtype": "fp16", "device_map": "cuda"}),
            )

    def test_cli_parses_dtype_float16_and_threads(self) -> None:
        parser = t.build_parser()
        args = parser.parse_args(["--audio-path", "a.ogg", "--dtype", "float16", "--threads", "4"])
        self.assertEqual(args.dtype, "float16")
        self.assertEqual(args.threads, 4)


if __name__ == "__main__":
    unittest.main()
