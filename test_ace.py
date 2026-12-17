"""Offline tests (no GPU): .venv/bin/python -m unittest"""
import io
import math
import pathlib
import struct
import subprocess
import tempfile
import unittest
import unittest.mock
import wave

import acelib

EXAMPLE = (acelib.ROOT / "example.txt").read_text(encoding="utf-8").rstrip("\n")


def tone():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(48000)
        w.writeframes(b"".join(struct.pack("<hh", *[int(9000 * math.sin(i / 20))] * 2) for i in range(48000)))
    return buf.getvalue()


def pcm(path):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-"],
                          capture_output=True, check=True).stdout


class Plan(unittest.TestCase):
    def test_prompt_is_the_exact_suffix(self):
        for prompt in (EXAMPLE, "Mispelt  house ;= \n\n x 0xABCD", "trailing space "):
            for placement in acelib.PLACEMENTS:
                p = acelib.plan(prompt, ["Intro - Hiss", "Outro"], placement)
                self.assertTrue(p["caption"].endswith(prompt))
        self.assertEqual(acelib.plan(EXAMPLE)["caption"], EXAMPLE)

    def test_limit_boundary(self):
        self.assertEqual(acelib.plan("é" * 4061, rewrite=True)["codepoints"], 4096)
        with self.assertRaises(acelib.AceError):
            acelib.plan("é" * 4062, rewrite=True)
        acelib.plan("é" * 2048)
        with self.assertRaises(acelib.AceError):
            acelib.plan("é" * 2049)

    def test_rejects_bad_input(self):
        for kw in ({"sections": ["a]b"]}, {"sections": ["a\nb"]}, {"seed": -1}, {"seed": 2**32}, {"duration": 601},
                   {"duration": float("nan")}, {"loop_depth": 4}, {"steps": 0}, {"placement": "x"}, {"bpm": 10},
                   {"key": "H minor"}, {"key": "C\nbpm: 1"}, {"meter": 1}):
            with self.assertRaises(acelib.AceError, msg=kw):
                acelib.plan("x", **kw)

    def test_only_one_trailing_newline_is_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d, "p.txt")
            for raw, want in ((b"a\n\n", "a\n"), (b"a\r\n", "a"), (b"a ", "a ")):
                f.write_bytes(raw)
                self.assertEqual(acelib.read_prompt(f), want)


class Files(unittest.TestCase):
    def test_metadata_round_trip_and_lossless_audio(self):
        wav = tone()
        prompts = (EXAMPLE, "q\"uo'te\\ = ; # \n\n two lines 0xAB ", ("é—z " * 1000) + "0xABCD")
        with tempfile.TemporaryDirectory() as d:
            for n, prompt in enumerate(prompts):
                for fmt in acelib.FORMATS:
                    record = {**acelib.plan(prompt, ["Intro - Hiss"], seed=7, rewrite=True), "title": "t"}
                    path = acelib.encode(wav, record, fmt, pathlib.Path(d, f"{n}.{fmt}"))
                    self.assertEqual(acelib.read_params(path), record, (n, fmt))
                    self.assertEqual(acelib.read_prompt(path), prompt)
                    if fmt != "mp3":
                        self.assertEqual(pcm(path), wav[44:])
            self.assertFalse(list(pathlib.Path(d).glob(".ace-*")))

    def test_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            record = {**acelib.plan("x"), "title": "t"}
            target = pathlib.Path(d, "a.mp3")
            paths = [acelib.encode(tone(), record, "mp3", target).name for _ in range(3)]
            self.assertEqual(paths, ["a.mp3", "a-2.mp3", "a-3.mp3"])

    def test_names_cannot_escape(self):
        for name in ("../x", "/x", ".x", ""):
            with self.assertRaises(acelib.AceError):
                acelib.target_path(acelib.plan("x"), "mp3", None, name)

    def test_unusable_folder_fails_before_generating(self):
        with self.assertRaises(acelib.AceError):
            acelib.target_path(acelib.plan("x"), "mp3", "/proc/nope")


class Continue(unittest.TestCase):
    def test_state_is_cut_at_the_requested_second(self):
        import base64, struct
        n = 100
        codes = struct.pack(f"<{n}i", *range(n))
        latents = b"".join(struct.pack("<128f", *[i] * 128) for i in range(n))
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(acelib, "STATES", pathlib.Path(d, "s")):
            key = acelib.save_state({"artifacts": [{"id": "ace_music.state", "payload": base64.b64encode(codes + latents).decode(),
                                                    "meta": {"frames": "100", "plan": "p", "caption": EXAMPLE, "lyrics": ""}}]})
            track = acelib.encode(tone(), {**acelib.plan(EXAMPLE, ["Intro"]), "title": "t", "state": key}, "mp3", pathlib.Path(d, "a.mp3"))
            p = acelib.plan(None, continue_from=track, continue_at=2)
            self.assertEqual((p["prompt"], p["sections"], p["continued_from"]["frames"]), (EXAMPLE, ["Intro"], 50))
            self.assertEqual(acelib.target_path(p, "mp3", d).name, "t-extended.mp3")
            a = acelib.state_artifact(p["continued_from"])
            self.assertEqual(a["meta"]["frames"], "50")
            self.assertEqual(base64.b64decode(a["payload"]), codes[:200] + latents[:50 * 512])
            for at in (0.5, 4.1):
                with self.assertRaises(acelib.AceError):
                    acelib.plan(None, continue_from=track, continue_at=at)

    def test_default_cuts_a_closing_fade(self):
        def track(d, gains):
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(2), w.setsampwidth(2), w.setframerate(48000)
                for g in gains:
                    w.writeframes(b"".join(struct.pack("<hh", *[int(9000 * g * math.sin(i / 20))] * 2) for i in range(48000)))
            path = pathlib.Path(d, "f.wav")
            path.write_bytes(buf.getvalue())
            return path
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(acelib.before_fade(track(d, [1] * 8 + [.3, .1])), 8)
            self.assertEqual(acelib.before_fade(track(d, [1] * 4 + [.1, .1] + [1] * 4)), 10)

    def test_track_without_state_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            track = acelib.encode(tone(), {**acelib.plan("x"), "title": "t", "state": None}, "mp3", pathlib.Path(d, "a.mp3"))
            with self.assertRaises(acelib.AceError):
                acelib.plan(None, continue_from=track)


class Render(unittest.TestCase):
    def test_repeated_names_get_matching_titles(self):
        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(
                acelib, "synthesize", return_value=(tone(), "test", {})), unittest.mock.patch.object(
                acelib, "save_state", return_value=None):
            for want in ("x", "x-2", "x-3"):
                path = pathlib.Path(acelib.render(acelib.plan("p"), "flac", d, "x")["path"])
                self.assertEqual((path.stem, acelib.read_params(path)["title"]), (want, want))

    def test_broken_engine_reply_is_a_clear_error(self):
        for error in (ValueError("not JSON"), acelib.http.client.IncompleteRead(b"")):
            with unittest.mock.patch.multiple(acelib, start=unittest.mock.DEFAULT, health=lambda: None,
                                              _call=unittest.mock.Mock(side_effect=error)):
                with self.assertRaises(acelib.AceError):
                    acelib.synthesize(acelib.plan("p"))


if __name__ == "__main__":
    unittest.main()
