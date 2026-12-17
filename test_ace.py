"""Offline tests (no GPU): .venv/bin/python -m unittest"""
import io
import math
import os
import pathlib
import struct
import subprocess
import tempfile
import time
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


def fake_engine(asked, shortfall=0):
    """Stands in for synthesize: every sample holds the number of its frame, so joins can be checked exactly."""
    def synthesize(params, on_start=lambda: None, wait=True):
        on_start()
        asked.append(params)
        codes = []
        if "continued_from" in params:
            payload = acelib.base64.b64decode(acelib.state_artifact(params["continued_from"])["payload"])
            codes = list(struct.unpack(f"<{len(payload) // acelib.FRAME_BYTES}i", payload[:len(payload) // 129]))
        first = codes[-1] + 1 if codes else 0
        codes += range(first, first + int(params["duration"] * acelib.FPS) - shortfall)
        payload = struct.pack(f"<{len(codes)}i", *codes) + b"".join(struct.pack("<f", c) * 128 for c in codes)
        wav = acelib._wav(b"".join(struct.pack("<hh", c, c) * 1920 for c in codes))
        return wav, "test", {"artifacts": [{"id": "ace_music.state", "payload": acelib.base64.b64encode(payload).decode(),
                                            "meta": {"frames": str(len(codes)), "plan": "p"}}]}
    return synthesize


class Long(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out, self.asked = folder.name, []
        for name, value in (("STATES", pathlib.Path(folder.name, "state")), ("synthesize", fake_engine(self.asked)),
                            ("STOP_FILE", pathlib.Path(folder.name, "stop"))):
            patch = unittest.mock.patch.object(acelib, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def make(self, total, prompt="p", **kw):
        return acelib.render_long(prompt, total, **{"name": "x", "out_dir": self.out, "part": 30, "fmt": "flac", **kw})

    def frames(self, path):
        data = pcm(path)
        return [struct.unpack_from("<h", data, i)[0] for i in range(0, len(data) - 4 * 192000, acelib.WAV_FRAME)]  # not the fade

    def test_joins_are_exact_and_only_the_last_part_ends(self):
        result = self.make(200, sections=["Intro", "Main", "Outro"])
        self.assertAlmostEqual(result["audio_seconds"], 200, delta=1)  # the total is approximate
        self.assertEqual(self.frames(result["path"]), list(range(round(result["audio_seconds"] * acelib.FPS) - 100)))
        self.assertEqual(["plan_duration" in p for p in self.asked], [True] * (len(self.asked) - 1) + [False])
        self.assertLessEqual(max(p["continued_from"]["frames"] for p in self.asked[1:]), acelib.CONTEXT)
        self.assertEqual((self.asked[0]["sections"], self.asked[-1]["sections"]), (["Intro"], ["Outro"]))
        with self.assertRaisesRegex(acelib.AceError, "joined from parts"):
            acelib.resumable(result["path"])

    def test_stop_resume_and_redo(self):
        with self.assertRaisesRegex(acelib.AceError, "stopped after part 2"):
            self.make(120, stopped=lambda: len(self.asked) == 2)
        result = self.make(120, prompt=None, fmt=None)
        self.assertEqual(len(self.asked), 4)
        self.assertEqual(self.frames(result["path"]), list(range(120 * acelib.FPS - 100)))
        with self.assertRaisesRegex(acelib.AceError, "finished"):
            self.make(300)
        pathlib.Path(result["path"]).unlink()  # a join that failed is done again without generating
        self.assertEqual(self.make(None, prompt=None)["parts"], 4)
        self.assertEqual(len(self.asked), 4)
        folder = pathlib.Path(self.out, "x")
        (folder / "x_03.flac").unlink()
        with self.assertRaisesRegex(acelib.AceError, "part 03 is missing"):
            self.make(300)
        (folder / "x_04.flac").unlink()
        result = self.make(180, seed=5)
        self.assertEqual(pathlib.Path(result["path"]).name, "x_full-2.flac")
        self.assertEqual(self.frames(result["path"]), list(range(180 * acelib.FPS - 100)))

    def test_settings_carry_over(self):
        with self.assertRaises(acelib.AceError):
            self.make(90, "é" * 3000, rewrite=True, steps=9, sections=["A", "B", "C"], fmt="mp3", stopped=lambda: bool(self.asked))
        self.make(None, None, name="x.mp3", part=None, fmt=None)
        self.assertEqual([(p["rewrite"], p["steps"], p["sections"]) for p in self.asked],
                         [(True, 9, [s]) for s in "ABC"])
        self.assertTrue(pathlib.Path(self.out, "x", "x_full.mp3").is_file())

    def test_parts_that_end_too_soon_are_tried_again(self):
        short = fake_engine([], shortfall=28 * acelib.FPS)
        good = acelib.synthesize
        calls = []

        def flaky(params, on_start):
            calls.append(params)
            return (short if len(calls) in (2, 3) else good)(params, on_start)
        with unittest.mock.patch.object(acelib, "synthesize", flaky):
            result = self.make(90)
        self.assertEqual(len(calls), 5)
        self.assertEqual(self.frames(result["path"]), list(range(90 * acelib.FPS - 100)))
        with unittest.mock.patch.object(acelib, "synthesize", short), self.assertRaisesRegex(acelib.AceError, "keeps ending"):
            self.make(90, name="y")

    def test_ace_down_stops_it_and_a_folder_has_one_writer(self):
        def down(part):
            with self.assertRaisesRegex(acelib.AceError, "already being worked on"):
                self.make(300)
            acelib.STOP_FILE.touch()
            os.utime(acelib.STOP_FILE, (time.time() + 5,) * 2)
        with self.assertRaisesRegex(acelib.AceError, "stopped after part 1"):
            self.make(90, report=down)

    def test_a_part_from_another_take_is_refused(self):
        self.make(90)
        folder = pathlib.Path(self.out, "x")
        (folder / "x_02.flac").write_bytes((folder / "x_03.flac").read_bytes())
        with self.assertRaisesRegex(acelib.AceError, "does not follow"):
            acelib.long_parts(folder, "x")

    def test_rebuilt_engine_is_still_recognised(self):
        with unittest.mock.patch.object(acelib.os, "readlink", return_value=f"{acelib.ROOT}/bin/audiocpp_server (deleted)"), \
                unittest.mock.patch.object(acelib, "PID_FILE", pathlib.Path(self.out, "pid")):
            acelib.PID_FILE.write_text("123")
            self.assertEqual(acelib._pid(), 123)
