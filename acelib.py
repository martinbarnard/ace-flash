"""Shared core for the ACE Music pipeline: prompts, engine control, encoding, metadata.

Standard library only, plus ffmpeg/ffprobe on PATH.
"""
import array
import base64
import contextlib
import fcntl
import glob
import hashlib
import http.client
import io
import json
import math
import os
import pathlib
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import wave

ROOT = pathlib.Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "server.json").read_text())
URL = f"http://{CONFIG['host']}:{CONFIG['port']}"
MODEL = CONFIG["models"][0]
OUT = ROOT / "out"
STATES = ROOT / "state"  # resumable generation state, one pair of files per track
PID_FILE = ROOT / "server.pid"
LOCK_FILE = ROOT / "engine.lock"
STOP_FILE = ROOT / "stop"  # touched by stop(), so long tracks do not start another part

LIMIT = 4096  # audio.cpp ace_music/session.cpp: code points, wrapper included
PLAN_LIMIT = 2048  # characters, the official limit for a given plan description
PLACEMENTS = ("caption_prefix", "lyric_skeleton", "structure_line")
FPS = 25  # music frames per second
FRAME_BYTES = 4 + 128 * 4  # one int32 music code, then 128 float32 latents
WAV_HEADER, WAV_FRAME = 44, 48000 // FPS * 4  # bytes; 48 kHz 16-bit stereo
CONTEXT = 120 * FPS  # frames the model rereads when continuing
OVERLAP = 2 * FPS  # frames at the end of a part that the next part renders again, so the join falls in settled audio
PLAN_AHEAD = 600  # seconds every part but the last plans for. The model ends a piece by this number, even far too soon
FORMATS = ("mp3", "flac", "wav")
ATTRIBUTION = "Made with ACE Music v1 Flash - https://acemusic.ai"


class AceError(Exception):
    """A problem the caller can act on."""


# --- prompts -----------------------------------------------------------------

def read_prompt(path):
    """Prompt text from a UTF-8 file, or the one embedded in a generated track.

    Only a single trailing newline (the one editors add) is dropped.
    """
    path = pathlib.Path(path).expanduser()
    if not path.is_file():
        raise AceError(f"no such file: {path}")
    if path.suffix.lower().lstrip(".") in FORMATS:
        return read_params(path)["prompt"]
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as e:
        raise AceError(f"{path} is not UTF-8 text: {e}") from None
    return text[:-2] if text.endswith("\r\n") else text[:-1] if text.endswith("\n") else text


def codepoints(caption, lyrics):
    return len(f"# Caption\n{caption}\n\n# Lyric\n{lyrics or '[Instrumental]'}\n")


def plan(prompt, sections=(), placement="caption_prefix", duration=30.0, seed=None, steps=15,
         sampler="ab3", loop_depth=2, score=False, continue_from=None, continue_at=None,
         rewrite=None, bpm=None, key=None, meter=None):
    """Validate everything up front and return the full parameter record.

    With continue_from (a track made here) duration is the length to add, and prompt=None
    keeps that track's prompt and sections. continue_at is the second to carry on from;
    by default that is the end, or just before a closing fade-out.
    rewrite=True lets the model replace the prompt with its own description (the engine's stock
    behaviour). bpm, key and meter override the model's choice; a continuation keeps the old ones.
    """
    source = None
    if continue_from is not None:
        source, meta = resumable(continue_from)
        if score:
            raise AceError("score planning is not available when continuing")
        length = meta["frames"] / FPS
        at = min(length, before_fade(continue_from)) if continue_at is None else continue_at
        if not (math.isfinite(at) and 1 <= at <= length):
            raise AceError(f"continue_at must be between 1 and {length:g} seconds")
    elif continue_at is not None:
        raise AceError("continue_at needs a track to continue from")
    if prompt is None:
        if source is None:
            raise AceError("a prompt is required")
        prompt = source["prompt"]
        if not sections:
            sections, placement = source["sections"], source["placement"] or placement
        if rewrite is None:
            rewrite = source.get("rewrite", True)
    rewrite = bool(rewrite)
    if not rewrite and len(prompt) > PLAN_LIMIT:
        raise AceError(f"the prompt is {len(prompt)} characters; over {PLAN_LIMIT} the model cannot use it as its own "
                       "description. Shorten it, or set rewrite to let the model summarise it")
    if bpm is not None and not 30 <= bpm <= 300:
        raise AceError("bpm must be 30-300")
    if key is not None and not re.fullmatch(r"[A-G][#b♯♭]? (major|minor)", key):
        raise AceError('key must look like "F minor" or "B♭ major"')
    if meter is not None and not 2 <= meter <= 12:
        raise AceError("meter must be 2-12 beats per bar")
    sections = list(sections or ())
    if not prompt.strip():
        raise AceError("the prompt is empty")
    if "\0" in prompt:
        raise AceError("the prompt contains a NUL character")
    if placement not in PLACEMENTS:
        raise AceError(f"placement must be one of {', '.join(PLACEMENTS)}")
    for s in sections:
        if not s.strip() or any(c in s for c in "[]\r\n\0"):
            raise AceError(f"section {s!r} must be one non-empty line without square brackets")
    if not (math.isfinite(duration) and 1 <= duration <= 600):
        raise AceError("duration must be 1-600 seconds")
    if seed is None:
        seed = secrets.randbelow(2**32)
    if not 0 <= seed < 2**32:
        raise AceError("seed must be 0-4294967295")
    if not 1 <= steps <= 50:
        raise AceError("steps must be 1-50")
    if sampler not in ("ab3", "euler"):
        raise AceError("sampler must be ab3 or euler")
    if loop_depth not in (1, 2, 3):
        raise AceError("loop_depth must be 1, 2 or 3")

    caption, lyrics = prompt, ""
    if sections:
        tags = "\n".join(f"[{s}]" for s in sections)
        if placement == "caption_prefix":
            caption = f"{tags}\n\n{prompt}"
        elif placement == "lyric_skeleton":
            lyrics = tags
        else:
            caption = f"Structure: {' | '.join(sections)}\n\n{prompt}"
    used = codepoints(caption, lyrics)
    if used > LIMIT:
        raise AceError(f"{used} code points, {used - LIMIT} over the {LIMIT} limit; "
                       "shorten or drop sections (the prompt itself is never cut)")
    record = {
        "prompt": prompt, "sections": sections, "placement": placement if sections else None,
        "caption": caption, "lyrics": lyrics, "codepoints": used, "seed": seed, "duration": duration,
        "steps": steps, "sampler": sampler, "loop_depth": loop_depth, "score": score,
        "rewrite": rewrite, "bpm": bpm, "key": key, "meter": meter,
    }
    if source is not None:
        record["continued_from"] = {"title": source["title"], "state": source["state"], "frames": round(at * FPS)}
    return record


# --- resumable state ---------------------------------------------------------

def has_state(record):
    key = record.get("state") or ""
    return bool(re.fullmatch(r"[0-9a-f]{32}", key)) and (STATES / f"{key}.json").is_file()


def resumable(track):
    """(embedded record, state metadata) of a track that can be continued."""
    source = read_params(track)
    key = source.get("state")
    if "parts" in source:
        raise AceError(f"{track} was joined from parts; make it longer with a long track of the same name, "
                       "or continue one of its parts")
    if not has_state(source):
        raise AceError(f"{track} has no saved state, so it cannot be continued; regenerate it from its seed first")
    return source, json.loads((STATES / f"{key}.json").read_text())


def before_fade(track):
    """Second at which a closing fade-out begins, or the track's end. Looks at the last 20 s at most."""
    done = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(pathlib.Path(track).expanduser()),
                           "-ac", "1", "-ar", "8000", "-f", "s16le", "-"], capture_output=True)
    samples = array.array("h", done.stdout[:len(done.stdout) // 2 * 2])
    step = 4000  # half a second
    levels = [math.sqrt(sum(v * v for v in samples[i:i + step]) / step) for i in range(0, len(samples) - step + 1, step)]
    end = len(samples) / 8000
    if done.returncode or len(levels) < 10:
        return end if end >= 1 else math.inf
    floor = sorted(levels)[len(levels) // 2] * 10 ** (-5 / 20)  # 5 dB under the typical level
    for n in range(len(levels), max(len(levels) - 40, 2), -1):
        if levels[n - 1] >= floor:
            return end if n == len(levels) else n / 2
    return end


def cut_state(payload, meta, first, last):
    """Frames first to last of a state: the codes, then the latents."""
    total = meta["frames"]
    return (payload[first * 4:last * 4] + payload[(total + first * 128) * 4:(total + last * 128) * 4],
            {**meta, "frames": last - first})


def write_state(payload, meta):
    key = uuid.uuid4().hex
    STATES.mkdir(exist_ok=True)
    (STATES / f"{key}.bin").write_bytes(payload)
    (STATES / f"{key}.json").write_text(json.dumps(meta))
    return key


def engine_state(result):
    """(payload, metadata) of the state the engine returned, or None from an unpatched engine."""
    for artifact in result.get("artifacts", ()):
        if artifact["id"] == "ace_music.state":
            payload, meta = base64.b64decode(artifact["payload"]), dict(artifact["meta"])
            frames = int(meta["frames"])
            if len(payload) != frames * FRAME_BYTES:
                raise AceError("the engine returned a malformed state")
            return payload, {**meta, "frames": frames}
    return None


def save_state(result):
    state = engine_state(result)
    return write_state(*state) if state else None


def state_artifact(source):
    """Request artifact holding the first source["frames"] frames of a saved state."""
    base = STATES / source["state"]
    try:
        meta = json.loads(base.with_suffix(".json").read_text())
        payload = base.with_suffix(".bin").read_bytes()
    except FileNotFoundError:
        raise AceError("the saved state for this track has been deleted") from None
    payload, meta = cut_state(payload, meta, 0, source["frames"])
    return {"id": "ace_music.state", "kind": "custom", "payload": base64.b64encode(payload).decode(),
            "meta": {**meta, "frames": str(meta["frames"])}}


# --- engine ------------------------------------------------------------------

def _call(path, body=None, timeout=10):
    req = urllib.request.Request(URL + path, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise AceError(f"engine returned {e.code}: {e.read().decode(errors='replace')[:600]}") from None


def health():
    """Engine health, or None when it is not running."""
    try:
        return _call("/health", timeout=5)
    except (AceError, OSError, ValueError):
        return None


@contextlib.contextmanager
def engine_lock(wait=True):
    """One engine user at a time, across every process using this folder."""
    with open(LOCK_FILE, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise AceError("the engine is generating; wait for it or cancel queued jobs first") from None
        yield


def _pid():
    """PID of our engine, checked so a recycled PID is never signalled."""
    try:
        pid = int(PID_FILE.read_text())
        exe = pathlib.Path(os.readlink(f"/proc/{pid}/exe").removesuffix(" (deleted)"))  # rebuilt while running
    except (OSError, ValueError):
        return None
    return pid if exe == ROOT / "bin" / "audiocpp_server" else None


def start():
    """Start the engine if needed. Call with the engine lock held."""
    if health():
        return
    with open(ROOT / "server.log", "ab") as log:
        proc = subprocess.Popen([str(ROOT / "serve.sh")], stdin=subprocess.DEVNULL, stdout=log,
                                stderr=log, start_new_session=True)
    PID_FILE.write_text(str(proc.pid))
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if health():
            return
        if proc.poll() is not None:
            raise AceError(f"the engine exited with code {proc.returncode}; see {ROOT / 'server.log'}")
        time.sleep(0.5)
    raise AceError(f"the engine did not start within 120 s; see {ROOT / 'server.log'}")


def unload():
    with engine_lock(wait=False):
        return _call("/v1/tasks/unload_all_models", {}, timeout=60).get("unloaded", []) if health() else []


def stop():
    """Stop the engine. Long tracks being made stop too, after their current part."""
    STOP_FILE.touch()
    with engine_lock(wait=False):
        pid = _pid()
        if pid is None:
            if health():
                raise AceError("an engine is running but was not started from this folder; stop it yourself")
            return False
        os.kill(pid, signal.SIGTERM)
        for _ in range(100):
            if _pid() is None:  # fully exited, so its GPU memory is free too
                PID_FILE.unlink(missing_ok=True)
                return True
            time.sleep(0.1)
        raise AceError(f"engine process {pid} has not stopped yet")


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        name, used, total = out.stdout.strip().splitlines()[0].split(", ")
        return {"name": name, "used_mib": int(used), "total_mib": int(total)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def synthesize(params, on_start=lambda: None, wait=True):
    """Run one generation and return (wav bytes, engine version, raw result)."""
    options = {
        "duration_sec": params["duration"], "num_inference_steps": params["steps"],
        "sampler_mode": params["sampler"], "loop_depth": params["loop_depth"],
        "generate_score": "true" if params["score"] else "false",
    }
    if params["lyrics"]:
        options.update(lyrics=params["lyrics"], language="zxx")
    if not params["rewrite"]:
        options["plan_caption"] = params["prompt"]
    if "plan_duration" in params:
        options["plan_duration"] = params["plan_duration"]
    for option, name in (("bpm", "bpm"), ("keyscale", "key"), ("timesignature", "meter")):
        if params[name] is not None:
            options[option] = str(params[name])
    request = {"text": params["caption"], "seed": params["seed"], "options": options}
    if "continued_from" in params:
        request["artifacts"] = [state_artifact(params["continued_from"])]
    body = {"model": MODEL["id"], "request": request}
    with engine_lock(wait):
        on_start()
        start()
        version = (health() or {}).get("version", "unknown")
        try:
            result = _call("/v1/tasks/run", body, timeout=3600)
        except (OSError, ValueError, http.client.HTTPException) as e:
            raise AceError(f"lost the engine mid-generation ({e}); see {ROOT / 'server.log'}") from None
    if not result.get("audio"):
        raise AceError(f"the engine returned no audio; fields: {sorted(result)}")
    return base64.b64decode(result["audio"].split(",", 1)[-1]), version, result


# --- files -------------------------------------------------------------------

def _model_info():
    path = ROOT / MODEL["path"]
    sums = path.with_suffix(path.suffix + ".sha256")
    return {"file": path.name, "sha256": sums.read_text().split()[0] if sums.is_file() else None}


def _names(target):
    """target, then target-2, target-3..."""
    yield target
    for n in range(2, 10000):
        yield target.with_name(f"{target.stem}-{n}{target.suffix}")


def _publish(tmp, target):
    """Move tmp to target without ever replacing a file; takes the next free name."""
    for path in _names(target):
        try:
            os.link(tmp, path)
            return path
        except FileExistsError:
            continue
        except OSError:  # no hard links here (exFAT, some network shares)
            try:
                with open(tmp, "rb") as src, open(path, "xb") as dst:
                    shutil.copyfileobj(src, dst)
                return path
            except FileExistsError:
                continue
    raise AceError(f"too many files named like {target}")


def encode(audio, record, fmt, target, fade=0):
    """Write audio to target as fmt with the record embedded; returns the final path.

    audio is wav bytes to fade out over the last fade seconds, or a list of files in STATES to join.
    """
    packed = json.dumps(record)  # ASCII-escaped, so it survives any tag encoding
    tags = {"title": record["title"], "copyright": ATTRIBUTION}
    if fmt == "wav":  # RIFF INFO has no custom fields
        tags["comment"] = packed
        codec = ["-c:a", "pcm_s16le"]
    else:
        tags.update(comment=f"seed {record['seed']} | {record['prompt']}", PROMPT=record["prompt"],
                    SEED=str(record["seed"]), ACE_PARAMS=packed)
        codec = (["-c:a", "flac", "-compression_level", "8"] if fmt == "flac" else
                 ["-c:a", "libmp3lame", "-b:a", "320k", "-compression_level", "0", "-id3v2_version", "4"])
    fd, tmp = tempfile.mkstemp(prefix=".ace-", suffix=f".{fmt}", dir=target.parent)
    os.close(fd)
    listing = None
    try:
        if isinstance(audio, bytes):
            source = ["-f", "wav", "-i", "pipe:0"]
        else:
            fd, listing = tempfile.mkstemp(prefix=".join-", dir=STATES)  # names in it are relative to its folder
            with open(fd, "w") as f:
                f.writelines(f"file {path.name}\n" for path in audio)
            source, audio = ["-f", "concat", "-i", listing], None
        cmd = ["ffmpeg", "-hide_banner", "-v", "error", "-y", *source, "-map_metadata", "-1", *codec]
        if fade:
            cmd += ["-af", f"afade=t=out:st={max(0, (len(audio) - WAV_HEADER) / WAV_FRAME / FPS - fade):.3f}:d={fade}"]
        for key, value in tags.items():
            cmd += ["-metadata", f"{key}={value}"]
        done = subprocess.run([*cmd, tmp], input=audio or b"", capture_output=True)
        if done.returncode:
            raise AceError(f"ffmpeg failed: {done.stderr.decode(errors='replace')[-600:]}")
        os.chmod(tmp, 0o644)
        return _publish(tmp, target)
    finally:
        os.unlink(tmp)
        if listing:
            os.unlink(listing)


def read_params(path):
    """The full parameter record embedded in a generated track."""
    path = pathlib.Path(path).expanduser()
    if not path.is_file():
        raise AceError(f"no such file: {path}")
    done = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", str(path)],
                          capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise AceError(f"cannot read {path}: {done.stderr.strip()[-300:]}")
    tags = {k.lower(): v for k, v in json.loads(done.stdout).get("format", {}).get("tags", {}).items()}
    for key in ("ace_params", "comment"):
        with contextlib.suppress(KeyError, ValueError, TypeError):
            record = json.loads(tags[key])
            if "prompt" in record and "seed" in record:
                return record
    raise AceError(f"{path} has no ACE Music generation data")


def target_path(params, fmt, out_dir=None, name=None):
    if fmt not in FORMATS:
        raise AceError(f"format must be one of {', '.join(FORMATS)}")
    if name is None and "continued_from" in params:
        name = params["continued_from"]["title"][:200].removesuffix("-extended") + "-extended"
    elif name is None:
        words = re.findall(r"[a-z0-9]+", params["prompt"].lower())[:5]
        name = f"{'-'.join(words)[:50] or 'track'}-{params['seed']}"
    elif not name.strip() or name.startswith(".") or "/" in name or "\0" in name:
        raise AceError("name must be a plain file name without slashes or a leading dot")
    name = name.removesuffix(f".{fmt}")
    folder = pathlib.Path(out_dir).expanduser() if out_dir else OUT
    if not folder.is_absolute():
        raise AceError("out_dir must be an absolute path")
    if len(f"{name}.{fmt}".encode()) > 240:
        raise AceError("name is too long")
    try:  # prove the folder is usable before spending GPU time
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as e:
        raise AceError(f"cannot write to {folder}: {e.strerror}") from None
    return folder / f"{name}.{fmt}"


def render(params, fmt="mp3", out_dir=None, name=None, on_start=lambda: None):
    """Generate, encode and tag one track."""
    target = target_path(params, fmt, out_dir, name)
    began = time.monotonic()
    wav, version, result = synthesize(params, on_start)
    target = next((p for p in _names(target) if not p.exists()), target)  # so the title matches the file name
    record = {**params, "title": target.stem, "engine": f"audio.cpp {version}", "model": _model_info(),
              "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "attribution": ATTRIBUTION, "state": save_state(result)}
    if record["state"]:
        record["plan"] = json.loads((STATES / f"{record['state']}.json").read_text())["plan"]
    path = encode(wav, record, fmt, target)
    joined = {"joined_at": params["continued_from"]["frames"] / FPS} if "continued_from" in params else {}
    return {"path": str(path), **joined, "can_continue": record["state"] is not None, "seed": params["seed"],
            "format": fmt, "bytes": path.stat().st_size,
            "audio_seconds": round((len(wav) - 44) / (48000 * 4), 2), "took_seconds": round(time.monotonic() - began, 1)}


# --- long tracks -------------------------------------------------------------

def long_parts(folder, name):
    """Records of the parts already in a long track's folder, in order, each with its path."""
    found = {}
    for path in pathlib.Path(folder).glob("*"):
        m = re.fullmatch(re.escape(name) + r"_(\d{2,})", path.stem)
        if m and path.suffix.lstrip(".") in FORMATS:
            if int(m[1]) in found:
                raise AceError(f"two files claim to be part {m[1]} in {folder}")
            found[int(m[1])] = path
    parts, previous = [], None
    for n in range(1, len(found) + 1):
        if n not in found:
            raise AceError(f"part {n:02d} is missing in {folder}; delete every part after it to carry on from there")
        record = read_params(found[n])
        link = record.get("long")
        if not link or link["after"] != previous or not has_state(record) or not (STATES / f"{record['state']}.flac").is_file():
            raise AceError(f"{found[n].name} does not follow the part before it, or its saved state is gone; "
                           "delete it and every later part to carry on from there")
        parts.append({**record, "path": str(found[n])})
        previous = record["state"]
    return parts


def long_sections(sections, n, count):
    """The section tags that fall in part n (from 0) of count."""
    if not sections:
        return []
    first = n * len(sections) // count
    return sections[first:max(first + 1, (n + 1) * len(sections) // count)]


def plan_long(prompt, total=None, name=None, fmt=None, out_dir=None, sections=(), seed=None, part=None, **settings):
    """Validate a long track up front and work out the parts still to make.

    If the folder already holds parts of this name, the plan carries on from the last one, and whatever is not given
    here stays as it was. settings are plan's; None means not given.
    """
    parent = pathlib.Path(out_dir).expanduser() if out_dir else OUT
    if name:
        name = re.sub(rf"\.({'|'.join(FORMATS)})$", "", name)
    parts = long_parts(parent / name, name) if name and "/" not in name else []
    settings = {k: v for k, v in settings.items() if v is not None}
    if parts:
        last = parts[-1]["long"]
        prompt = parts[-1]["prompt"] if prompt is None else prompt
        total, part, seed = total or last["total"], part or last["part"], last["seed"] if seed is None else seed
        sections, settings = list(sections or last["sections"]), {**last["settings"], **settings}
        fmt = fmt or pathlib.Path(parts[-1]["path"]).suffix.lstrip(".")
    total, part, fmt, sections = total or 600, part or 90, fmt or "mp3", list(sections or ())
    if not (math.isfinite(part) and 20 <= part <= 180):
        raise AceError("part length must be 20-180 seconds")
    if not (math.isfinite(total) and total >= 20):
        raise AceError("a long track must be at least 20 seconds")
    if fmt == "wav" and total > 6 * 3600:
        raise AceError("WAV files cannot hold more than 6 hours; use flac")
    if prompt is None:
        raise AceError("a prompt is required")
    seed = plan(prompt, seed=seed, **settings)["seed"]
    name = target_path({"prompt": prompt, "seed": seed}, fmt, out_dir, name).stem
    folder = parent / name
    missing = total * FPS - sum(p["long"]["frames"] for p in parts)
    if parts and parts[-1]["long"]["next"] is None:  # the ending is there, so at most the joined file is missing
        for path in folder.glob(f"{glob.escape(name)}_full*"):
            if read_params(path).get("last_part") == parts[-1]["state"]:
                raise AceError(f"this track is finished: {path}. To make it longer, delete "
                               f"{pathlib.Path(parts[-1]['path']).name}, which holds the ending, and ask for a longer total")
        count = len(parts)
    elif missing < 10 * FPS:
        raise AceError(f"the parts already last {total - missing / FPS:.0f} s; ask for a longer total")
    else:
        count = len(parts) + max(1, round(missing / FPS / part))
    # Check every part's prompt now, not an hour in.
    plans = [plan(prompt, long_sections(sections, n, count), duration=missing / FPS / (count - len(parts)),
                  seed=(seed + 1000 * n) % 2**32, **settings) for n in range(len(parts), count)]
    return {"prompt": prompt, "total": total, "name": name, "fmt": fmt, "out_dir": out_dir, "sections": sections, "seed": seed,
            "part": part, "settings": settings, "folder": folder, "parts": parts, "plans": plans, "count": count}


def _render_part(params, before, final, on_start):
    """Generate one part, trying again when the model ends the piece too soon.

    Returns (params used, wav, engine version, state payload, state metadata).
    """
    context = before["long"]["context"] if before else 0
    wanted = params["duration"] = round(params["duration"] + (0 if final else OVERLAP / FPS) - (OVERLAP / FPS if before else 0), 2)
    if before:
        params["continued_from"] = {"title": before["title"], "state": before["long"]["next"], "frames": context}
    best = None
    for attempt in range(4):
        tried = {**params, "seed": (params["seed"] + attempt) % 2**32}
        if not final or attempt >= 2:  # an ending that keeps coming too soon is replaced by a fade-out
            tried["plan_duration"] = PLAN_AHEAD
        wav, version, result = synthesize(tried, on_start)
        state = engine_state(result)
        if state is None:
            raise AceError("long tracks need the patched engine; see engine/build.sh")
        new = (state[1]["frames"] - context) / FPS
        if best is None or new > best[0]:
            best = new, (tried, wav, version, *state)
        if new >= (wanted / 2 if final else wanted - 1):
            break
    if best[0] < 10 and best[0] < wanted - 1:
        raise AceError("the model keeps ending the piece here; run it again with another seed, or delete the last part first")
    return best[1]


def render_long(prompt, total=None, report=lambda part: None, on_start=lambda: None, stopped=lambda: False, **options):
    """Generate a track of about total seconds in parts, each continuing the one before. Options are plan_long's.

    Writes <name>/<name>_01, _02... and then <name>_full. It stops before the next part if stopped() says so or
    ace down was used; finished parts are kept.
    """
    began_at = time.time()
    job = plan_long(prompt, total, **options)
    folder, name, fmt = job["folder"], job["name"], job["fmt"]
    folder.mkdir(exist_ok=True)
    lock = os.open(folder, os.O_RDONLY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise AceError(f"{folder} is already being worked on") from None
        # Look again now that nobody else can add parts.
        job = plan_long(**{k: job[k] for k in ("prompt", "total", "name", "fmt", "out_dir", "sections", "seed", "part")},
                        **job["settings"])
        parts, count = job["parts"], job["count"]
        done = sum(p["long"]["frames"] for p in parts)
        for n, params in enumerate(job["plans"], len(parts) + 1):
            if stopped() or (STOP_FILE.exists() and STOP_FILE.stat().st_mtime > began_at):
                raise AceError(f"stopped after part {n - 1}; run it again with the same name to carry on")
            began, final, before = time.monotonic(), n == count, parts[-1] if parts else None
            params, wav, version, payload, meta = _render_part(params, before, final, on_start)
            context = before["long"]["context"] if before else 0
            skip, end = context - OVERLAP if before else 0, meta["frames"]
            stop = end if final else end - OVERLAP
            following = None if final else write_state(*cut_state(payload, meta, max(0, end - CONTEXT), end))
            key = write_state(*cut_state(payload, meta, skip, stop))
            target = target_path(params, fmt, str(folder), f"{name}_{n:02d}")
            record = {**params, "title": target.stem, "engine": f"audio.cpp {version}", "model": _model_info(),
                      "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "attribution": ATTRIBUTION, "state": key,
                      "plan": meta["plan"],
                      "long": {"after": before["state"] if before else None, "next": following,
                               "context": min(end, CONTEXT), "frames": stop - skip,
                               **{k: job[k] for k in ("total", "part", "seed", "sections", "settings")}}}
            audio = _wav(wav[WAV_HEADER + skip * WAV_FRAME:WAV_HEADER + stop * WAV_FRAME])
            # The model was cut off rather than ending by itself, so fade out.
            fade = 4 if final and end - context >= int(params["duration"] * FPS) else 0
            lossless = encode(audio, record, "flac", STATES / f"{key}.flac", fade)  # kept for the full version
            path = encode([lossless], record, fmt, target)
            parts.append({**record, "path": str(path)})
            done += stop - skip
            report({"part": n, "parts": count, "path": str(path), "audio_seconds": round((stop - skip) / FPS, 2),
                    "total_seconds": round(done / FPS, 2), "took_seconds": round(time.monotonic() - began, 1)})
        target = next(p for p in _names(folder / f"{name}_full.{fmt}") if not p.exists())
        record = {**plan(job["prompt"], seed=job["seed"], **job["settings"]), "sections": job["sections"],
                  "duration": round(done / FPS, 2), "title": target.stem, "model": _model_info(), "attribution": ATTRIBUTION,
                  "state": None, "parts": [p["title"] for p in parts], "last_part": parts[-1]["state"]}
        path = encode([STATES / f"{p['state']}.flac" for p in parts], record, fmt, target)
        return {"path": str(path), "parts": len(parts), "audio_seconds": round(done / FPS, 2), "seed": job["seed"]}
    finally:
        os.close(lock)


def _wav(pcm):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(pcm)
    return buffer.getvalue()


def prompt_receipt(prompt):
    """Lets a caller check that a prompt arrived unchanged."""
    return {"characters": len(prompt), "sha256": hashlib.sha256(prompt.encode()).hexdigest(), "ends_with": prompt[-24:]}


if __name__ == "__main__":  # one queued job for mcp_server.py: JSON on stdin, JSON lines on stdout
    job = json.load(sys.stdin)
    stop_asked = []

    def started():
        if "long" in job:  # from here a cancel lets the current part finish
            signal.signal(signal.SIGTERM, lambda *_: stop_asked.append(True))
        tell({"started": True})

    def tell(message):
        with contextlib.suppress(BrokenPipeError):  # the session that asked may be gone; the track is saved anyway
            print(json.dumps(message), flush=True)

    try:
        if "long" in job:
            done = {"result": render_long(**job["long"], report=lambda part: tell({"progress": part}), on_start=started, stopped=lambda: bool(stop_asked))}
        else:
            done = {"result": render(job["params"], *job["target"], on_start=started)}
    except Exception as e:
        done = {"error": str(e) or repr(e)}
    tell(done)
