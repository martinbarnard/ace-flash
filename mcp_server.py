"""MCP server (stdio) for local ACE Music v1 Flash generation. See README.md."""
import itertools
import json
import os
import subprocess
import sys
import threading
import time
from typing import Annotated, Literal

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field

import acelib

mcp = MCPServer("ace-flash", instructions="""\
Local instrumental music generation with ACE Music v1 Flash. Powered by ACE Music: https://acemusic.ai
Send prompts exactly as written, without correcting, translating or tidying them; odd spellings may be deliberate.
Prefer prompt_file, so the text is never retyped. If you must pass prompt inline, copy it exactly and compare the
returned receipt. To restructure a track, write short `sections` such as "Intro - Sparse Rhodes"; leave them out to
send the prompt untouched. Generation takes roughly 0.7 s per second of audio, so call generate, then wait.
To extend a track, set continue_from; leave the prompt out to carry on in the same vein, or give a new one to evolve it.
For anything over about 4 minutes use generate_long. It works in parts, saves each one as it goes and joins them.""")


class Track(BaseModel):
    """One track to generate. Give exactly one of prompt_file or prompt (or neither, when continuing a track)."""
    prompt_file: Annotated[str | None, Field(description="Preferred. Path to a UTF-8 text file, or to a track made here (reuses its embedded prompt)")] = None
    prompt: Annotated[str | None, Field(description="Inline prompt, copied exactly")] = None
    continue_from: Annotated[str | None, Field(description="Track made here to carry on from. The new file holds the whole track; tempo, metre and key are kept")] = None
    continue_at: Annotated[float | None, Field(ge=1, description="Second to carry on from, dropping what follows. Default is the end, or just before a closing fade-out")] = None
    sections: Annotated[list[str], Field(description='Section tags without brackets, e.g. "Intro - Sparse Rhodes". Roughly 3-4 up to 60 s, 5-6 up to 150 s, 6-8 up to 240 s, 8-11 up to 420 s')] = []
    placement: Annotated[Literal["caption_prefix", "lyric_skeleton", "structure_line"], Field(description="Where section tags go")] = "caption_prefix"
    duration: Annotated[float, Field(ge=1, le=600, description="Seconds, or seconds to add when continuing; the model may end early")] = 60
    seed: Annotated[int | None, Field(ge=0, le=4294967295, description="Random when omitted; always recorded")] = None
    format: Annotated[Literal["mp3", "flac", "wav"], Field(description="mp3 is 320 kbps; flac is lossless")] = "mp3"
    out_dir: Annotated[str | None, Field(description="Absolute folder; default is the project's out/")] = None
    name: Annotated[str | None, Field(description="File name without extension; existing files are never replaced")] = None
    bpm: Annotated[int | None, Field(ge=30, le=300, description="Set this when the prompt names a tempo; otherwise the model picks one")] = None
    key: Annotated[str | None, Field(description='Set this when the prompt names a key, e.g. "F minor"')] = None
    meter: Annotated[int | None, Field(ge=2, le=12, description="Beats per bar")] = None
    rewrite: Annotated[bool | None, Field(description="true lets the model replace the prompt with its own description, which can drift to another genre")] = None
    steps: Annotated[int, Field(ge=1, le=50, description="Diffusion steps")] = 15
    sampler: Literal["ab3", "euler"] = "ab3"
    loop_depth: Annotated[int, Field(ge=1, le=3)] = 2
    score: Annotated[bool, Field(description="Plan an ABC score first; much slower")] = False


class LongTrack(BaseModel):
    """A track of any length, made in parts. Give prompt_file or prompt; leave both out to carry on with a named track.

    When carrying on, settings that are left out stay as they were.
    """
    prompt_file: Annotated[str | None, Field(description="Preferred. Path to a UTF-8 text file, or to a track made here (reuses its embedded prompt)")] = None
    prompt: Annotated[str | None, Field(description="Inline prompt, copied exactly")] = None
    duration: Annotated[float, Field(ge=20, description="Approximate total length in seconds, including parts that already exist")]
    name: Annotated[str | None, Field(description="Folder and file name. If it already holds parts, work carries on from the last one")] = None
    part: Annotated[float | None, Field(ge=20, le=180, description="Approximate length of each part in seconds; default 90")] = None
    sections: Annotated[list[str], Field(description='Section tags for the whole track, spread evenly over its parts, e.g. "Intro - Sparse Rhodes"')] = []
    placement: Annotated[Literal["caption_prefix", "lyric_skeleton", "structure_line"] | None, Field(description="Where section tags go; default caption_prefix")] = None
    seed: Annotated[int | None, Field(ge=0, le=4294967295, description="Random when omitted. Change it to get a different continuation after deleting parts")] = None
    format: Annotated[Literal["mp3", "flac", "wav"] | None, Field(description="Default mp3, or the format of existing parts")] = None
    out_dir: Annotated[str | None, Field(description="Absolute folder that gets the <name> folder; default is the project's out/")] = None
    bpm: Annotated[int | None, Field(ge=30, le=300, description="Set this when the prompt names a tempo; otherwise the model picks one")] = None
    key: Annotated[str | None, Field(description='Set this when the prompt names a key, e.g. "F minor"')] = None
    meter: Annotated[int | None, Field(ge=2, le=12, description="Beats per bar")] = None
    rewrite: Annotated[bool | None, Field(description="true lets the model replace the prompt with its own description")] = None


jobs = {}
ids = itertools.count(1)
changed = threading.Condition()
FINAL = ("done", "failed", "cancelled")


def worker():
    while True:
        with changed:
            job = next((j for j in jobs.values() if j["state"] == "queued"), None)
            if job is None:
                changed.wait()
                continue
            job["state"] = "waiting"
            # A separate process, so closing this session never loses a track in progress.
            child = job["child"] = subprocess.Popen(
                [sys.executable, acelib.__file__], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        last = {}
        try:
            with child.stdin as pipe:
                json.dump(job["work"], pipe)
            for line in child.stdout:
                last = json.loads(line)
                if "progress" in last:
                    with changed:
                        job["progress"] = last["progress"]
                if "started" in last:
                    with changed:
                        if job["state"] == "waiting":
                            job.update(state="running", started=time.monotonic())
        except (OSError, ValueError) as e:
            last = {"error": str(e)}
        child.wait()
        with changed:
            if job["state"] == "stopping" and "result" not in last:
                job.update(state="cancelled")
            elif job["state"] != "cancelled":
                if "result" in last:
                    job.update(state="done", result=last["result"])
                else:
                    job.update(state="failed", error=last.get("error", f"generation process exited with code {child.returncode}"))
            changed.notify_all()


def view(job):
    out = {"job": job["id"], "state": job["state"], "seed": job["seed"]}
    if job["state"] in ("running", "stopping") and "started" in job:
        out["running_seconds"] = round(time.monotonic() - job["started"], 1)
    return out | {k: job[k] for k in ("progress", "result", "error") if k in job}


def given_prompt(track, optional):
    given = (track.prompt_file is not None) + (track.prompt is not None)
    if given > 1 or (given == 0 and not optional):
        raise acelib.AceError("give exactly one of prompt_file or prompt")
    return track.prompt if track.prompt_file is None else acelib.read_prompt(track.prompt_file)


def prepare(track):
    prompt = given_prompt(track, optional=track.continue_from is not None)
    params = acelib.plan(prompt, track.sections, track.placement, track.duration, track.seed, track.steps,
                         track.sampler, track.loop_depth, track.score, track.continue_from, track.continue_at,
                         track.rewrite, track.bpm, track.key, track.meter)
    target = (track.format, track.out_dir, track.name)
    acelib.target_path(params, *target)  # fail now, not after generating
    return {"seed": params["seed"], "work": {"params": params, "target": target}, "receipt": {
        "codepoints": f"{params['codepoints']}/{acelib.LIMIT}", "prompt_receipt": acelib.prompt_receipt(params["prompt"])}}


def prepare_long(track):
    options = dict(prompt=given_prompt(track, optional=track.name is not None), total=track.duration, name=track.name,
                   fmt=track.format, out_dir=track.out_dir, sections=track.sections, seed=track.seed, part=track.part,
                   placement=track.placement, rewrite=track.rewrite, bpm=track.bpm, key=track.key, meter=track.meter)
    planned = acelib.plan_long(**options)  # fail now, not after generating
    options.update(seed=planned["seed"], name=planned["name"])
    return {"seed": planned["seed"], "work": {"long": options}, "receipt": {
        "folder": str(planned["folder"]), "existing_parts": len(planned["parts"]), "parts_to_make": len(planned["plans"]),
        "prompt_receipt": acelib.prompt_receipt(planned["prompt"])}}


def submit(tracks, prepare=prepare):
    prepared = []
    for n, track in enumerate(tracks, 1):
        try:
            prepared.append(prepare(track))
        except acelib.AceError as e:
            raise ToolError(f"track {n}: {e}" if len(tracks) > 1 else str(e)) from None
    out = []
    with changed:
        for p in prepared:
            job = {"id": f"job-{next(ids)}", "state": "queued", **p}
            jobs[job["id"]] = job
            out.append({"job": job["id"], "seed": p["seed"], **p["receipt"]})
        changed.notify_all()
    return out


def pick(job_ids):
    missing = [j for j in job_ids if j not in jobs]
    if missing:
        raise ToolError(f"unknown job: {', '.join(missing)} (jobs are forgotten when this server restarts)")
    return [jobs[j] for j in job_ids] if job_ids else list(jobs.values())


@mcp.tool()
def generate(track: Track) -> dict:
    """Queue one instrumental track and return its job id straight away. Follow with wait."""
    return submit([track])[0]


@mcp.tool()
def generate_long(track: LongTrack) -> dict:
    """Queue a track of any length, made in parts that each continue the one before. Follow with wait.

    Writes <name>/<name>_01, _02... as they finish, then <name>/<name>_full. Calling it again with the same name carries
    on after a cancel or failure. To redo a part, the user deletes it and every later part first; then use a new seed.
    """
    return submit([track], prepare_long)[0]


@mcp.tool()
def generate_batch(tracks: Annotated[list[Track], Field(min_length=1, max_length=50)],
                   variations: Annotated[int, Field(ge=1, le=20, description="Copies of each track with fresh random seeds")] = 1) -> dict:
    """Queue several tracks, run one after another. If any is invalid, none are queued."""
    if variations > 1 and any(t.seed is not None for t in tracks):
        raise ToolError("leave seed out when asking for variations")
    if len(tracks) * variations > 100:
        raise ToolError("at most 100 tracks per call")
    return {"jobs": submit([t for t in tracks for _ in range(variations)])}


@mcp.tool()
async def wait(jobs: Annotated[list[str], Field(description="Job ids; empty means all")] = [],
         timeout: Annotated[float, Field(ge=0, le=600, description="Seconds; 0 just reports state")] = 50) -> dict:
    """Wait for jobs to finish, then return file paths. On timeout it returns current states; call it again.

    "waiting" means another session is using the engine.
    """
    picked = pick(jobs)
    deadline = time.monotonic() + timeout
    while not (finished := all(j["state"] in FINAL for j in picked)) and time.monotonic() < deadline:
        await anyio.sleep(0.25)
    with changed:
        return {"finished": finished, "jobs": [view(j) for j in picked]}


@mcp.tool()
def cancel(jobs: Annotated[list[str], Field(min_length=1)]) -> dict:
    """Cancel jobs. A single track that is already generating runs to the end; a long track stops after its current part."""
    with changed:
        picked = pick(jobs)
        for job in picked:
            if job["state"] == "queued":
                job["state"] = "cancelled"
            elif "long" in job["work"] and job["state"] in ("waiting", "running"):
                job["state"] = "stopping"  # cancelled once the process has exited
                job["child"].terminate()
            elif job["state"] == "waiting":
                job["state"] = "cancelled"
                job["child"].terminate()
        changed.notify_all()
        return {"jobs": [view(j) for j in picked]}


@mcp.tool()
def inspect(path: str) -> dict:
    """Read the exact prompt, seed and settings embedded in a track made here."""
    try:
        return acelib.read_params(path)
    except acelib.AceError as e:
        raise ToolError(str(e)) from None


@mcp.tool()
def engine(action: Literal["status", "load", "unload", "stop"] = "status") -> dict:
    """Check the engine, load the model ahead of time, unload it to free GPU memory, or stop the engine.

    The engine starts by itself when needed and unloads the model after 5 idle minutes.
    """
    try:
        if action == "load":
            acelib.synthesize(acelib.plan("Warm-up tone.", duration=1, seed=0), wait=False)
        elif action == "unload":
            acelib.unload()
        elif action == "stop":
            acelib.stop()
    except acelib.AceError as e:
        raise ToolError(str(e)) from None
    with changed:
        states = [j["state"] for j in jobs.values()]
    return {"engine": acelib.health() or "stopped", "gpu": acelib.gpu(),
            "jobs": {s: states.count(s) for s in ("queued", "waiting", "running", "stopping", *FINAL)}}


if __name__ == "__main__":
    threading.Thread(target=worker, daemon=True).start()
    try:
        mcp.run()
    finally:
        with changed:  # a track in progress finishes in its own process; one that has not started is dropped
            for job in jobs.values():
                if job["state"] == "waiting":
                    job["child"].terminate()
            sys.stdout.flush()
            os._exit(0)
