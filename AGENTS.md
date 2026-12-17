# Notes for coding agents

Local ACE Music generation: a CLI (`ace.py`) and an MCP server (`mcp_server.py`) over one shared core (`acelib.py`),
which drives a patched audio.cpp server. Read `README.md` first for behaviour and limits.

## Commands

    ./build.sh                          # full setup; builds the engine and downloads 6.8 GB
    engine/build.sh                     # rebuild only the engine
    python3 -m unittest                 # offline tests, no GPU; run after every change
    ./ace.py gen example.txt --dry-run  # show the request without generating
    ./ace.py gen example.txt -d 10      # real generation; needs the GPU

## Rules

- Never change a user's prompt: no trimming, correcting or truncating. Going over a limit is an error.
- Never overwrite an existing track.
- `acelib.py` and `ace.py` use only the standard library, plus `ffmpeg` and `ffprobe`. Only `mcp_server.py` needs `.venv`.
- Put shared behaviour in `acelib.py`, so the CLI and MCP server stay the same.
- Raise `AceError` for problems the user can act on.
- Keep the engine on 127.0.0.1. It has no password.
- Keep "ACE Music" and https://acemusic.ai in `ace --help`, the MCP instructions and the README. The model licence
  requires it.
- Don't commit weights, binaries, tracks or saved state; `.gitignore` covers them.

## Long tracks

`render_long` in `acelib.py` saves two states per part: the part itself, and the last 120 seconds including a 2-second
tail that is not in the part's audio. The next part renders that tail again, so each join falls in audio both parts agree
on. Keep the two in step if you change `OVERLAP` or `CONTEXT`.

The model decides when to end from the planned length, not from what it hears. With 120 seconds of context and a plan of
270 seconds it stopped within 5 seconds every time; with 450 it never did. Keep `PLAN_AHEAD` large.

## Changing the engine

The patched source is in `engine/src` after a build. Edit it there, rebuild with `engine/build.sh`, then save the change:

    git -C engine/src diff > engine/continuation.patch

`engine/build.sh` reuses `engine/src` if it exists, so delete that folder to test the patch from scratch. Stop the engine
with `./ace.py down` so the next run uses the new build. When moving to another audio.cpp version, update `tag` and
`commit` in `engine/build.sh`.

Check that the same prompt, settings and seed still give identical audio, unless the change is meant to alter it.
