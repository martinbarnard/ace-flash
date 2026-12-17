# ace-flash

Make instrumental music on your own Linux PC with [ACE Music](https://acemusic.ai) v1 Flash, from the command line or
from Claude Code (MCP).

- **Uses your prompt as written.** The model normally replaces it with a description of its own, which can land in
  another genre.
- **Continues a track** from any second and writes one longer file.
- **Makes tracks of any length** in parts, each carrying on from the last, and joins them.
- **Repeatable.** Every file carries its prompt, seed and settings.
- **MP3** at 320 kbps by default, or lossless FLAC or WAV.

It runs [audio.cpp](https://github.com/0xShug0/audio.cpp) with a small patch. This is an independent project, not
affiliated with ACE Music or audio.cpp.

**Built with AI:** the code, engine patch and documentation were written by Claude (Anthropic) in Claude Code, directed
by Martin Barnard. Review it as you would any code from a stranger.

## Requirements

Developed on Ubuntu 22.04 with an RTX 4070 Ti (12 GB); nothing else has been tested.

- 64-bit Linux with glibc 2.35 or newer, and an NVIDIA GPU with its driver
- CUDA 12.8 toolkit and Docker, to build the engine
- Python 3.10 or newer with `python3-venv`, `ffmpeg`, `git`, `curl`
- About 10 GB of disk for the weights, engine and build

A 60-second track takes roughly 40 seconds on that GPU. A 240-second track peaked at 11.2 GB of GPU memory.

## Install

    git clone https://github.com/martinbarnard/ace-flash && cd ace-flash

    # 1. Patched engine, model weights (6.8 GB) and Python packages
    ./build.sh

    # 2. The ace command, in any folder on your PATH
    mkdir -p ~/.local/bin && ln -s "$PWD/ace.py" ~/.local/bin/ace

    # 3. Optional: the MCP server for Claude Code
    claude mcp add -s user ace-flash -- "$PWD/.venv/bin/python" "$PWD/mcp_server.py"

`build.sh` fetches audio.cpp v0.9.8-mr3-acemusic, applies `engine/continuation.patch`, builds it for your GPU and
installs it in `bin/`. It then downloads the weights and checks them. Both versions are pinned, and you can run it again
safely. Downloading the weights means accepting the licence in `models/LICENSE`.

If CUDA 12.8 is not in `/usr/local/cuda-12.8`, set `CUDA_HOME` when building.

## Use

    ace gen example.txt --bpm 118 --key "F minor"      # prompt from a file
    ace gen -t "Slow dub techno, tape hiss" -n 3       # three takes of an inline prompt
    ace gen example.txt -d 120 -s "Intro - Sparse Rhodes" -s "Outro - Tape Fade"
    ace gen out/some-track.mp3 --seed 8                # reuse the prompt inside a track
    ace continue out/some-track.mp3 --at 50 -d 60      # keep 0:00-0:50, then add 60 s
    ace long example.txt -d 30m --name dub             # about 30 minutes, made in parts
    ace info out/some-track.mp3                        # prompt, seed, settings and plan
    ace up | status | unload | down                    # control the engine

Tracks go to the `out/` folder of this project unless you pass `-o`. The engine starts when needed, listens only on
127.0.0.1:8077, and frees the GPU after 5 idle minutes (`idle_unload_ms` in `server.json`).

MCP tools: `generate`, `generate_long`, `generate_batch`, `wait`, `cancel`, `inspect`, `engine`. A track that has started
generating finishes even if the session closes, and that includes every part of a long one.
`ace down` stops a long track after its current part; run it again once that part is done to stop the engine too.

## Long tracks

`ace long` makes a track in parts of about 90 seconds (`--part`), then joins them:

    out/dub/dub_01.mp3, dub_02.mp3, ...    saved as they finish
    out/dub/dub_full.mp3                   the whole track

- **Each part continues the one before.** The model hears up to the last 120 seconds and is told that the piece goes on,
  so only the last part gets an ending. If it still stops too soon, that part is tried again, up to four times. It has no memory beyond that.
- **Interrupted?** Run `ace long --name dub` again; it carries on after the last finished part with the same settings.
- **Don't like a part?** Delete it and every later part, then run it again with a new `--seed`.
- **Want it longer?** Delete the last part, which holds the ending, and run it again with a larger `-d`. The new joined
  file becomes `dub_full-2`.
- **Sections** (`-s`) are spread evenly over the whole track.
- **Expect it to settle into a loop.** In a 30-minute test the joins, level and tempo held throughout, but from about
  minute 11 the music stopped changing: no more breakdowns, and less bass than at the start. Sections, or redoing from a
  part with a new seed, may help; neither has been tested for this.
- **GPU memory:** 90-second parts peaked at 11.2 GB. Use a smaller `--part` on a smaller card.
- **Disk:** a lossless copy of each part is kept in `state/` so the full version is encoded only once. Allow about 7 MB per
  minute.

## Good to know

- **Prompts** can be up to 2,048 characters. With `--rewrite`, which lets the model write its own description, the limit
  is 4,061 characters, less with sections. Prompts are never cut; going over is an error.
- **Tempo, key and metre:** pass `--bpm`, `--key` and `--meter` when the prompt names them. Otherwise the model chooses.
- **Sections** (`-s`) guide the arrangement. The model may not follow them exactly.
- **Continuing** keeps the original file and writes `<name>-extended`. Without `--at`, a closing fade-out is cut first.
  The model hears up to the last 120 seconds. It may still put a short break near the join; try another `--at` or seed.
- **Saved state:** continuing needs the track's data in `state/`, about 0.8 MB per minute. If you delete it, the track
  still plays but can't be continued.
- **Repeatability:** the same settings and seed gave identical audio on one machine. Other GPUs or engine versions may
  differ.
- **Out of GPU memory?** Add `"session_options": {"mem_saver": true}` to the model in `server.json`, then run
  `ace down`. This can change the audio for a given seed.

## Security

This is a personal tool for one trusted user. It has no logins or sandbox.

- **The MCP server can read any text file you can.** An agent can pass any path as `prompt_file`, including keys or
  settings, without going through your client's own file permissions. The text is then stored in the generated track and
  `inspect` can read it back. Only connect agents you trust, and approve calls to these tools yourself if you are unsure.
- **It can create audio files in any folder you can write to.** It never replaces existing files.
- **The engine has no password.** It listens only on 127.0.0.1, but any program on the same machine can use it. Don't
  change `host` in `server.json` to expose it to a network.
- **Tracks contain their prompt.** Check with `ace info` before you share one.

## Files

| File | Purpose |
|---|---|
| `ace.py` | The `ace` command |
| `mcp_server.py` | MCP server (stdio) |
| `acelib.py` | Shared core: prompts, engine control, encoding, metadata |
| `serve.sh`, `server.json` | Engine start script and settings |
| `build.sh` | Sets everything up |
| `engine/` | The audio.cpp patch and its build |
| `test_ace.py` | Tests that need no GPU: `python3 -m unittest` |

## Licence

The code and patch are under the [Apache License 2.0](LICENSE), the same as audio.cpp; see [NOTICE](NOTICE).

The model weights are not included and have their own terms, the
[ACE Music v1 Flash Community License](models/LICENSE). Among other things, it needs a separate licence if you offer
music generation to others as a service, or if your annual revenue passes USD 500,000. It also forbids training other AI
models on the weights or the music.
