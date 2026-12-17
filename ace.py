#!/usr/bin/env python3
"""Local ACE Music generation.

  ace gen prompt.txt -d 120 --bpm 114              one track
  ace gen -t "Slow dub techno, tape hiss" -n 3     three takes of an inline prompt
  ace continue track.mp3 --at 110 -d 60            one longer track: 0:00-1:50 kept, then 60 s new
  ace long prompt.txt -d 30m --name harbour        a long track, made in parts
  ace info track.mp3                               prompt, seed, settings and plan
  ace up | status | unload | down                  load the model, check, free the GPU, stop

Powered by ACE Music: https://acemusic.ai
"""
import argparse
import json
import pathlib
import re
import sys

import acelib


def seconds(text):
    """90, 90s, 30m or 1h30m."""
    m = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s?)?", text)
    if not text or not m:
        raise argparse.ArgumentTypeError(f"{text!r} is not a length such as 90, 30m or 1h30m")
    return sum(float(v or 0) * unit for v, unit in zip(m.groups(), (3600, 60, 1)))


def generation_options(p, duration_help):
    p.add_argument("-t", "--text", help="prompt given inline instead of as a file")
    p.add_argument("-d", "--duration", type=seconds, default=60.0, help=duration_help)
    p.add_argument("-s", "--section", action="append", default=[], metavar="TAG", help='e.g. "Intro - Sparse Rhodes"; repeatable')
    p.add_argument("--bpm", type=int)
    p.add_argument("--key", help='e.g. "F minor"')
    p.add_argument("--meter", type=int, help="beats per bar")
    p.add_argument("--seed", type=int, help="random when omitted")
    p.add_argument("-n", "--takes", type=int, default=1, help="number of takes with different random seeds")
    p.add_argument("-f", "--format", default="mp3", choices=acelib.FORMATS)
    p.add_argument("-o", "--out-dir", type=lambda d: str(pathlib.Path(d).expanduser().resolve()), help=f"default {acelib.OUT}")
    p.add_argument("--name", help="file name; existing files are never replaced")
    p.add_argument("--rewrite", action="store_true", default=None, help="let the model replace the prompt with its own description")
    p.add_argument("--placement", default="caption_prefix", choices=acelib.PLACEMENTS)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--sampler", default="ab3", choices=["ab3", "euler"])
    p.add_argument("--loop-depth", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--dry-run", action="store_true", help="show what would be sent, without generating")
    p.add_argument("--json", action="store_true", help="print results as JSON lines")


def generate(a, track=None, at=None):
    if a.text is not None and a.prompt is not None:
        raise acelib.AceError("give a prompt file or --text, not both")
    if a.takes < 1 or (a.takes > 1 and a.seed is not None):
        raise acelib.AceError("--takes must be at least 1 and cannot be combined with --seed")
    prompt = a.text if a.text is not None else acelib.read_prompt(a.prompt) if a.prompt else None
    for n in range(1, a.takes + 1):
        params = acelib.plan(prompt, a.section, a.placement, a.duration, a.seed, a.steps, a.sampler, a.loop_depth,
                             continue_from=track, continue_at=at, rewrite=a.rewrite, bpm=a.bpm, key=a.key, meter=a.meter)
        if a.dry_run:
            print(json.dumps(params, indent=2, ensure_ascii=False))
            return
        print(f"[{n}/{a.takes}] generating, seed {params['seed']}...", file=sys.stderr, flush=True)
        r = acelib.render(params, a.format, a.out_dir, a.name)
        print(json.dumps(r, ensure_ascii=False) if a.json else
              f"{r['path']}  ({r['audio_seconds']:.0f} s of audio in {r['took_seconds']:.0f} s)", flush=True)
        if "joined_at" in r and not a.json:
            print(f"  whole track: 0:00-{clock(r['joined_at'])} from {pathlib.Path(track).name}, "
                  f"then new to {clock(r['audio_seconds'])}", flush=True)


def generate_long(a):
    if a.text is not None and a.prompt is not None:
        raise acelib.AceError("give a prompt file or --text, not both")
    if a.takes != 1 or a.dry_run:
        raise acelib.AceError("--takes and --dry-run do not work with long")

    def report(r):
        print(json.dumps(r, ensure_ascii=False) if a.json else
              f"[{r['part']}/{r['parts']}] {r['path']}  (now {clock(r['total_seconds'])}, took {r['took_seconds']:.0f} s)", flush=True)

    prompt = a.text if a.text is not None else acelib.read_prompt(a.prompt) if a.prompt else None
    r = acelib.render_long(prompt, a.duration, report, name=a.name, fmt=a.format, out_dir=a.out_dir,
                           sections=a.section, seed=a.seed, part=a.part, placement=a.placement, steps=a.steps, sampler=a.sampler, loop_depth=a.loop_depth,
                           rewrite=a.rewrite, bpm=a.bpm, key=a.key, meter=a.meter)
    print(json.dumps(r, ensure_ascii=False) if a.json else
          f"{r['path']}  ({clock(r['audio_seconds'])} in {r['parts']} parts)", flush=True)


def clock(seconds):
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def info(track, as_json):
    r = acelib.read_params(track)
    if as_json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
        return
    print(r["prompt"], "\n")
    if r["sections"]:
        print("sections:", " | ".join(r["sections"]))
    print(f"seed {r['seed']}, {r['duration']:g} s {'added' if 'continued_from' in r else 'requested'}, {r['steps']} steps, {r['sampler']}, loop depth {r['loop_depth']}")
    if "continued_from" in r:
        print(f"continued from {r['continued_from']['title']} at {r['continued_from']['frames'] / acelib.FPS:g} s")
    print("can be continued:", "yes" if acelib.has_state(r) else "no")
    if r.get("plan"):
        print("\nplan the model followed:\n" + r["plan"])


def status():
    health, gpu = acelib.health(), acelib.gpu()
    print("engine:", f"running ({health['version']})" if health else "stopped")
    if gpu:
        print(f"GPU:    {gpu['used_mib']} of {gpu['total_mib']} MiB used ({gpu['name']})")


def main():
    p = argparse.ArgumentParser(prog="ace", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True, metavar="command")
    c = sub.add_parser("gen", help="generate a track")
    c.add_argument("prompt", nargs="?", help="UTF-8 text file, or a track made here to reuse its prompt")
    generation_options(c, "seconds (default 60)")
    c = sub.add_parser("continue", help="extend a track made here; writes the whole, longer track to a new file")
    c.add_argument("track")
    c.add_argument("prompt", nargs="?", help="new prompt file; the track's own prompt when omitted")
    c.add_argument("--at", type=float, help="second to carry on from, dropping the rest (default: the end, or just before a fade-out)")
    generation_options(c, "seconds to add (default 60)")
    c = sub.add_parser("long", help="make a track of any length in parts, or carry on with one (--name)")
    c.add_argument("prompt", nargs="?", help="prompt file; may be left out when carrying on")
    generation_options(c, "approximate total, such as 30m or 1h30m (default 10m)")
    c.add_argument("--part", type=seconds, help="approximate length of each part (default 90)")
    c.set_defaults(format=None, duration=None, placement=None, steps=None, sampler=None, loop_depth=None)  # None: not given
    c = sub.add_parser("info", help="show what a track was made from")
    c.add_argument("track")
    c.add_argument("--json", action="store_true")
    sub.add_parser("up", help="start the engine and load the model")
    sub.add_parser("status", help="show engine and GPU memory")
    sub.add_parser("unload", help="free GPU memory, keep the engine running")
    sub.add_parser("down", help="stop the engine, and long tracks after their current part")
    a = p.parse_args()
    if a.command == "gen":
        generate(a)
    elif a.command == "continue":
        generate(a, a.track, a.at)
    elif a.command == "long":
        generate_long(a)
    elif a.command == "info":
        info(a.track, a.json)
    else:
        if a.command == "up":
            acelib.synthesize(acelib.plan("Warm-up tone.", duration=1, seed=0), wait=False)
        elif a.command == "unload":
            acelib.unload()
        elif a.command == "down":
            acelib.stop()
        status()


if __name__ == "__main__":
    try:
        main()
    except (acelib.AceError, OSError) as e:
        sys.exit(f"error: {e}")
    except KeyboardInterrupt:
        sys.exit("\ninterrupted; the engine may still be finishing that track")
