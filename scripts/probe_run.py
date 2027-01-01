"""Common lifecycle for guarded multi-slot regression probes."""
import argparse
from pathlib import Path
import socket

from launcher import run
from scripts.compare import BATCH_SWITCHES, binary_id, check_idle, save_report, service


def arguments(description, disable):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--slots", type=int, choices=(2, 4), default=2)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--server", type=Path)
    p.add_argument("--off", action="store_true", help=BATCH_SWITCHES[disable][1])
    return p.parse_args()


def measure(args, disable, exercise, finish, *, trace=False, **fields):
    """Create an isolated service. Keep a partial snapshot if any validation fails."""
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, slots=args.slots, server=args.server, context=131072,
                           spellbreak=True, trace=trace)
    if args.off:
        env[BATCH_SWITCHES[disable][0]] = "1"
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    data = dict(profile="b390", runtime=run.runtime_version(cmd[0]), files=binary_id(Path(cmd[0])),
                slots=args.slots, target="spellbreak", complete=False, cases=[], gpu_process={},
                **{disable: args.off}, **fields)
    args.out.mkdir(parents=True, exist_ok=False)
    log = args.out/"server.log"

    def save():
        save_report(args.out/"run.json", data, indent=1)

    save()
    try:
        with service(cmd, env, log, data) as (_, base):
            exercise(base, data, save)
        summary = finish(log.read_text(encoding="utf8", errors="replace"), data)
        data["complete"] = True
        print("verified", args.slots, summary)
    finally:
        save()
    return data
