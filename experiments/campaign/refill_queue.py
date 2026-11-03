#!/usr/bin/env python3
"""Keep the GPU from ever idling (2026-10-17: 106 of 239 h had no run because the queue ran dry).

  refill_queue.py           called by curriculum.sh when curriculum_queue.tsv has no pending row: moves the next row
                            of backlog_queue.tsv (the pre-planned rolling week, see SCHEDULE.md) into the queue; if the
                            backlog is empty too, appends an AUTO-FILL row that keeps training the best recent run.
  refill_queue.py --hours   prints the estimated GPU hours left in queue + backlog (used by queue_watch.sh).
"""
import re
import sys
from pathlib import Path

C = Path(__file__).resolve().parent
Q, B = C / "curriculum_queue.tsv", C / "backlog_queue.tsv"
DONE, RES = C / "state/curriculum_done.txt", C / "results_curriculum.tsv"


def rows(p):
    if not p.exists():
        return []
    return [l.split("\t") for l in p.read_text().splitlines()[1:] if l.strip()]


def done_ids():
    return set(DONE.read_text().split()) if DONE.exists() else set()


def est_hours(r, done_iters=0):
    """Wall hours from observed throughput at 4096 envs: touch tasks ~1.9 s/iter, the rest ~1.08 s/iter.
    Iteration time grows sublinearly with envs (C339: 8192 envs 1.49 s/iter vs 1.08 at 4096, i.e. x1.38 = 2**0.47)."""
    spi = 1.9 if "Touch" in r[2] else 1.08
    return max(int(r[5]) - done_iters, 0) * spi * (int(r[3]) / 4096) ** 0.47 / 3600


def progress(rid):
    log = C / "logs_curriculum" / f"{rid}.log"
    if not log.exists():
        return 0
    it = re.findall(rb"Learning iteration (\d+)/", log.read_bytes()[-200000:])
    return int(it[-1]) if it else 0


def hours_left():
    d = done_ids()
    q = sum(est_hours(r, progress(r[0])) for r in rows(Q) if r[0] not in d)
    return q, sum(est_hours(r) for r in rows(B))


def next_id():
    ids = [int(r[0][1:]) for r in rows(Q) + rows(B) if re.fullmatch(r"C\d+", r[0])]
    return f"C{max(ids) + 1}"


DRONE_Q, DRONE_RUNNING = C / "drone_queue.tsv", C / ".drone_running"


def drone_pending():
    """Drone filler rows (drone_fill.sh) waiting or running: they get the GPU before a humanoid AUTO-FILL."""
    return len(rows(DRONE_Q)) + DRONE_RUNNING.exists()


def autofill_row():
    """Best (lowest fall rate, rc 0) of the last 15 finished runs, trained further from its own final policy."""
    res = {r[0]: r for r in rows(RES)}
    qrows = {r[0]: r for r in rows(Q)}
    cand = []
    for rid in [r[0] for r in rows(Q) if r[0] in done_ids()][-15:]:
        r = res.get(rid)
        if r and r[7] == "0" and r[10] not in ("NA", "") and rid in qrows:
            cand.append((float(r[10]), rid))
    if not cand:
        return None
    _, src = min(cand)
    r = list(qrows[src])
    r[0] = next_id()
    r[4] = str(int(r[4]) + 10)
    r[8] = (re.sub(r"(^| )WARM=C\d+(\|C\d+)*", "", r[8]) + f" WARM={src}").strip()
    r[9] = f"AUTO-FILL: queue and backlog were empty, so keep training the best recent run {src} from its final policy."
    return r


def main():
    if "--hours" in sys.argv:
        q, b = hours_left()
        b += 0.4 * drone_pending()          # one quad5 run: ~20 min train + eval
        print(f"{q + b:.1f} {q:.1f} {b:.1f}")
        return
    d = done_ids()
    if any(r[0] not in d for r in rows(Q)):
        return
    lines = B.read_text().splitlines() if B.exists() else []
    body = [l for l in lines[1:] if l.strip()]
    if body:
        row, rest = body[0], body[1:]
        tmp = B.with_suffix(".tsv.new")
        tmp.write_text("\n".join([lines[0]] + rest) + "\n")
        tmp.replace(B)
        what = "backlog"
    else:
        # state/no_autofill (2026-11-03, Milav): no humanoid filler; the GPU may idle while the drone/pendulum builds
        # are the focus. Rows put in the backlog by hand still run.
        r = None if drone_pending() or (C / "state/no_autofill").exists() else autofill_row()
        if r is None:
            return
        row, what = "\t".join(r), "auto-fill"
    text = Q.read_text()
    tmp = Q.with_suffix(".tsv.new")
    tmp.write_text(text.rstrip("\n") + "\n" + row + "\n")
    tmp.replace(Q)
    print(f"refill({what}): {row.split(chr(9))[0]} {row.split(chr(9))[2]}")


if __name__ == "__main__":
    main()
