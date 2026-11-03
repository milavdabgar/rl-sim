# First flight checklist: 5" quad, policy in control

Print this page. Two people: the **pilot** (radio, safety switch, never looks away from the quad) and the **operator**
(laptop, Pi console, reads the checklist aloud). Tick each line; stop at any "no".

## Before the day

- [ ] Stand run done with the final `throttle_limit_percent`: `stand_fit.json` exists and `fit_stand.py` printed no
      warning about mass or motor lag outside the trained ranges.
- [ ] Mocap checked against the taped floor marks (error under 2 cm) and capture-to-send latency measured;
      `fit_stand.py ... --mocap-latency <s>` re-run, so `stand_fit.json` holds the total latency.
- [ ] `run_quad auto --stand stand_fit.json` prints a policy (it refuses above 120 ms). Write it here: ________
- [ ] Pilot has flown this quad by hand in acro in the net: hover, small translations, landing.
- [ ] Unit tests pass on the Pi: `venv/bin/python -m deploy.quad5_runtime.tests.test_units`.

## Setup

- [ ] Net closed on all sides, nobody inside. Floor tags not moved since extrinsics (else redo extrinsics).
- [ ] Tether: light line from the quad's frame to a weight on the floor, long enough for ~1.5 m height, not
      reaching any camera stand or the net wall.
- [ ] Battery charged (6S full = 25.2 V), checked for puffing, in the LiPo bag until it goes on the quad.
- [ ] Props on the right motors and the right way round (Motors tab diagram), nuts tight.
- [ ] Tag plate flat and firm on top, tag clean. Cameras on, `node.py` running: all cameras at ~120 fps, the quad's
      tag seen by 2+ views, latency printed.
- [ ] Radio: ARM switch (AUX1) **off**, OVERRIDE switch (AUX2) **off**, throttle low. Failsafe tested once today
      with props off (radio off -> motors stop).

## Start the runtime (props on, battery in, quad on the floor)

- [ ] On the Pi: `cd ~/quad && venv/bin/python -m deploy.quad5_runtime.run_quad auto --stand stand_fit.json --seconds 120`
- [ ] It prints `waiting: override off` every second. **Any FAULT line or traceback: stop, do not fly.**
- [ ] Mocap position on the console matches where the quad sits (z about the tag height above the floor).

## Fly

1. [ ] Pilot arms (AUX1) and takes off by hand in acro. Climbs to about **1 m** in the middle of the net, holds a
       steady hover for 5 s.
2. [ ] Pilot calls "handing over", flips **OVERRIDE on** (AUX2), keeps the thumb on the switch and the left stick at
       the hover position.
3. [ ] Console prints `override on: holding [x, y, z]` with the hover position. The quad should hold within a few cm.
4. [ ] Hold for **10 s**. Operator reads `err` aloud every few seconds.
5. [ ] Only if the hold was clean: small steps from the laptop, one at a time, 5 s apart:
       `echo "goto 0.3 0 1.0 0" | nc -u -w0 quadpi.local 9871`, then back to `goto 0 0 1.0 0`.
       Goals are clipped to 0.3 m inside the geofence.
6. [ ] Pilot flips **OVERRIDE off**, lands by hand, disarms. Console shows `waiting: override off`.

## Abort: pilot flips OVERRIDE off at once if

- it drifts more than **30 cm**, oscillates (wobble growing over 2-3 cycles), or climbs/sinks steadily;
- the console prints a FAULT. The runtime then sends zero body rates at 85% hover thrust. In acro that keeps
  whatever tilt the quad has and does not level it, so it is a few seconds for the pilot to take over, not a landing;
- the tether goes tight, or anything sounds wrong.

Faults the runtime raises on its own: tracking older than 100 ms, outside the ±1.8 m x ±1.8 m x 0-2 m box, tilt over
60°, speed over 3 m/s, battery under 19.8 V, 5 late control ticks in a row. A fault stays latched until the pilot
flips OVERRIDE off and on again, which re-arms with the current position as the new hold. Only do that once the
cause is understood.

If the radio link drops, Betaflight's own failsafe takes over (set it to drop, props off-test it); the policy does
not fly the quad without the pilot's switch.

## After

- [ ] Battery out, voltage noted, into the bag. Motors warm, not hot.
- [ ] Save the console output with the date and policy name; note what the quad did, good or bad.
