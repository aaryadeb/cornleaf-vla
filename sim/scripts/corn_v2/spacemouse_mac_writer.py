r"""
Mac side of the remote SpaceMouse over Remote Desktop folder redirection.

Reads the SpaceMouse Compact plugged into this Mac and rewrites puck.json (next to this script) about 60 times a second:
    {"lin": [right, forward, up], "rot": [about right, about forward, about up], "buttons": b, "seq": n}
The folder is shared with the Windows PC by the Windows App (folder redirection), so the PC reads the same file as
\\tsclient\<folder name>\puck.json:   teleop_spacemouse.py --remote_file \\tsclient\spacemouse\puck.json
No network ports are used; the data rides on the Remote Desktop connection.
"seq" goes up with every write; the PC stops the arm if it stops changing for 0.25 s (script stopped, link stalled).

Setup on the Mac (once):
    python3 -m pip install hidapi
    Windows App -> right-click the PC -> Edit -> Folders -> Redirect folders -> add the folder holding this script
    If 3Dconnexion's driver (3DxWare) is installed, quit it so it does not hold the device.
Run:
    python3 spacemouse_mac_writer.py
"""

import json
import os
import threading
import time

import hid

RATE = 60.0   # writes per second
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "puck.json")

# Latest puck state, same frame and scaling as teleop_spacemouse.py's USB reader
puck = {"lin": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "buttons": 0}


def to_unit(lo, hi):
    # Two bytes -> signed 16-bit -> about -1..1
    x = lo | (hi << 8)
    if x >= 32768:
        x -= 65536
    return max(-1.0, min(1.0, x / 350.0))


def read_spacemouse():
    dev = hid.device()
    dev.open(0x256F, 0xC635)   # SpaceMouse Compact
    print("SpaceMouse Compact opened")
    while True:
        d = dev.read(13)
        if not d:
            continue
        if d[0] == 1:            # translation; raw axes: right, towards you, down
            puck["lin"] = [to_unit(d[1], d[2]), -to_unit(d[3], d[4]), -to_unit(d[5], d[6])]
        elif d[0] == 2:          # rotation, same axis order
            puck["rot"] = [to_unit(d[1], d[2]), -to_unit(d[3], d[4]), -to_unit(d[5], d[6])]
        elif d[0] == 3:          # buttons: bit 0 left, bit 1 right
            puck["buttons"] = d[1]


threading.Thread(target=read_spacemouse, daemon=True).start()
print(f"writing {OUT} at {RATE:.0f} Hz, Ctrl+C to stop")

# Overwrite the same file in place (no rename: Remote Desktop folder sharing loses the file on every rename).
# Every write has the same length (padded with spaces), so the file never shrinks or goes empty; a read that
# catches a half-written file fails to parse and the PC simply keeps its previous value.
f = open(OUT, "w")
seq = 0
while True:
    seq += 1
    text = json.dumps({"lin": puck["lin"], "rot": puck["rot"], "buttons": puck["buttons"], "seq": seq})
    f.seek(0)
    f.write(text.ljust(200))
    f.flush()
    if seq % int(RATE) == 0:   # once a second, show what is being sent
        print(f"lin {[round(v, 2) for v in puck['lin']]} rot {[round(v, 2) for v in puck['rot']]} buttons {puck['buttons']}")
    time.sleep(1.0 / RATE)
