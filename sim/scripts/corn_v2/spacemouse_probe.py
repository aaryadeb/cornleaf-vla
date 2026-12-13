"""
Check that the SpaceMouse is visible to Isaac Lab's driver (hidapi) and print raw motion for 10 s.
No simulator needed. Move and twist the puck while it runs.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\spacemouse_probe.py
"""

import time

import hid

# List every 3Dconnexion HID interface (vendor 0x256F)
for d in hid.enumerate():
    if d["vendor_id"] == 0x256F:
        print("[PROBE] found:", d["product_string"], hex(d["product_id"]), "usage_page", d["usage_page"])

# Open it the same way Isaac Lab's Se3SpaceMouse does
dev = hid.device()
dev.open(0x256F, 0xC635)
print("[PROBE] opened:", dev.get_product_string())

# Raw reports: id 1 = translation, 2 = rotation, 3 = buttons. Print a few per second.
end = time.time() + 10.0
last_print = 0.0
count = 0
while time.time() < end:
    data = dev.read(13, 100)
    if data:
        count += 1
        if time.time() - last_print > 0.25:
            print("[PROBE] report", data[:7])
            last_print = time.time()
print(f"[PROBE] {count} reports in 10 s")
dev.close()
