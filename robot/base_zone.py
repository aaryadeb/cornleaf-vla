"""Turn the Gen3 Lite's Kortex "Base Protection Zone" on or off (it blocks all Cartesian motion while on, see
docs/ROBOT_SESSION_2026-12-16_twist.md). Arm driver must be running.

    python3 robot/base_zone.py show | on | off
"""
import sys, copy, rospy
from kortex_driver.srv import ReadAllProtectionZones, ReadAllProtectionZonesRequest, UpdateProtectionZone, UpdateProtectionZoneRequest
rospy.init_node("base_zone", anonymous=True)
ns = "/my_gen3_lite/base/"
read = rospy.ServiceProxy(ns + "read_all_protection_zones", ReadAllProtectionZones)
upd = rospy.ServiceProxy(ns + "update_protection_zone", UpdateProtectionZone)
def base():
    return [z for z in read(ReadAllProtectionZonesRequest()).output.protection_zones if z.name == "Base Protection Zone"][0]
if sys.argv[1] in ("on", "off"):
    z = copy.deepcopy(base()); z.is_enabled = (sys.argv[1] == "on")
    q = UpdateProtectionZoneRequest(); q.input = z; upd(q)
print("Base Protection Zone is_enabled:", base().is_enabled)
