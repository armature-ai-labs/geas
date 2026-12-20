"""The kinds of hardware Studio knows. Each kind says how it connects and whether this build drives it yet."""

KINDS = [
    {"id": "microduck", "name": "microDuck", "detail": "Armature Duck 2.0, over Wi-Fi", "transport": "network",
     "family": "robot", "ready": True},
    {"id": "so101", "name": "SO-101 leader + follower", "detail": "Feetech STS3215, USB", "transport": "usb",
     "family": "arm", "ready": False},
    {"id": "piper_7dof", "name": "Piper + 7-DOF leader", "detail": "AgileX Piper on CAN, USB leader", "transport": "can",
     "family": "arm", "ready": False},
    {"id": "hiwonder_so101", "name": "Hiwonder SO-101", "detail": "Hiwonder bus servos (HX-30HM), USB",
     "transport": "usb", "family": "arm", "ready": False},
    {"id": "so102", "name": "SO-102", "detail": "Coming later", "transport": "usb", "family": "arm", "ready": False,
     "later": True},
    {"id": "i2rt_yam", "name": "I2RT YAM", "detail": "Coming later", "transport": "can", "family": "arm",
     "ready": False, "later": True},
]


def kind(kind_id):
    return next((k for k in KINDS if k["id"] == kind_id), None)
