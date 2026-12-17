"""The replica's StandUp-Flat config for either motor (shared by the parity and eval scripts).

xl330 is the replica's registered `Mjlab-StandUp-Flat-MicroDuck`. hd1910 is the same task with the
actuator swapped exactly as the replica's microduck_hd1910_env_cfg.py does for walking.
"""
from copy import deepcopy

from mjlab_microduck.tasks.microduck_standup_env_cfg import make_microduck_standup_env_cfg


def make_cfg(motor: str):
    cfg = make_microduck_standup_env_cfg()
    if motor == "hd1910":
        from mjlab_microduck.tasks.microduck_hd1910_env_cfg import HD1910_M6_JSON, FeetechBamActuatorCfg

        robot = deepcopy(cfg.scene.entities["robot"])
        robot.articulation.actuators = (
            FeetechBamActuatorCfg(
                json_path=str(HD1910_M6_JSON),
                target_names_expr=(r"^(?!passive_).*",),
                kp_fw=5.0,
                vin_range=(7.4, 8.0),
                vin_drop_gain_range=(0.0, 0.2),
                vin_min=7.0,
                delay_min_lag=3,
                delay_max_lag=6,
            ),
        )
        cfg.scene.entities["robot"] = robot
    elif motor != "xl330":
        raise ValueError(f"unknown motor {motor}")
    return cfg
