"""Reference cases for the Rust BAM M6 port, computed with the genuine Rhoban/bam code.

Run inside the microduck-replica training venv (it has `bam` pinned at 62bd8ce):
  uv run --frozen python bam_reference.py <1910_m6.json> <out.json> [n_cases]

Each case is one actuator call for one joint, exactly as bam.mjlab.BamActuator.compute
(+ the replica's FrictionDR friction_scale) does it:
  vin_eff  = max(vin - drop_gain * sum|prev_motor_torque|, vin_min)
  control  = STS3215.compute_control(q_target, q, dq*kd_scale, dt)  (stateful goal limiter)
  torque   = compute_torque(control, True, q, dq*kd_scale)
  budget   = BamActuator._compute_friction_budget(prev_actuator_torque, external, stribeck) * friction_scale
"""

import json
import sys
import types

import numpy as np
import torch
from bam.model import load_model
from bam.mjlab import BamActuator


def main():
    params_path, out_path = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
    motor = sys.argv[4] if len(sys.argv) > 4 else "hd1910"
    # Replica task settings per motor (kp_fw, vin range, vin floor).
    kp_fw, vin_lo, vin_hi, vin_min = {"hd1910": (5.0, 7.4, 8.0, 7.0), "xl330": (200.0, 6.5, 8.2, 6.0)}[motor]
    rng = np.random.default_rng(1910)
    model = load_model(params_path)
    act = model.actuator
    base_kp = kp_fw
    dt = 0.005
    stub = types.SimpleNamespace(_bam_model=model)

    cases = []
    for _ in range(n):
        c = {
            "q_target": rng.uniform(-1.5, 1.5),
            "q": rng.uniform(-1.5, 1.5),
            "dq": rng.uniform(-8.0, 8.0) * (rng.random() < 0.8) + rng.uniform(-0.3, 0.3),
            "q_target_smooth_prev": rng.uniform(-1.5, 1.5),
            "vin": rng.uniform(vin_lo, vin_hi),
            "drop_gain": rng.uniform(0.0, 0.2),
            "prev_motor_abs_sum": rng.uniform(0.0, 8.0),
            "kp_scale": rng.uniform(0.85, 1.15),
            "kd_scale": rng.uniform(0.9, 1.1),
            "external": rng.uniform(-1.2, 1.2),
            "prev_actuator": rng.uniform(-1.2, 1.2),
            "friction_scale": rng.uniform(0.9, 1.1),
        }
        vin = max(c["vin"] - c["drop_gain"] * c["prev_motor_abs_sum"], vin_min)
        act.vin = vin
        act.kp = base_kp * c["kp_scale"]
        if motor == "hd1910":
            act.q_target_smooth = np.array(c["q_target_smooth_prev"])
        sv = c["dq"] * c["kd_scale"]
        control = act.compute_control(c["q_target"], c["q"], sv, dt)
        torque = act.compute_torque(control, True, c["q"], sv)
        stribeck = torch.exp(
            -torch.pow(torch.tensor(abs(c["dq"]), dtype=torch.float64) / model.dtheta_stribeck.value, model.alpha.value)
        )
        budget = BamActuator._compute_friction_budget(
            stub,
            torch.tensor([c["prev_actuator"]], dtype=torch.float64),
            torch.tensor([c["external"]], dtype=torch.float64),
            stribeck.to(torch.float64).reshape(1),
        ) * c["friction_scale"]
        c["out_q_target_smooth"] = float(act.q_target_smooth) if motor == "hd1910" else c["q_target"]
        c["out_vin_eff"] = vin
        c["out_torque"] = float(torque)
        c["out_frictionloss"] = float(budget[0])
        c["out_damping"] = model.friction_viscous.value
        cases.append(c)

    with open(out_path, "w") as f:
        json.dump({"params": params_path, "motor": motor, "kp_fw": base_kp, "dt": dt, "cases": cases}, f)
    print(f"wrote {len(cases)} cases to {out_path}")


if __name__ == "__main__":
    main()
