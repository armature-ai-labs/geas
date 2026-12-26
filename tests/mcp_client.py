"""Drive `geas mcp` with the official MCP Python client, as an agent would: both simulated robots,
refusals, a stop in the middle of a walk, a cancel, and a reset. Exits with 1 if anything is off.

  uv run --no-project --with mcp python tests/mcp_client.py [path to geas] [--no-duck]
"""

import asyncio
import json
import sys
import time

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

args = [a for a in sys.argv[1:] if not a.startswith("--")]
GEAS, DUCK = (args or ["target/release/geas"])[0], "--no-duck" not in sys.argv
bad = []


def check(what, ok, got=""):
    print(("ok    " if ok else "WRONG ") + what + (f": {got}" if got != "" else ""), flush=True)
    if not ok:
        bad.append(what)


async def main():
    async with stdio_client(StdioServerParameters(command=GEAS, args=["mcp"])) as (r, w), ClientSession(r, w) as s:
        await s.initialize()

        async def call(tool, **a):
            t = time.time()
            x = await s.call_tool(tool, a)
            err = getattr(x, "is_error", None)
            err = x.isError if err is None else err
            return x.content[0].text, err, time.time() - t

        tools = [t.name for t in (await s.list_tools()).tools]
        check("seven tools", len(tools) == 7, ", ".join(tools))
        text, err, _ = await call("list_robots")
        check("robots listed as simulated", not err and all(x["simulated"] for x in json.loads(text)))
        text, err, _ = await call("move_joints", robot="so101", targets={"shoulder_pan": 0.5, "gripper": 1.0})
        check("arm moves", not err, text)
        text, err, _ = await call("move_joints", robot="so101", targets={"shoulder_pan": 3.0})
        check("arm refuses a target past its limit", err and "outside" in text, text)
        if DUCK:
            await duck(call)

    print("\nall good" if not bad else f"\n{len(bad)} wrong: {bad}")
    sys.exit(bool(bad))


async def duck(call):
    async def state():
        return json.loads((await call("robot_state", robot="microduck"))[0])

    s0 = await state()
    check("duck starts ready at zero", s0["status"] == "ready" and abs(s0["position_from_start_m"]["forward"]) < 0.02)
    text, err, dt = await call("send_commands", robot="microduck", commands={"forward": 0.3}, seconds=5)
    s1 = await state()
    x = s1["position_from_start_m"]["forward"]
    check("duck walks forward in real time", not err and 0.6 < x < 1.5 and 5 < dt < 7.5, f"{text} ({dt:.1f} s)")
    await asyncio.sleep(1.5)
    s2 = await state()
    check("and then stands still", abs(s2["position_from_start_m"]["forward"] - x) < 0.05, s2["position_from_start_m"])
    text, err, _ = await call("send_commands", robot="microduck", commands={"turn": 0.8}, seconds=2)
    h = (await state())["heading_from_start_rad"] - s2["heading_from_start_rad"]
    check("positive turn is to the left", not err and 0.5 < h < 2.2, text)
    text, err, _ = await call("send_commands", robot="microduck", commands={"head_yaw": 0.8, "beak": 1}, seconds=1)
    s3 = await state()
    check("head turns and holds", s3["joints_rad"]["head_yaw"] > 0.4 and s3["beak"] == 1, s3["joints_rad"]["head_yaw"])
    text, err, _ = await call("send_commands", robot="microduck", commands={"forward": 2.0})
    check("too fast is refused", err and "outside" in text, text)
    text, err, _ = await call("move_joints", robot="microduck", targets={"left_knee": 0.1})
    check("joint targets are refused", err and "policy drives" in text, text)

    walk = asyncio.create_task(call("send_commands", robot="microduck", commands={"forward": 0.2}, seconds=10))
    await asyncio.sleep(1.5)
    text, err, dt = await call("stop")
    walked, werr, _ = await walk
    check("stop gets through during a walk", not err and dt < 0.5 and werr and "Stopped before" in walked, f"{dt * 1000:.0f} ms; {walked}")
    text, err, _ = await call("send_commands", robot="microduck", commands={"forward": 0.1})
    check("stop latches", err and "stopped" in text)
    text, err, _ = await call("reset_simulation", robot="microduck")
    s4 = await state()
    check("reset puts it back", not err and s4["status"] == "ready" and abs(s4["position_from_start_m"]["forward"]) < 0.02)

    walk = asyncio.create_task(call("send_commands", robot="microduck", commands={"forward": 0.2}, seconds=10))
    await asyncio.sleep(1)
    walk.cancel()
    await asyncio.sleep(1.5)
    s5 = await state()
    await asyncio.sleep(1)
    s6 = await state()
    check("a cancelled walk ends", s6["status"] == "ready" and abs(s6["position_from_start_m"]["forward"] - s5["position_from_start_m"]["forward"]) < 0.03,
          s6["position_from_start_m"])


asyncio.run(main())
