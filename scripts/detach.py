#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run a long job in its own session (new process group, no terminal), so closing the shell or the
remote session that started it does not end it. Output goes to the given log file.

  python3 scripts/detach.py runs/.mylog.log caffeinate -i .venv-mlx/bin/python python/mlx_ppo.py ...
"""
import os
import sys

log, cmd = sys.argv[1], sys.argv[2:]
if os.fork() > 0:
    sys.exit(0)
os.setsid()
if os.fork() > 0:
    os._exit(0)
fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
nul = os.open(os.devnull, os.O_RDONLY)
os.dup2(nul, 0); os.dup2(fd, 1); os.dup2(fd, 2)
os.execvp(cmd[0], cmd)
