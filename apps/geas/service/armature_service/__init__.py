"""Armature Studio local service: runs on the operator's computer, next to the hardware.

It keeps the list of the user's devices and their nicknames, coordinates stopping all of them at once, keeps one
log for all of them, and checks for new releases. The microDuck runs its own Studio; this service only remembers
where it is and checks that it answers. Real-time work (cameras, arm drivers, teleop) goes in the Rust core
(core/), and this service moves to Rust too, with the same HTTP API.
"""
VERSION = "0.2.0"
