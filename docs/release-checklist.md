# Geas public release checklist

Status 17 Dec 2026: released. Sandeep approved going public on 17 Dec (12:35 IST) before the GPU-trained
walking gate was met; the README and CHANGELOG say where GPU-trained walking stands.

## Gate

- [x] `geas train` reproduces a walking duck from scratch on CPU MuJoCo (done); on Geas GPU
      physics still open ( ideally on Geas GPU
      physics, see docs/gpu-training-env.md), with the replay metrics in the release notes.

## Done (16 Dec)

- [x] `LICENSE` (Apache-2.0) at the root and in every crate; `NOTICE` with the attributions:
      MuJoCo (DeepMind), MuJoCo Warp (The Newton Developers) incl. the lucidrains Metal/MLX backend,
      Rhoban BAM, microduck-replica training software, Pollen Robotics microduck_rl. All Apache-2.0.
- [x] Attribution headers (SPDX + source) on the ported files: crates/geas-gpu/src/{msl.rs,
      msl_cons.rs, coll.rs, msl_*.metal.txt}, crates/geas-core/src/{bam.rs, task.rs, env.rs}.
- [x] Pollen's microDuck meshes (CC BY-NC-SA 4.0, non-commercial) are not in the repo or its
      history; they are fetched into `third_party/` (ignored). Keep it that way.
- [x] Secret scan of the tree and all 63 commits: no tokens, keys, passwords or private keys.
- [x] Removed private details from the tree: JarvisLabs instance id, IP and local path in
      scripts/jarvis_watch.sh (now env vars); the duck's local hostname in docs/duck-deploy.md;
      a committed Studio log file.
- [x] README: GPU physics section with a reproducible benchmark, licence section.
- [x] Crate metadata for crates.io (repository, readme, keywords, categories); `publish = false`
      kept until release.

## Decisions (Sandeep, 16 Dec 21:27 IST)

- Copyright holder: not important; NOTICE keeps "Armature Lab Spaces LLP (Armature AI Labs)".
- Public history: start the public repo from a fresh squashed commit (drops old ids, paths and
  scratch experiments from history).
- Commit email: future commits in this repo use the GitHub no-reply address
  (48213106+sandeep-devarapalli@users.noreply.github.com, set in the repo's git config).
- Crates to publish at 0.1.0: geas-gpu, geas-core, geas-cli. geas-bench stays unpublished.
- Dependabot `zip` alerts: dismissed on 16 Dec as tolerable risk with the build-time-only note;
  upstream issue davidhozic/mujoco-rs#320 asks for a zip 9 bump.
- Trademark search: not needed.

## Left to do before the switch

- [ ] Bump mujoco-rs when a release with zip 9 lands (davidhozic/mujoco-rs#320).
- [x] Kernel switches documented (defaults, per-robot choices, measured-and-off) in docs/geas-gpu.md.
- [x] CI: GitHub's macos-latest runners have Metal; `geas validate` there runs all 19 GPU checks
      against MuJoCo C, and the env smoke test runs the walking task on GPU physics (both servos).
      Ubuntu builds and tests the CPU crates. Same workflow works on the public repo.
- [x] Supported and unsupported MuJoCo features listed in docs/geas-gpu.md (linked from README).
- [x] Release notes (CHANGELOG.md, release workflow). Announcement copy: to do.
- [x] Create the public history: one squashed commit of the release tree (the private repo keeps
      the full history).
- [x] Flip `publish = false` on geas-gpu, geas-core, geas-cli; `cargo publish` in dependency order
      (geas-gpu, geas-core, geas-cli), then make the repo public.
