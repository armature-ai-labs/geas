# ccheck: CPU checks of the shared C/Metal sources

`ccd_check.c` builds `../src/ccd_mesh.h` (the GPU's mesh-mesh collision code) as plain C and compares
it with MuJoCo 3.17's own `mj_collision` on random leg poses, pair by pair and contact by contact.
Double precision should match MuJoCo exactly (same contact counts); `-DCCD_SINGLE` shows what fp32
changes.

```
MJ=target/release/build/mujoco-rs/<hash>/out/macos-aarch64/mujoco-3.17.0-static   # from a cargo build
clang -O2 -ffp-contract=off [-DCCD_SINGLE] -DPN_T=mjtNum -DNPOLYMAX=112 -DNDEGMAX=24 \
  -Icrates/geas-gpu/src -I$MJ/include crates/geas-gpu/ccheck/ccd_check.c \
  -L$MJ/lib -lmujoco -lc++ -framework Accelerate -o /tmp/ccd_check
/tmp/ccd_check third_party/microduck-replica/software/training/src/mjlab_microduck/robot/microduck/scene_walk.xml 10000 1.0
```

NPOLYMAX and NDEGMAX must cover the model's largest mesh polygon and polygons per vertex (the
program prints both; the GPU build takes them from the model).
