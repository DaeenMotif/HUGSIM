# HUGSIM — the simulator half (plain summary)

HUGSIM has **two halves**. We've done the first; this note explains the second.

1. **Reconstruction** (done) — rebuild our recorded scene as 3D Gaussians.
2. **Simulator** — drive a virtual ego car through that scene to test a self-driving (AD) policy.

## What the simulator actually does
- Uses our **reconstruction as the static background** (roads, buildings, ground).
- **Drops in fake "traffic" cars** that follow simple scripted rules (keep distance, constant speed, or chase the ego).
- Lets the AD policy steer the **ego** car; at each step it renders what the ego's cameras would see.

## The one surprise
**The traffic cars are NOT our reconstructed cars.** They are separate stock car models from a library. Our reconstruction only provides the **static backdrop**, not the moving vehicles.

## Do we need the unicycle version (v3)?
- **Yes — just use v3 for the simulator.** It's free: same image quality as v2, but it includes small trajectory files (`unicycle_*.pth`).
- Those files are only needed by **one** traffic mode (`UnicyclePlanner`). Without them, that one mode crashes; the other traffic modes don't care.
- So v3 = "works everywhere," v2 = "works except one mode." No reason to pick v2.

## What's blocking the simulator right now
Not the unicycle. Two missing things:
1. The sim config files (`configs/sim/*_base.yaml`) point to the **original authors' server paths** — don't exist on our machine.
2. The **stock traffic-car asset library** (`3DRealCar`) isn't here, so traffic can't be drawn yet.

## Next step
Get **our scene loading + the ego car stepping** through it in the simulator (debug mode), with **no traffic at first** — that sidesteps the missing car library and surfaces any path/coordinate problems early. Traffic comes after.

_Full technical detail: memory note `hugsim-sim-architecture.md`._
