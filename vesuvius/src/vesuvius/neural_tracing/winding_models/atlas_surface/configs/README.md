# Atlas Surface v14 Training & Inference

Run from the Vesuvius Python environment with the matching DINOvol source on
`PYTHONPATH`. Update `out`, `index_path`, `cache_dir`, and manifest paths for
your training host.

## Active Configs

- **`atlas_joint_192_v14_phasor.json`** — Full `192³` decoder + `PooledPhasorHead (16³)` on human-certified windows.
- **`atlas_joint_192_v14_pseudo.json`** — Full `192³` v14 model with densified human windows + balanced pseudo-sheet cubes (`pseudo_prob=0.20`).
- **`atlas_joint_192_v14_slim.json`** — Slim high-throughput v14 architecture: `plane_axial_g3_369_pkv2` ViT attention + `decoder_96_only=true` (3D pixel-shuffle `band`, `Q @ 96³`, `PooledPhasorHead @ 96³`) + `freeze_down_projection=true`.

## Training (DDP)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0
export PYTHONPATH="$PWD/src:$DINOVOL_ROOT"
d=src/vesuvius/neural_tracing/winding_models/atlas_surface

python -u -m torch.distributed.run --nproc_per_node=3 --master_port=29595 \
  -m vesuvius.neural_tracing.winding_models.atlas_surface.train \
  --config "$d/configs/atlas_joint_192_v14_slim.json"
```

Pass `--resume /path/to/run/last.pt` to resume an interrupted run.

## Full-Volume Tiled Inference

```bash
python -u -m vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume \
  --ckpt /path/to/ckpt.pt \
  --volume /path/to/volume.zarr \
  --out /path/to/output_dir \
  --gpus 0,1,2
```

By default `infer_volume` writes:
- `fields.zarr/band` (`uint8` @ native resolution)
- `fields.zarr/Q` (`5 × int8` @ half resolution)
- `fields.zarr/phase` (`float32` @ half resolution, globally Z₂ + offset synchronized)
- `tifxyz/` per-tile extracted sheet surfaces

### Small computers

`--low-memory` runs the model on a part of the depth planes at a time, with a lower memory peak for each tile. It is
slower, so use it for small boxes. On a computer without CUDA, add `--gpus cpu`, or `--gpus mps` on Apple Silicon:

```bash
python -u -m vesuvius.neural_tracing.winding_models.atlas_surface.infer_volume \
  --ckpt /path/to/ckpt.pt \
  --volume /path/to/volume.zarr \
  --out /path/to/output_dir \
  --bbox 16800 5664 1920 16992 5856 2112 --volume-scale 0 \
  --gpus cpu --low-memory
```

- **Models:** full attention and the full `192³` decoder. `--side` must be a multiple of 8 and of the model's
  `pooled_phasor_grid`.
- **Not tested on CUDA.** Everything below was measured on the CPU of a Mac, unless it names MPS. With `bfloat16`
  autocast, the default on CUDA, the differences can be larger. The code for several GPUs exists, and no real run has
  used it.
- **Differences from a run without the option:** on 11 cubes of `32³` and `48³` voxels of one real scan, with 3 depth
  planes at a time as in a full tile, at most 5.4e-4 in band probability, 2.1e-4 in `Q`, and 8.5e-4 turns in phase. With
  `--fp32`, at most 4.8e-6, 1.8e-6, and 7.8e-4. This is rounding: on the cube with the largest phase difference, the
  phase of the usual run moves by up to 3.3e-3 turns if the scan values change by one part in 10 million. No whole tile
  of `192³` was compared.
- **Storage type:** one large feature map waits in memory in `float16`, or in `float32` with `--fp32`. The types of the
  output files don't change.
- **Phase shifts:** next to a branch cut, rounding can shift a whole tile by one turn. In a tile with almost no band, it
  can also shift the phase by a part of a turn. So a new run with the option refuses `--reuse-stage2-sync`.
- **Self-check:** before a run replaces any output, it compares both paths on a small cube of random noise, and stops if
  they differ by more than 0.01. With `bfloat16` autocast, the limit is 3 times the error of the usual path if that is
  more than 0.01.
- **Output folder:** use a new one. After a stopped run, old files in `scratch` or `tifxyz` can mix with the new ones.
- **Other memory:** `--max-ram-chunks`, `--reader-cache-mb`, `--tifxyz-workers`, and `--merge-workers` keep their
  defaults, and the run prints how much they can add. `--max-ram-chunks` is the largest item, and how much of it a run
  uses depends on the size and position of the box. On a computer with little memory, set smaller values:
  `--max-ram-chunks 4 --reader-cache-mb 64 --tifxyz-workers 1 --merge-workers 1`. With them, four tiles of `192³` on MPS
  completed with a peak of 2.3 GB.
- **MPS against the CPU, both with this option:** on one tile of `192³`, the stored `band` and `Q` differ by at most one
  step, and the phase by at most 6.1e-4 turns. The peak memory footprint of the process was 2.2 GB on MPS and 1.4 to
  1.6 GB on the CPU. On an Apple M3, two runs took 74 s and 79 s on MPS, and 214 s and 241 s on the CPU with 4 threads.
- **PyTorch on Apple Silicon:** tested with PyTorch 2.16.0 only. The run sets an allocator option without a public
  function. With an earlier version, it doesn't set the option, prints a warning, and continues, but one tile of `192³`
  can need more than 2.4 GB.

## Legacy Inference Models

Inference-only support for published Hugging Face checkpoints
(`scrollprize/winding_surface_model` and `scrollprize/winding_model_9um`) lives
under `vesuvius.neural_tracing.winding_models.legacy` (see `../legacy/README.md`).
