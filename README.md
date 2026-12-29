# Run the winding model on an Apple GPU with `--low-memory`

This follows [#3203](https://github.com/ScrollPrize/villa/pull/3203), which runs the winding surface model on a computer with 16 GB, on the processor. With this branch, `--low-memory` also works with `--gpus mps`, on the graphics chip of a Mac.

- **Code:** [`low-memory-apple-gpu`](https://github.com/kmbrgandhi/villa/tree/low-memory-apple-gpu)
- **Changes on top of #3203:** [compare](https://github.com/kmbrgandhi/villa/compare/low-memory-inference...low-memory-apple-gpu)
- **Needs:** #3203, and [#3117](https://github.com/ScrollPrize/villa/pull/3117) by campbelltron1, which adds `--gpus mps`. The branch contains that commit, with its author.

## Example

One full tile (192 x 192 x 192 voxels) of PHerc. 0800, scan `20250521135224` at 8.64 µm:

![Terminal output: without this change the run stops, and with it the run completes](terminal.png)

Long lines are cut, and the paths are shortened. The last line comes from the script that measures time and memory. The run used a local crop of 768 voxels a side.

![The middle depth plane: the scan, the phase from the processor, the phase from the Apple GPU, and the difference](apple_gpu_vs_cpu.png)

Each colored line is a sheet that the model finds, and the color counts the turns. The black area is outside the scan's mask.

| Apple M3, 16 GB, one full tile | Processor, 4 threads | Apple GPU |
|---|---|---|
| Time of the whole command | 214 and 241 s | 74, 79, and 85 s (three runs) |
| Peak memory (macOS footprint) | 1.4 and 1.5 GB | 2.0 to 2.2 GB |

The stored `band` and `Q` differ by at most one step, and the phase by at most 6.1e-4 turns. Four tiles completed with a peak of 2.2 GB and the small values for the other options that `configs/README.md` lists.

## What the change does

PyTorch keeps freed GPU memory, and queued work keeps its buffers alive. On a full tile, that adds up. The change does three things on Apple GPUs:

1. It gives large buffers their own memory block, so that macOS gets each block back.
2. It waits for the queued work after each part of the tile.
3. It returns freed buffers when more than 128 MiB of them collect.

On the processor and on CUDA, these steps do nothing.

## Limits

- Tested on one Mac, with PyTorch 2.16.0 only. The first step uses a PyTorch setting without a public function. On an earlier version, the run prints a warning, continues without it, and can need more memory.
- Not tested on CUDA, or on tiles larger than 192.
- The runs used a low limit for PyTorch's GPU memory (`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.15`). They stayed below the point where it starts to act, but a run with PyTorch's default wasn't measured.
- The native `vc_reader` doesn't build on this Mac, so a small Python stand-in reads and writes the files, as in #3203.
- Tests: 52 pass and 3 are skipped, because they need CUDA.

## AI use

This work was managed by me and constantly iterated with my feedback. Nonetheless, the code and assessment were nearly fully done by Claude (Anthropic).
