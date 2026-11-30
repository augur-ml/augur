# Chronos-2 Small on Metal

This opt-in Forge app runs all six Chronos-2 Small encoder blocks in one
MPSGraph invocation on a Metal command queue. FP32 encoder weights stay in
Metal buffers across forecasts. The graph performs rotary embeddings,
temporal and group attention, RMS normalization, and feed-forward layers.
It returns only the target series' future patch rows. The CPU and Metal
benchmarks share March's patch preparation and forecast head.

The prototype requires a Metal-capable Mac with macOS 15 or later. It
batches up to 32 independent requests with the same encoder shape. The
shape includes series count, token count, and future patch count. Each
shape gets a graph cached in memory for the life of the model.

## Run the benchmark

From the March ML project root, prepare the archived datasets and the
pinned checkpoint using the existing workflows.

```sh
checkpoint=$(forge march_ml.hf autogluon/chronos-2-small --fetch-only)
uv run --python 3.11 scripts/replay_forecasts.py --fetch
python3 examples/forecast_metal/prepare.py --output .march/chronos-metal.json
(cd examples/forecast_metal && forge --offline build --release)
VECLIB_MAXIMUM_THREADS=2 examples/forecast_metal/.march/build/release/forecast_metal \
  "$checkpoint" .march/chronos-metal.json 7
```

The fixture generator uses the pinned page-view and French electricity
replays. It includes single-request cases with the full history of the
latest replay origin, shorter histories, independent batches, and a
synthetic missing-data case. Pass `--smoke` to generate just the two-request
missing-data fixture.

The executable checks every P10, P50, and P90 against the CPU encoder and
exits on a mismatch outside `0.002 + 0.00002 * abs(cpu)`. It prints one JSON
object per workload with median warm times for the encoder and full
forecast, plus the first GPU encoder call's elapsed time. The CPU path
loops over requests with threaded Accelerate. Warm full-forecast timings
include patch preparation and the forecast head. The first GPU call can
include graph compilation. Checkpoint loading and the one-time upload
are outside the warm timings.
