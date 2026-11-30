# Augur

Augur is machine learning for [March](https://github.com/march-language/march):
local inference on pinned Hugging Face models, time-series forecasting, and
small-model training. It runs on the CPU (Apple Accelerate or OpenBLAS), reads
model files directly, and needs no Python at run time.

| Task | Models | March API |
| --- | --- | --- |
| Sentence embeddings | all-MiniLM-L6-v2, BGE Small English v1.5, E5-small-v2 | `MiniLm` |
| Sentiment | DistilBERT SST-2 | `DistilBert` |
| Passage reranking | MS MARCO MiniLM-L6-v2 | `Reranker` |
| Text generation | Qwen3-0.6B, Qwen2.5-0.5B-Instruct (also GGUF Q4_0/Q8_0), SmolLM2-135M-Instruct | `Decoder` |
| Image classification | ViT Base (patch16-224) | `Vit` |
| Forecasting | Chronos-2 Small, an additive trend and seasonality model, baselines | `Chronos2`, `Forecast`, `ForecastBacktest` |
| Training | Linear heads, small MLPs, the last MiniLM encoder block | `Train`, `Autodiff`, `Checkpoint` |

## Install

You need March 0.8.0 or later, a C compiler and Rust 1.88 or later. On Debian
and Ubuntu, also install `libopenblas-dev`.

Add Augur to your project's `forge.toml`. It needs these capabilities, and your
project opts in to the native code Augur and its dependencies build:

```toml
[deps]
augur = { registry = "forge", version = "0.2.1", grant = ["IO.FileRead", "IO.FileWrite", "IO.Process", "IO.Foreign", "IO.Foreign.Blocking"] }

[ffi]
dependencies = ["augur", "blas", "image-codec"]
```

## Run a model

The `augur.hf` task downloads a pinned checkpoint, checks every file's
SHA-256, and runs it. Results are printed as JSON.

```sh
forge augur.hf sentence-transformers/all-MiniLM-L6-v2 "An example sentence."
forge augur.hf distilbert/distilbert-base-uncased-finetuned-sst-2-english "I loved this movie."
forge augur.hf Qwen/Qwen2.5-0.5B-Instruct-GGUF "Write a greeting." --variant q8_0 --max-tokens 16
forge augur.hf --list
```

Checkpoints are cached under `.models/hf/`. Add `--offline` (`forge --offline augur.hf ...`)
to run from the cache without network access.

From March, load the same model ID and match the kind of model you get back:

```march
let options = { cache_dir: ".models/hf", offline: false, variant: None }
match HuggingFace.load("sentence-transformers/all-MiniLM-L6-v2", options) do
  Ok(HuggingFace.Embedder(model)) -> MiniLm.embed(model, "An example sentence.")
  Ok(_) -> Err("expected an embedding model")
  Err(error) -> Err(error)
end
```

`MiniLm.embed` returns a normalized 384-value `NativeF32Arr`. The other kinds are
`Classifier`, `PassageReranker`, `TextGenerator`, `ImageClassifier` and
`Forecaster`.

## Forecast a series

```sh
forge --offline augur.forecast backtest backtest.json
forge --offline augur.forecast predict next-forecast.json
```

`augur.forecast` replays forecasts at each cutoff using only the data available
then, and scores the models a request lists (Chronos-2 Small, the additive
model, baselines, or a forecast you supply) on the same windows. `examples/forecast_csv.march` does the same for a `ds,y` CSV
file. To explore a forecast interactively, open the
[live forecast notebook](examples/scroll/forecast_live.scrollmd) in
[Scroll](https://github.com/march-language/scroll):

```sh
forge notebook serve examples/scroll/forecast_live.scrollmd
```

## Guides

- [Models](docs/models.md): every model, its example program, input limits and
  output, the `augur.hf` options and cache layout, and Metal projections.
- [Forecasting](docs/forecasting.md): the request format, models, backtest
  metrics, the Scroll notebooks and benchmark results.
- [Training](docs/training.md): gradients, autodiff, checkpoints, and the SST-2
  training and fine-tuning examples.
- [Verification](docs/verification.md): comparing each model against its
  upstream reference implementation, and checking a release from a clean
  project.

## Packages

Augur is split into Forge packages so you only build what you use:

| Package | Contents |
| --- | --- |
| [`augur`](https://github.com/augur-ml/augur) | Model loaders, tokenization, inference, forecasting and training |
| [`blas`](https://github.com/augur-ml/blas) | The platform BLAS binding (Accelerate or OpenBLAS) |
| [`tensor-cpu`](https://github.com/augur-ml/tensor-cpu) | Dense FP32 matrices on top of `blas` |
| [`image-codec`](https://github.com/augur-ml/image-codec) | Image decoding to RGB and resizing |
| [`tensor-metal`](https://github.com/augur-ml/tensor-metal) | Optional matrix multiplication on Apple GPUs |

## Develop

```sh
forge test
forge run --compiled examples/embed.march -- .models/all-MiniLM-L6-v2 "An example sentence."
```

`forge test` runs the tests that need no model download. Each `examples/`
program is described in the guides, and `scripts/fetch_*.sh` fetches the
checkpoints they read.

Augur is released under the [MIT License](LICENSE).
