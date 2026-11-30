# March ML

March ML runs local CPU inference, small-model training, and daily forecasting in March. It provides
384-value sentence embeddings from all-MiniLM-L6-v2, BGE Small English v1.5, and E5-small-v2,
English sentiment classification from DistilBERT SST-2, passage reranking from MS MARCO
MiniLM-L6-v2, image classification with ViT Base, and greedy text generation with a KV cache from Qwen3-0.6B,
Qwen2.5-0.5B-Instruct, and SmolLM2-135M-Instruct.

## Build

Keep the `blas`, `tensor_cpu`, and `image_codec` Forge projects in sibling directories. Use
March with the compiled FP32 FFI and Forge with OS-scoped FFI tables and
`[ffi] dependencies`, plus a C compiler and Rust 1.88 or later. Forge selects Apple
Accelerate on macOS and OpenBLAS on Linux. On Debian and Ubuntu, install
`libopenblas-dev`. [Forge OS selectors](https://github.com/march-language/march/pull/1358)

```sh
forge test
```

The examples run with `forge run --compiled`. Model files are fetched from
pinned Hugging Face revisions and cached under `.models/`. Inference uses the
local files and has no Python dependency. The Rust bridge loads
`tokenizer.json` or an uncased BERT `vocab.txt` through Hugging Face Tokenizers.

## Run a pinned Hugging Face model

```sh
forge march_ml.hf --list
forge march_ml.hf sentence-transformers/all-MiniLM-L6-v2 --fetch-only
forge --offline march_ml.hf sentence-transformers/all-MiniLM-L6-v2 "An example sentence."
forge march_ml.hf Qwen/Qwen2.5-0.5B-Instruct-GGUF "Write a greeting." --variant q8_0 --max-tokens 16
```

The task selects the embedding, sentiment, image classification, reranking, or generation loader
from the model ID. It prints inference results as JSON. For a reranker,
give the query followed by one or more passage arguments. `--fetch-only`
prints the verified snapshot directory. GGUF defaults to `q4_0` and also
supports `q8_0`. `--list` shows every supported ID and variant.
Use `--input-json FILE` for text containing newlines. The file holds a JSON
array of input strings in the same order as the task arguments.

Files are pinned by Hugging Face commit and SHA-256. The cache defaults to
`.models/hf/<owner>/<repo>/<commit>/<variant>` in the current directory.
Use `--cache-dir DIR` to share the cache. Online mode uses `curl` to fill
missing entries and replace files with a mismatched checksum. Enable offline
mode with Forge's `--offline` flag or the `FORGE_OFFLINE` environment setting.
An offline run reuses a complete verified snapshot and reports missing or
corrupt files without modifying the cache. The task needs `sha256sum` or
`shasum` in both modes, and `mktemp` for downloads.

In March code, import `HuggingFace` and pass the same repository ID to the
loader:

```march
let result = HuggingFace.load("sentence-transformers/all-MiniLM-L6-v2",
  { cache_dir: ".models/hf", offline: true, variant: None })
```

On success, match `HuggingFace.Embedder`, `HuggingFace.Classifier`,
`HuggingFace.ImageClassifier`, `HuggingFace.PassageReranker`, or `HuggingFace.TextGenerator` to call the
corresponding model API. `HuggingFace.prepare` takes the same arguments and
returns the verified directory. Build callers with the native providers
below and grant `IO.FileRead`, `IO.FileWrite`, `IO.Process`, `IO.Foreign`,
and `IO.Foreign.Blocking`. With Forge's declared dependency task discovery,
run `forge march_ml.hf` directly from an app whose manifest lists `march_ml`
under `[deps]`. Keep the native provider opt-ins in the app manifest.

## Library boundaries

- March provides native arrays and the FFI. Forge resolves packages and their
  opted-in native bindings.
- `blas` owns the platform BLAS binding. `tensor_cpu` builds dense matrix
  operations on that binding.
- `image_codec` decodes images to RGB and provides bilinear resizing.
  ViT defines its own input size and normalization in `march_ml`.
- `march_ml` owns model loaders, tokenization, inference graphs, and private
  native kernels. `Nn` provides shared CPU operations for dense projections,
  normalization, and attention. `Train` provides linear gradients, mean
  cross-entropy, and SGD on FP32 matrices. `HuggingFace` resolves pinned
  snapshots and hands them to `MiniLm`, `DistilBert`, `Reranker`, `Vit`, or `Decoder`.
- The optional `tensor_metal` package provides Apple GPU matrix multiplication
  for applications that select it. The CPU backend is the default.

An application using `HuggingFace` grants the needed capabilities on the
dependency and opts in to the native providers:

```toml
[deps]
march_ml = { git = "https://github.com/march-language/march_ml.git", tag = "v0.1.0", grant = ["IO.FileRead", "IO.FileWrite", "IO.Process", "IO.Foreign", "IO.Foreign.Blocking"] }

[ffi]
dependencies = ["march_ml", "blas", "image_codec"]
```

Verify a tagged release in an isolated consumer with Python 3.11 or later.
The check resolves the Git dependencies, builds the consumer online and
offline from its lockfile, and checks the tokenizer output and embedding:

```sh
python3 scripts/verify_consumer.py "$MARCH_ML_GIT_URL" "$MARCH_ML_TAG" \
  .models/all-MiniLM-L6-v2
```

The **Release consumer** GitHub Actions workflow runs the same check on macOS
and Ubuntu. Dispatch it with the package tag and a March toolchain ref that
includes native dependency support.

## Forecast a daily series

`Forecast.fit` learns a piecewise-linear trend, weekly or yearly Fourier
seasonality, and optional event effects from timestamped observations.
`Forecast.predict` estimates values for requested days and returns each
additive component. The module uses the March standard library.

Represent dates as UTC days since `1970-01-01`, within Gregorian years 1
through 9999. Fit at least two distinct days with finite values. Input rows may
be unsorted and may skip days. Use `Forecast.default_options()` for weekly
seasonality and a ridge penalty of `0.1`. Set `yearly_order` to enable yearly
seasonality and provide `changepoints` strictly inside the training span to
allow slope changes. Each named event lists historical and known future dates
and needs at least one occurrence in the observations.

Save this as `forecast-input.json` to extrapolate a simple daily trend:

```json
{
  "observations": [{"day": 0, "value": 100.0}, {"day": 1, "value": 110.0}],
  "days": [2, 3],
  "options": {"weekly_order": 0, "ridge": 0.0}
}
```

```sh
forge run --compiled examples/forecast_daily.march -- forecast-input.json
uv run --python 3.11 scripts/verify_forecast.py
```

The optional Python verifier compares March, Prophet, and a same-weekday
baseline on the same rolling 30-day holdouts from Prophet's pinned daily
page-view dataset. It reports mean absolute error and uses only observations
available by each cutoff for the baseline.

Across the 90 held-out days in the pinned example, mean absolute error was
`0.3861` for March, `0.3841` for Prophet 1.5.0, and `0.4769` for the same-weekday
baseline. These are errors in the dataset's log page-view units.

### Backtest daily data from CSV

Give the example a `ds,y` CSV with ISO dates, such as `2025-01-01`, and one
finite value per observed day.

```sh
forge --offline run --compiled examples/forecast_csv.march -- daily.csv
```

The JSON report compares last value, weekly seasonal naïve, exponential
smoothing with alpha `0.3`, and the default additive fit. Each method returns
a 14-day forecast, overall mean absolute error, and error by lead over
up to twelve recent 14-day windows with observed targets. A missing target
is skipped, and an unseen seasonal phase uses the latest observed value.
The report lists the candidate methods so you can choose from the results.

When a lead has at least four backtest errors, its forecast includes an
empirical 80% prediction band and the number of errors used. `interval_check` reports
coverage and average width on the newest usable window using only outcomes
available at that window's cutoff. For short histories the corresponding
scores or bands are `null`. Use `ForecastBacktest.evaluate` to change the
horizon, stride, history requirement, or candidate methods from March.

### Backtest and predict with one Forge task

```sh
forge --offline march_ml.forecast backtest backtest.json
forge --offline march_ml.forecast predict next-forecast.json
```

Use one request format for both commands. `predict` takes one entry in
`origins`. `backtest` takes one or more entries and evaluates them in cutoff
order. Any requested Chronos variant reuses the standard Forge Hub cache
or the directory supplied with `--cache-dir`.

```json
{
  "step_seconds": 3600,
  "horizon": 2,
  "origins": [{"cutoff": 7200, "start": 10800}],
  "observations": [
    {"at": 0, "available_at": 3600, "value": 100},
    {"at": 3600, "available_at": 7200, "value": 104},
    {"at": 10800, "available_at": 14400, "value": 110},
    {"at": 14400, "available_at": 18000, "value": 114}
  ],
  "covariates": [
    {"name": "grid", "at": 10800, "issued_at": 7000, "value": 108},
    {"name": "grid", "at": 14400, "issued_at": 7000, "value": 112}
  ],
  "models": ["last_value", "external:grid"]
}
```

Timestamps are integer Unix seconds on a UTC grid. Omit observations for
gaps. `available_at` defaults to the observation timestamp. Set it explicitly
when a value is published later. A cutoff uses observations timestamped
before it and available by it. For each named covariate and target time,
the task selects the most recent vintage issued by the cutoff. The optional
`start` defaults to the cutoff. The gap from cutoff to start and the delivery
horizon can total up to 1,024 steps. Set `include_gap_covariates` to `false`
to pass future covariates only for the delivery period. Models use up to
8,192 history steps.

The model names are `last_value`, `seasonal_naive`,
`exponential_smoothing`, `additive`, `chronos-2-small`, and
`chronos-2-small-with-covariates`. `seasonal_period` sets the number of steps
per season and defaults to a week when the cadence divides it. The additive
model uses elapsed time for its calendar terms. Chronos accepts up to seven
named numeric covariates.

Use `external:<name>` to score a supplied forecast and `bias:<name>` to
train a median error correction per delivery lead. A lead gets zero
correction until at least three earlier forecast errors were available by
the current cutoff. Include `training_origins` in a prediction request to
supply earlier historical windows for fitting the correction. In a backtest,
each earlier evaluation window also becomes eligible for subsequent cutoffs.

Backtests report MAE, mean pinball loss across P10/P50/P90, 80% interval
coverage and width, metrics by delivery lead, and process CPU and elapsed
time per fold. Interval metrics are null for point-only models. Prediction
returns timestamped forecasts. `ForecastSeries` owns the time grid and
information available at each cutoff. `ForecastReplay.run` accepts a model callback and
implements rolling replay, scoring, and local bias fitting. `ForecastModels` supplies the model adapters.

The optional replay command prepares the pinned page-view and Foretec
datasets and runs both cases through the offline Forge task. For these
historical fixtures, actuals are treated as available at interval end
because the dataset gives their delivery time. The electricity replay uses
the grid operator forecasts archived at the day-ahead cutoff. It uses
delivery-period future covariates to match the upstream reference replay.

```sh
forge march_ml.hf autogluon/chronos-2-small --fetch-only
uv run --python 3.11 scripts/replay_forecasts.py --fetch --verify
```

### Explore forecasts in Scroll

Install [Scroll](https://github.com/march-language/scroll) and open a notebook
with `forge notebook serve`. It runs the cells from the `march_ml` root with
this project's libraries and its pinned toolchain, wherever you start it.
Select **Restart & Run All** to run every cell.

- [Live forecast](examples/scroll/forecast_live.scrollmd) loads the pinned
  daily page-view series, shows it as a table, and forecasts it with the
  model and horizon you pick. The chart shows history, the median and an 80%
  interval; a table backtests the baselines on rolling windows. Changing the
  model redraws the chart without re-running the backtest. Chronos-2 Small
  forecasts live when cells are compiled: set `MARCH_REPL_INTERP=0` in
  Scroll's **Env** and select **Restart & Run All** (this needs a March with
  march-language/march#1367). In the interpreter, Chronos cannot pass its
  FP32 weights to BLAS, so the notebook reads the forecast that
  `examples/forecast_chronos_csv.march` made instead.

  ```sh
  forge notebook serve examples/scroll/forecast_live.scrollmd
  ```

- [Daily backtest](examples/scroll/daily_backtest.scrollmd) computes a weekly
  baseline and charts it against synthetic orders. It runs with no model or
  data downloads.

  ```sh
  forge notebook serve examples/scroll/daily_backtest.scrollmd
  ```

- [Electricity replay](examples/scroll/electricity_replay.scrollmd) shows the
  replay report as a table and charts error by delivery lead for the grid
  operator, the weekly baseline and Chronos-2 Small. Controls choose the
  comparison and the lead window; changing one re-draws the chart without
  reading the report again. Run the replay commands above first to create
  `.models/forecast/replay/electricity-report.json`.

  ```sh
  forge notebook serve examples/scroll/electricity_replay.scrollmd
  ```

### Run a pinned Chronos-2 Small forecast

```sh
forge march_ml.hf autogluon/chronos-2-small --fetch-only
forge --offline march_ml.hf autogluon/chronos-2-small --input-json forecast.json
```

```json
{
  "history": [100.0, 104.0, null, 113.0, 116.0, 119.0],
  "horizon": 2,
  "covariates": [
    {"past": [0, 0, 0, 1, 1, 1], "future": [1, 0]}
  ]
}
```

Supply one target on a regular grid. Use `null` to retain the position of a
missing observation. Each optional numeric covariate aligns with the history
and horizon. The loader uses the latest 8192 history steps, supports 1 to
1024 forecast steps and up to seven covariates, and returns rows in P10, P50,
P90 order. From March, call `HuggingFace.load` with the same model ID and pass
the model inside `HuggingFace.Forecaster` to `Chronos2.predict`. Use
`float_nan()` for missing entries in the March API.

```sh
uv run --python 3.11 scripts/verify_chronos.py
uv run --python 3.11 scripts/benchmark_forecasting.py --fetch
uv run --offline --python 3.11 scripts/benchmark_forecasting.py
```

The optional verifier compares March against the upstream Chronos CPU pipeline
on the same offline checkpoint. The separate benchmark compares the two
upstream CPU references and runs the daily baselines through March. It checks
checkpoint and data hashes and reports mean absolute error of the P50 forecast, pinball loss, 80% interval coverage and width, and warm inference
time. `--fetch` populates the benchmark cache. Subsequent runs read it locally.

| Workload | Weekly naïve MAE | Chronos-2 Small MAE | Timestral-28M MAE |
| --- | ---: | ---: | ---: |
| Daily log page views | 0.369 | 0.330 | 0.311 |
| France electricity load, target only | 946 MW | 699 MW | 656 MW |
| France electricity load, with grid forecast | 946 MW | 697 MW | 664 MW |

The daily benchmark uses the same 12 cutoffs and 167 targets as the CSV
example. The electricity benchmark uses 672 quarters across seven complete
delivery days, with the target history cut off at the 11:30 Europe/Paris
gate. France's grid forecast is the previously issued `tso_cutoff`
series. Used directly, it scored 617 MW MAE. With it as a covariate, the
Chronos 80% interval covered 82% of quarters and averaged 3,481 MW wide,
compared with 74% coverage and 2,148 MW without the covariate.
[Foretec Energy Bench data (CC BY 4.0)](https://huggingface.co/datasets/ujohn33/foretec-energy-bench)

### Prototype Chronos on Metal

The optional [Chronos Metal benchmark](examples/forecast_metal/README.md)
runs the encoder on the Apple GPU and compares forecast parity, warm
latency, and first-run graph cost against Accelerate.

## CPU training

Use `Nn.linear_forward` with output-by-input weights to compute logits.
`Train.cross_entropy` takes one zero-based class index per row and returns
the mean loss and a logits gradient. `Train.linear_backward` returns the
input, weight, and optional bias gradients. `Train.sgd` returns a new
parameter matrix from a same-shaped gradient and a finite, nonnegative rate.
The fast training tests exercise the full update on a small two-class fixture.

March checks the dimension, label count, attention head, and learning rate
refinements at compile time. The libraries include lemmas for matrix extents,
row-major offsets, resident Metal shapes, and causal attention visibility.
Public operations return `Err` for invalid dynamic inputs.

### Differentiate a two-layer MLP

`Autodiff.value_and_grad` accepts an ordered list of operations and a map of
named FP32 matrices. The graph supports constants, parameters, linear layers,
addition, ReLU, GELU, LayerNorm, bidirectional attention, and normalized mean
pooling. Use cross-entropy as the final operation when computing gradients.
Operands refer to earlier zero-based indices. Pass linear biases as
single-row matrices. The result contains the scalar loss and gradients for
the parameters that affect it, with contributions from shared nodes summed.

```sh
forge run --compiled examples/autodiff_mlp.march
uv run --python 3.11 scripts/verify_autodiff.py
```

The compiled example runs a full SGD step. The opt-in PyTorch check compares
the loss before and after the step, the gradients, and the updated parameters.

### Save and resume training

`Checkpoint.save(path, state)` writes the named FP32 matrices, last completed
step, and `Checkpoint.Sgd(rate)` settings in one versioned SafeTensors file.
The save stages a file beside the destination and atomically replaces the
destination after the staged file is complete. Grant write authority for
the destination and its directory.

`Checkpoint.load(path, expected)` takes a map from parameter name to
`(rows, cols)`. It checks the full archive, exact parameter names and shapes,
and optimizer settings before returning the state for the next training step.
[SafeTensors format](https://github.com/safetensors/safetensors#format)

### Train a sentiment classifier on frozen MiniLM embeddings

Prepare SST-2 locally with Python 3.11 and `uv`. The preparation script
checks each pinned Parquet digest, selects 256 training rows per class by
hash of the source ID, and keeps all 872 labeled validation rows in order.
The example embeds each sentence once and trains a zero-initialized linear
head for 200 full-batch steps at a learning rate of `0.5`.

```sh
scripts/fetch_minilm.sh
scripts/fetch_distilbert.sh
uv run --python 3.11 scripts/prepare_sst2.py
forge run --compiled examples/train_minilm_head.march -- \
  .models/all-MiniLM-L6-v2 .models/sst2/train.jsonl .models/sst2/validation.jsonl \
  --distilbert .models/distilbert-sst2
```

The example prints JSON with the settings, training losses, validation
loss, accuracy, and macro F1. It includes a majority-class baseline and,
when given `--distilbert`, scores the reference model on those validation rows.
The balanced training split breaks the majority-class tie in favor of label 0.
The compiled example reads the prepared JSONL directly.

Run the opt-in check to compare the initial loss and first SGD update with
PyTorch and verify that the validation macro F1 beats the majority baseline.

```sh
uv run --python 3.11 scripts/verify_sst2.py
```

The data-preparation unit tests run without a model download or PyArrow.

```sh
python3 -m unittest discover -s test -p test_prepare_sst2.py
```

### Fine-tune the last MiniLM encoder block

Use the same prepared SST-2 split. The example freezes the embeddings and
first five encoder blocks, caches their token activations, and trains the
same frozen-encoder head used above. It then updates that head and the
last encoder block on one pass through the training split. Each sample is
unpadded and dropout is disabled. The example alternates labels before forming
batches. The default batch size is 16, with SGD rates of `0.01` for the
encoder block and `0.05` for the head.

```sh
forge run --compiled examples/finetune_minilm_block.march -- \
  .models/all-MiniLM-L6-v2 .models/sst2/train.jsonl .models/sst2/validation.jsonl
uv run --python 3.11 scripts/verify_encoder_grad.py
```

The example prints both validation results, the longest sequence in each
split, the number and mean duration of fine-tuning steps, and peak process
RSS. The opt-in PyTorch check compares the compiled GELU, LayerNorm, and
bidirectional attention gradients on small FP32 fixtures.

## Embed a sentence

```sh
scripts/fetch_minilm.sh
forge run --compiled examples/embed.march -- \
  .models/all-MiniLM-L6-v2 "This is an example sentence."
```

`MiniLm.embed` processes one unpadded input at a time, with a maximum of
256 tokens including special tokens. It returns a mean-pooled, L2-normalized
FP32 embedding. The example prints JSON with the input IDs and embedding.

```sh
scripts/fetch_bge.sh
forge run --compiled examples/embed.march -- --bge \
  .models/bge-small-en-v1.5 "This is an example sentence."
```

Use `MiniLm.load_bge` to load BGE Small with the same embedding API. BGE
supports input up to 512 tokens and returns an L2-normalized CLS embedding.

For E5-small-v2 retrieval, prefix queries with `query: ` and passages with
`passage: `. Use the `query: ` prefix for general-purpose embeddings. E5
returns a mean-pooled, L2-normalized 384-value embedding and truncates at
512 tokens, including special tokens.

```sh
forge march_ml.hf intfloat/e5-small-v2 "query: where is the Eiffel Tower?"
forge --offline march_ml.hf intfloat/e5-small-v2 "passage: The Eiffel Tower is in Paris."
```

Use `MiniLm.load_e5` to load an E5 checkpoint directory directly. [E5-small-v2 model card](https://huggingface.co/intfloat/e5-small-v2)

### Metal projections

With a sibling `tensor_metal` checkout, the optional Metal example uploads
projection weights once. Each MiniLM layer submits its query, key, and value
projections together. Attention, normalization, activation functions, and
pooling run on the CPU, so the example transfers activations at the projection
boundaries.

```sh
scripts/fetch_minilm.sh
cd examples/metal
forge build --release
.march/build/release/embed_metal ../../.models/all-MiniLM-L6-v2 "This is an example sentence."
VECLIB_MAXIMUM_THREADS=1 forge bench minilm_projection
```

The benchmark reports elapsed milliseconds for repeated embeddings with the
models already loaded. It checks the output against the CPU path before
timing Accelerate, serial Metal submissions, and batched Metal submissions.

Median milliseconds per embedding on Apple M3 Max with one Accelerate thread:

| Input | Accelerate | Serial Metal | Batched Metal |
| --- | ---: | ---: | ---: |
| 8 tokens | 2.4 | 12.3 | 9.6 |
| 256 tokens | 31.1 | 48.9 | 45.3 |

## Classify sentiment

```sh
scripts/fetch_distilbert.sh
forge run --compiled examples/classify.march -- \
  .models/distilbert-sst2 "I loved this movie."
```

Use `DistilBert.load` and `DistilBert.classify` to classify one unpadded
input at a time, truncating to 512 tokens including special tokens.
The example prints JSON with the token IDs, the predicted label, its
softmax probability, and the logits in negative, positive order.

## Rerank passages

```sh
scripts/fetch_reranker.sh
forge run --compiled examples/rerank.march -- \
  .models/ms-marco-MiniLM-L6-v2 "Where is Berlin?" \
  "Bananas are yellow." "Berlin is in Germany."
```

Call `Reranker.load` once, then call `Reranker.rerank` with a query and candidate
passages. The model reads each query and passage as a single input with a
512-token limit. The example prints a JSON array sorted by descending
relevance and preserves input order for ties. Scores are raw logits.

### Retrieve and rerank a small corpus

```sh
scripts/fetch_minilm.sh
scripts/fetch_reranker.sh
cd examples/retrieve
forge run --compiled lib/main.march -- \
  ../../.models/all-MiniLM-L6-v2 ../../.models/ms-marco-MiniLM-L6-v2 \
  passages.txt 3 "Where in Germany is Berlin?"
```

This standalone Forge app reads one passage per nonblank line. It embeds the
query and corpus with MiniLM, keeps the top `TOP_K` by cosine similarity, and
reranks those passages with the MS MARCO cross-encoder. The JSON
`shortlist` shows retrieval similarities, and `results` shows final ranks with
raw relevance logits. The app computes embeddings for the corpus each run.
For the sample query, reranking moves the passage about northeastern Germany
to the top.

## Generate text

```sh
scripts/fetch_qwen3.sh
forge run --compiled examples/generate.march -- --qwen3 \
  .models/Qwen3-0.6B "What is two plus two?" 8

scripts/fetch_qwen.sh
forge run --compiled examples/generate.march -- \
  .models/Qwen2.5-0.5B-Instruct "What is two plus two?" 8

scripts/fetch_smollm2.sh
forge run --compiled examples/generate.march -- --smollm2 \
  .models/SmolLM2-135M-Instruct "What is two plus two?" 8
```

Use `Decoder.load` with `Decoder.Qwen3`, `Decoder.Qwen25`, or `Decoder.SmolLM2`,
then call `Decoder.prompt_ids`, `Decoder.generate_tokens`, and `Decoder.decode`.
Generation uses the selected model's single-turn chat template and stop tokens.
The Qwen3 template uses non-thinking mode. On Linux ARM64, Qwen3 requires a
March runtime with the mimalloc fix for large allocations at high addresses.
The CPU decoder supports up to 2,048 tokens across the prompt and generated
text. The example prints JSON with prompt IDs, generated IDs, and decoded text.

The Qwen GGUF path uses the same tokenizer and accepts the official Q4_0 and
Q8_0 files. Quantized matrices share the packed checkpoint snapshot. The CPU
kernels decode small tiles as needed and perform the arithmetic in FP32.
The measured peak resident set for one short Qwen generation on Apple M3 Max
was about 1.0 GB for Q4_0 and 1.5 GB for Q8_0. Pre-expanding the matrices used
about 3.5 GB and 4.0 GB. The packed run took about 1.1–1.2 seconds compared
with about 0.7–0.8 seconds for the expanded weights.

```sh
weights=$(scripts/fetch_qwen_gguf.sh q4_0)
forge run --compiled examples/generate.march -- --gguf \
  "$weights" "$(dirname "$weights")/tokenizer.json" "What is two plus two?" 8
```

## Classify an image

```sh
forge march_ml.hf google/vit-base-patch16-224 --fetch-only
forge --offline march_ml.hf google/vit-base-patch16-224 /path/to/image.heic
```

The task accepts JPEG, PNG, WebP, GIF, TIFF, BMP, and HEIC. For animated GIF and WebP,
it classifies the first frame. For multi-page TIFF, it classifies the first page.
It classifies the primary image in HEIC and supports 48 MP JPEG and HEIC sources.
macOS uses Image I/O. Linux HEIC support requires `libheif.so.1` with an HEVC decoder.
The task returns 1,000 raw ImageNet logits and the five highest-ranked labels
with softmax scores. It asks the codec for `224 × 224` RGB and uses the checkpoint's
channel mean and standard deviation of `0.5`. In March code, use
`Vit.preprocess_path` and `Vit.logits_from_pixels` with a model from
`HuggingFace.ImageClassifier`. `Vit.top_classes` gives ranked class IDs,
labels, and scores.

Run the opt-in Candle comparison after fetching the pinned model. The
verifier tests both non-square JPEG and PNG inputs and compares every logit
and the top-five labels and probabilities. It builds the pinned Rust CPU
reference with Cargo and requires Rust 1.89 or later.

```sh
python3 scripts/verify_vit.py
```

## Reference checks

Run the full model suite explicitly with Python 3.11+, `uv`, Forge,
Rust 1.89 or later, and `llama-server` available:

```sh
python3 scripts/verify_models.py --llama-server /path/to/llama-server
```

The suite uses revision-pinned downloads, verifies each asset's SHA-256, and
runs CPU reference checks for nine SafeTensors checkpoints and both Qwen2.5
GGUF variants. It uses `.models/` by default, with E5 and ViT cached under `.models/hf/`.
Pass `--models-dir` to reuse a different checkpoint cache. `forge test`
continues to run the small, checkpoint-free tests.

The **Model verification** workflow runs this suite on macOS with Accelerate
and Linux ARM64 with OpenBLAS. It runs on manual dispatch. Supply a March
commit with native dependency support and the Linux ARM64 allocator fix, plus
the BLAS, Tensor CPU, and image codec repositories and commit refs. The workflow
checks out the packages as siblings and uses the pinned
[llama.cpp b12734 reference](https://github.com/ggml-org/llama.cpp/releases/tag/b12734).
For private sibling repositories, configure a read-only
`MODEL_DEPS_READ_TOKEN` that can access all three.

### Individual checks

The reference scripts require the downloaded checkpoints. The embedding checks
compare token IDs and all 384 embedding values with Transformers/PyTorch. The
SafeTensors decoder checks compare prompt IDs, generated IDs, and decoded text
with Transformers/PyTorch. The DistilBERT check compares token IDs, logits,
labels, and scores. The reranker check compares passage order and relevance
logits. The GGUF check compares generated IDs and text with a local, CPU-only
`llama-server` process.

```sh
uv run --python 3.11 scripts/verify_minilm.py .models/all-MiniLM-L6-v2
uv run --python 3.11 scripts/verify_minilm.py --bge .models/bge-small-en-v1.5
e5=$(forge march_ml.hf intfloat/e5-small-v2 --fetch-only)
uv run --python 3.11 scripts/verify_minilm.py --e5-cache .models/hf "$e5"
uv run --python 3.11 scripts/verify_distilbert.py .models/distilbert-sst2
uv run --python 3.11 scripts/verify_reranker.py .models/ms-marco-MiniLM-L6-v2
uv run --python 3.11 scripts/verify_generation.py --qwen3 .models/Qwen3-0.6B
uv run --python 3.11 scripts/verify_generation.py .models/Qwen2.5-0.5B-Instruct
uv run --python 3.11 scripts/verify_generation.py --smollm2 .models/SmolLM2-135M-Instruct
scripts/fetch_qwen_gguf.sh q8_0
python3 scripts/verify_gguf.py "$(command -v llama-server)" .models/Qwen2.5-0.5B-Instruct-GGUF
```
