# Candle-inspired March ML library implementation plan

## Goal

Build a March library for composing neural-network layers, running the existing
Hugging Face checkpoints, and training small models on CPU. The first training
example learns movie-review sentiment from frozen MiniLM embeddings.

## Design

Candle’s separation of tensor operations, neural-network layers, and model
implementations is the architectural reference. [Candle package structure](https://github.com/huggingface/candle#structure)

| Layer | Ownership |
| --- | --- |
| Native math | `blas` owns the Accelerate and OpenBLAS bindings. |
| Tensor operations | `tensor_cpu` owns checked FP32 matrix operations. `tensor_metal` owns optional Metal storage and matrix kernels. |
| Neural-network layers | Start with an `Nn` module in `march_ml` for shared forward operations, and a `Train` module for explicit gradients, loss, and SGD. |
| Models and format adapters | `march_ml` owns model graphs, tokenizers, SafeTensors and GGUF loading, and model-specific generation state. |
| Applications | Examples own dataset preparation, training loops, metrics, and serving or search workflows. |

The inference baseline is the [library structure and pinned checks](../../../README.md).
The first milestone uses row-major dense FP32 CPU matrices. Activations are
`[rows, input_width]` and linear weights are `[output_width, input_width]`.
Bias is a vector of length `output_width`. Forward functions return
`Result` for invalid shapes and options. Training creates updated parameter
values after a complete, validated step.

Use the existing `MiniLm`, `DistilBert`, `Reranker`, and `Decoder` entry
points as compatibility contracts. Forge resolves native dependencies and
selects BLAS by operating system. Keep Metal opt-in. Keep the fast tests
independent of downloaded data and run checkpoint comparisons explicitly.
Record changes in local commits during implementation. Publication requires
a separate decision.

## First classifier

Use **SST‑2** to classify movie-review sentences as negative or positive.
Freeze `all-MiniLM-L6-v2`, cache its 384-value embeddings in memory, and
train a two-output linear layer. Score the labeled validation split and
report validation loss, accuracy, and macro F1. Report the majority-class
baseline and, when the pinned DistilBERT checkpoint is available, its scores
on the same validation rows. DistilBERT provides an existing inference
reference. [SST‑2 dataset card](https://huggingface.co/datasets/stanfordnlp/sst2/blob/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/README.md) · [DistilBERT checkpoint](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english)

Pin the SST‑2 dataset at `8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb`.
For the first run, select 256 training rows per label in ascending SHA‑256
order of the UTF‑8 string `march-sst2-v1:<idx>`. Keep all 872 labeled
validation rows in source order. Use label 0 for negative and 1 for positive.
The public test split has hidden labels. Store the downloaded data and
derived features in an ignored local directory. [Pinned data files](https://huggingface.co/datasets/stanfordnlp/sst2/tree/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/data)

## Implementation milestones

### 1. Share CPU forward layers

Create `lib/nn.march` and `test/nn_test.march`. Use
`TensorCpu.F32Matrix` as `Matrix` in the API descriptions below.

- [x] Add a failing linear projection test. Given
  `X=[[1,2],[3,4]]`, `W=[[2,0],[-1,1]]`, and `b=[1,-2]`, expect
  `[[3,-1],[7,-1]]`. Add cases for absent bias, a bias of the wrong length,
  and incompatible input width. Run `forge test test/nn_test.march`.
- [x] Implement `Nn.linear_forward(x, weight, bias) -> Result(Matrix, String)`
  with `TensorCpu.matmul_transposed_rhs` and the existing FP32 bias kernel.
  Use `Option(NativeF32Arr)` for bias. Check dimensions before calling
  native code.
- [x] Expose `Nn.layer_norm(x, residual, scale, bias)` and
  `Nn.rms_norm(x, scale, epsilon, groups)` using the current validated
  kernels. Normalization inputs and outputs are `NativeF32Arr`.
  LayerNorm accepts an optional residual and uses BERT’s existing
  epsilon of `1e-12`. Expose `Nn.encoder_attention(q, k, v, hidden, heads)`
  and `Nn.causal_attention(q, k, v, heads, kv_heads, head_width)` with their
  existing bidirectional and causal semantics. The decoder supplies its
  assembled key and value cache and owns cache updates.
- [x] Route dense BERT and decoder projections through the shared linear CPU
  operation. Preserve BERT’s grouped projection callback for Metal and the
  decoder’s packed-weight dispatch. Run `forge test`, then
  `python3 scripts/verify_models.py --llama-server /path/to/llama-server`
  with the pinned weights on macOS and Linux ARM64. When the Metal integration
  is affected, run `forge build --release` in `examples/metal` and compare
  its output with the CPU reference.

Verification passed on macOS with Accelerate and Linux ARM64 with OpenBLAS.
Each ran 33 fast tests and verified seven SafeTensors and two GGUF checkpoints.
The Metal MiniLM example also matched the reference on macOS.

### 2. Add gradients, loss, and one optimizer

Create `lib/train.march` and `test/train_test.march`. Extend
`../blas/lib/blas.march`, `../blas/native/blas.c`, and
`../tensor_cpu/lib/tensor_cpu.march` with a checked transposed-left matrix
multiply for the weight gradient.

- [x] Add a failing linear backward reference test.
  Reuse the fixture from task 1 with upstream gradient
  `G=[[1,2],[3,4]]`. Expect `dX=[[0,2],[2,4]]`,
  `dW=[[10,14],[14,20]]`, and `db=[4,6]`. Add a central finite-difference
  check with step `1e-3` and absolute tolerance `2e-3`.
- [x] Implement `Train.linear_backward(x, weight, upstream, has_bias)`.
  Return input and weight gradients as matrices and the bias gradient as
  `Option(NativeF32Arr)`. Compute `dX=G W`, `dW=Gᵀ X`, and
  `db=sum_rows(G)`. In the BLAS and Tensor CPU suites, check
  `[[1,2],[3,4],[5,6]]ᵀ @ [[1],[2],[3]] == [[22],[28]]` to catch
  leading-dimension errors.
- [x] Implement `Train.cross_entropy(logits, targets)` returning mean loss
  and the gradient of the logits, and `Train.sgd(parameter, gradient,
  learning_rate)` returning an updated matrix. Use max-shifted log-sum-exp.
  Test logits of magnitude 1,000, empty batches, wrong target count,
  out-of-range labels, incompatible shapes, and nonfinite values or learning
  rates. Reject invalid input before updating parameters.
- [x] Train a synthetic two-class fixture with rows
  `[[-2,0],[-1,0],[1,0],[2,0]]` and targets `[0,0,1,1]`. Start at zero
  parameters and run 40 full-batch SGD steps with learning rate `0.25`.
  Require final mean loss below `0.1` and predictions `[0,1]` for held-out
  inputs `[[-1.5,0],[1.5,0]]`. Run `forge test test/train_test.march`,
  then the BLAS and Tensor CPU suites on both CPU backends.

The synthetic classifier passed on macOS with Accelerate and Linux ARM64 with
OpenBLAS. All four library suites passed on both platforms, and each package's
input lemma was proved by March.

### 3. Train the frozen MiniLM classifier

Create `scripts/prepare_sst2.py` and `examples/train_minilm_head.march`.
Keep data conversion in the example tooling and run training in compiled March.

- [x] Prepare separate local `train.jsonl` and `validation.jsonl` files at
  the dataset pin above. Each record has `id`, `sentence`, and `label`.
  Verify the two source Parquet SHA-256 values before conversion. The train
  file uses `c7921283b75a42e685f50edecb96798607ea0fcbfd0739ee8975f22c12d55f09`
  and validation uses
  `fb00fe008f6828f86ba2beda8415a4cf5da0c884f21c5f238c87131b5aa19529`.
  Test the deterministic subset and reject invalid labels or empty splits.
- [x] Use `MiniLm.embed` once per sentence per run. Use `Nn.linear_forward`,
  `Train.cross_entropy`, `Train.linear_backward`, and `Train.sgd` to
  update just the head. Use zero initial weights and bias, 200 full-batch
  steps, and learning rate `0.5` for the first run. Wrap the bias and bias
  gradient as single-row matrices for SGD. Record the settings alongside the
  metrics. Accept separate train and validation files in the CLI.
- [x] Run the opt-in example on both platforms with the same rows and
  settings. Require finite metrics, lower training loss than the zero-weight
  head, and validation macro F1 above the majority-class baseline. Compare
  initial loss and one update with an equivalent PyTorch head. Use the
  validation result as a smoke check and record the score difference from
  the DistilBERT reference.

macOS ARM64 with Accelerate and Linux ARM64 with OpenBLAS produced identical
validation accuracy and macro F1 on the byte-identical JSONL splits. Training
loss fell from `0.693147` to `0.482457` after 200 steps at `0.5` on 512 rows.

| Classifier on 872 validation rows | Loss | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Frozen MiniLM with a trained linear head | 0.541221 | 75.00% | 75.00% |
| Training majority class, with ties assigned to label 0 | | 49.08% | 32.92% |
| Pinned DistilBERT SST-2 | 0.390203 | 91.06% | 91.04% |

DistilBERT leads the linear head by 16.06 percentage points in accuracy and
16.04 in macro F1. On both platforms the first SGD step matched PyTorch,
with an initial loss difference of `1.81e-7`, weight error below `3.1e-9`,
and identical biases.

Tasks 1–3 deliver a useful first release candidate for shared inference and
CPU head training.

### 4. Add a small reverse-mode autodiff engine

Create `lib/autodiff.march` and `test/autodiff_test.march`.

- [x] Define a graph as an ordered list of operations for constant matrices,
  named parameters, linear, addition, ReLU, and a final scalar cross-entropy
  loss. Graph operands refer to earlier list indices. Export
  `Autodiff.value_and_grad(ops, parameters)` returning the scalar loss and
  a map from parameter name to gradient. Keep activation and gradient
  storage scoped to each call.
- [x] Reuse the explicit backward primitives. Accumulate gradients when
  an activation or named parameter is used twice. Test a zero `[1,2]`
  parameter added to itself before a loss with target 0. Expect gradient
  `[-1,1]`. Reject unknown parameters, incompatible shapes, forward
  references, and graphs whose last operation cannot produce a scalar loss.
- [x] Add a deterministic two-layer MLP test. Compare its gradients with
  finite differences in the fast suite, then add an opt-in comparison with
  PyTorch for a full update. Run `forge test test/autodiff_test.march`.

All 50 fast March ML tests passed on macOS ARM64 with Accelerate and Linux
ARM64 with OpenBLAS. The same MLP update lowered loss from `1.283975` to
`1.075515` on both platforms. The largest absolute differences from PyTorch
were `5.96e-8` for gradients and `7.45e-9` for updated parameters.

### 5. Save and resume training

Add a checkpoint module under `march_ml` and reuse the SafeTensors reader.
Keep file authority on the checkpoint entry points.

- [x] Write a single FP32 SafeTensors checkpoint with stable parameter names,
  shapes, a format version, the training step, and optimizer metadata.
  Write to a sibling temporary file and atomically rename it after success.
- [x] Validate the complete checkpoint before returning restored parameters.
  Cover missing or extra names, wrong shape, truncated data, and an
  unsupported version. Verify that a save-and-resume run gives the same
  next SGD update as an uninterrupted run with the same inputs and settings.

The checkpoint tests passed on macOS ARM64 and Linux ARM64, including an
identical next SGD update after restore. A round trip through Python
SafeTensors preserved metadata, shapes, and FP32 bytes. A forced mid-write
failure preserved the destination and removed the sibling temporary file.
Concurrent saves exposed only complete checkpoints, and a scoped consumer
verified that saves require write authority for the destination directory.
All 55 March ML tests and all nine pinned inference checkpoints passed
on both platforms.

### 6. Fine-tune one encoder block, then revisit package boundaries

Create `examples/finetune_minilm_block.march` and `test/encoder_grad_test.march`.

- [x] Extend the training operators with GELU, LayerNorm, and bidirectional
  attention, using the addition gradient from task 4 for residuals. Use tiny
  FP32 fixtures to compare gradients with PyTorch. Train the last MiniLM
  encoder block and the SST‑2 head with the earlier blocks frozen. Start with
  unpadded sequences and dropout set to zero. Record batch size, sequence
  length, peak memory, and step time.
- [x] Reuse the task 3 split to compare frozen-head and fine-tuned results
  under the same evaluation protocol. Keep the inference checkpoint suite
  green after wiring in trainable weights.
- [x] Revisit the `nn` package boundary after wiring in fine-tuning. Both
  paths use `Nn` inside `march_ml`, so it stays there. A standalone package
  will need independent inference and training consumers that build from
  their lockfiles offline on macOS and Linux ARM64.

The experiment used the same 512 training and 872 validation rows as task 3.
After the 200-step frozen-head warm-up, it alternated labels before forming
32 batches of 16 and ran one epoch. The longest examples had 65 training
tokens and 55 validation tokens. The GELU, LayerNorm, and attention fixtures
matched PyTorch within 2.39e-7 on both platforms.

| Platform | Frozen validation loss | Fine-tuned validation loss | Validation accuracy (both) | Mean fine-tuning step | Peak process RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| macOS ARM64, Accelerate | 0.54122 | 0.53152 | 75.00% | 555 ms | 811,614,208 bytes |
| Linux ARM64, OpenBLAS | 0.54122 | 0.53152 | 75.00% | 548 ms | 626,028,544 bytes |

Macro F1 rounded to 0.7500 for both models on both platforms. The final
block's normalization bias changed by up to 0.0008473.
In a macOS control with the same additional 32 head updates and the encoder
rate set to zero, validation loss was 0.54021 and accuracy was 74.89%.

## Review focus

- Rectangular weights and missing or malformed bias exercise the layout and
  native argument checks in tasks 1 and 2.
- Large logits, invalid class labels, and nonfinite updates exercise the loss
  and optimizer boundary in task 2.
- Deterministic train and validation selection plus the frozen encoder are
  checked in task 3.
- Reused parameters and invalid graph references exercise gradient accumulation
  and graph validation in task 4.
- Partial writes, incompatible shapes, and resumed updates exercise the
  persistence contract in task 5.

## Definition of done for the first milestone

Existing models pass the pinned reference suite on both CPU backends. The
fast suite includes shape, numerical-stability, and gradient tests. The
compiled SST‑2 example learns a classifier with reproducible train and
validation metrics. The new module interfaces and data preparation command
are documented alongside the existing examples.
