# Training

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

## Differentiate a two-layer MLP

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

## Save and resume training

`Checkpoint.save(path, state)` writes the named FP32 matrices, last completed
step, and `Checkpoint.Sgd(rate)` settings in one versioned SafeTensors file.
The save stages a file beside the destination and atomically replaces the
destination after the staged file is complete. Grant write authority for
the destination and its directory.

`Checkpoint.load(path, expected)` takes a map from parameter name to
`(rows, cols)`. It checks the full archive, exact parameter names and shapes,
and optimizer settings before returning the state for the next training step.
[SafeTensors format](https://github.com/safetensors/safetensors#format)

## Train a sentiment classifier on frozen MiniLM embeddings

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

## Fine-tune the last MiniLM encoder block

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
