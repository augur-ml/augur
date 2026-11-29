#!/bin/sh
set -eu

revision=714eb0fa89d2f80546fda750413ed43d93601a13
model_dir=${1:-.models/distilbert-sst2}
base=https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
mkdir -p "$model_dir"
for asset in config.json tokenizer_config.json vocab.txt model.safetensors; do
    if [ ! -s "$model_dir/$asset" ]; then
        staging=$(mktemp "$model_dir/.$asset.XXXXXXXX")
        if curl --retry 2 -fsSL "$base/resolve/$revision/$asset" -o "$staging"; then
            mv "$staging" "$model_dir/$asset"
        else
            unlink "$staging"
            exit 1
        fi
    fi
done
printf '%s\n' "$model_dir"
