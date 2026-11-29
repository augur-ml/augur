#!/bin/sh
set -eu

revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
model_dir=${1:-.models/all-MiniLM-L6-v2}
base=https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
mkdir -p "$model_dir"
for asset in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors; do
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
