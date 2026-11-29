#!/bin/sh
set -eu

revision=5c38ec7c405ec4b44b94cc5a9bb96e735b38267a
model_dir=${1:-.models/bge-small-en-v1.5}
base=https://huggingface.co/BAAI/bge-small-en-v1.5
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
