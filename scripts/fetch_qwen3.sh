#!/bin/sh
set -eu

revision=c1899de289a04d12100db370d81485cdf75e47ca
model_dir=${1:-.models/Qwen3-0.6B}
base=https://huggingface.co/Qwen/Qwen3-0.6B
mkdir -p "$model_dir"
for asset in config.json tokenizer.json tokenizer_config.json generation_config.json model.safetensors; do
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
