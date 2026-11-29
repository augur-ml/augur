#!/bin/sh
set -eu

revision=5a33ba103645800d7b3790c4448546c1b73efc71
model_dir=${1:-.models/SmolLM2-135M-Instruct}
base=https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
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
