#!/bin/sh
set -eu

revision=7ae557604adf67be50417f59c2c2f167def9a775
model_dir=${1:-.models/Qwen2.5-0.5B-Instruct}
base=https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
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
