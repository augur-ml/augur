#!/bin/sh
set -eu

revision=233902d25c440f23af6f7d6e94d2946bac0bee0a
model_dir=${1:-.models/ms-marco-MiniLM-L6-v2}
base=https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2
mkdir -p "$model_dir"
for asset in config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors; do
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
