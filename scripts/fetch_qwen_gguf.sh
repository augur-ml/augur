#!/bin/sh
set -eu

case ${1:-} in
    q4_0|q8_0) quantization=$1 ;;
    *) printf 'Usage: %s q4_0|q8_0 [MODEL_DIR]\n' "$0" >&2; exit 2 ;;
esac
model_dir=${2:-.models/Qwen2.5-0.5B-Instruct-GGUF}
asset=qwen2.5-0.5b-instruct-$quantization.gguf
gguf_revision=9217f5db79a29953eb74d5343926648285ec7e67
tokenizer_revision=7ae557604adf67be50417f59c2c2f167def9a775
mkdir -p "$model_dir"

fetch() {
    url=$1
    target=$2
    if [ ! -s "$target" ]; then
        staging=$(mktemp "$target.XXXXXXXX")
        if curl --retry 2 -fsSL "$url" -o "$staging"; then
            mv "$staging" "$target"
        else
            unlink "$staging"
            exit 1
        fi
    fi
}

fetch "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$tokenizer_revision/tokenizer.json" "$model_dir/tokenizer.json"
fetch "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/$gguf_revision/$asset" "$model_dir/$asset"
printf '%s\n' "$model_dir/$asset"
