#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p Models

revision=a548e04ef2ffb355a34a5c2d9546c1a5b9cf5bf6
url="https://huggingface.co/sakusaku3939/Ref-YOLO-World/resolve/$revision"
detector=ref_yolo_world_x_multidataset_fp16.mlpackage
encoder=ref_yolo_world_x_multidataset_text_encoder_fp16.mlpackage

download() {
  local file="$1" digest="$2" source="${3:-$url/$1}" target="Models/$1"
  if [[ -f "$target" ]] && printf '%s  %s\n' "$digest" "$target" | shasum -a 256 -c --status; then
    return
  fi
  mkdir -p "$(dirname "$target")"
  curl --fail --location --silent --show-error --retry 3 --connect-timeout 20 \
    --max-time 240 --output "$target.part" "$source"
  printf '%s  %s\n' "$digest" "$target.part" | shasum -a 256 -c
  mv "$target.part" "$target"
}

download "$detector/Manifest.json" 41c3fec1e3b44ba25be23fa26bc08df9077a7602a6b9e72347c1e2c6b5a5b66b
download "$detector/Data/com.apple.CoreML/model.mlmodel" a375a44444f8d2effdb92a5f8f1cb89cc2e5545c782ea8e7fbfc1a00d7aee3e0
download "$detector/Data/com.apple.CoreML/weights/weight.bin" 3fbf60568581d0d89b91154c239295588a20ecd64efaaa8765824c56bfcb89e3
download "$encoder/Manifest.json" 5630553c589ccf2b965fec74f1a3ba3f9dfe10167a0646b1238b22598cfee40a
download "$encoder/Data/com.apple.CoreML/model.mlmodel" 024062880c331af1772992966fe69c3e40e6c00418e40efe654a8ca326ee565d
download "$encoder/Data/com.apple.CoreML/weights/weight.bin" 90802acb6449906fe837638dd83f962876827c444b55fffdeb1020a6e4054adb
download tokenizer.json b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842 \
  https://huggingface.co/openai/clip-vit-base-patch32/resolve/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268/tokenizer.json
