#!/usr/bin/env bash
# Creates the container repositories on cr.hf.co that `.github/workflows/mirror-docker-images-to-hf.yml`
# copies the Docker Hub images to. Run it once, by hand, before the first mirror run (a push to a missing
# repository fails with `NAME_UNKNOWN`). Re-running it is harmless (`--exist-ok`).
#
# Needs: Container Repos enabled in the org's settings, a Hugging Face token with write access to the org
# (`hf auth login` or `HF_TOKEN`), and Docker on Linux or macOS (`hf containers` does not run on Windows).
#
#   HF_CR_NAMESPACE=hf-internal-testing bash utils/create_hf_container_repos.sh
#
# Keep the names in sync with the matrix of the mirror workflow.
set -euo pipefail

NS="${HF_CR_NAMESPACE:-hf-internal-testing}"

hf extensions install hf-containers

for name in \
  transformers-all-latest-gpu \
  transformers-pytorch-deepspeed-latest-gpu \
  transformers-doc-builder \
  transformers-pytorch-amd-gpu \
  transformers-pytorch-amd-gpu-gfx1151 \
  transformers-pytorch-amd-gpu-gfx1201 \
  transformers-pytorch-deepspeed-amd-gpu \
  transformers-quantization-latest-gpu \
  transformers-pytorch-xpu \
  transformers-intel-cpu \
  transformers-pytorch-tpu \
  transformers-all-latest-torch-nightly-gpu \
  transformers-quality \
  transformers-consistency \
  transformers-custom-tokenizers \
  transformers-torch-light \
  transformers-exotic-models
do
  src="$name"
  # The XPU image is `huggingface/xpu_ci` on Docker Hub.
  [ "$name" = "transformers-pytorch-xpu" ] && src="xpu_ci"
  hf containers create "$NS/$name" --exist-ok \
    --description "Mirror of docker.io/huggingface/$src, built nightly by the huggingface/transformers CI"
done
