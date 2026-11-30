# GPT-2, step by step

An interactive page that follows a sentence through the first part of GPT-2 (small): tokenization (pre-tokenization regex, byte-pair-encoding merges, token IDs and `vocab.json`), an interlude on how the tokenizer itself is trained (BPE training round by round on an editable text, why `merges.txt` is the output, GPT-2's rules cut at N), token embeddings with an interlude on how the embedding matrix is created and trained (random initialization vs. GPT-2's trained rows, the next-token training signal and weight tying, and a tiny tied-embedding model trained live in the browser), positional encoding (with a note on RoPE and a PCA view of token vs. token + position), the first self-attention layer (LayerNorm, Q/K/V, multi-head split, scores, scaling, causal mask, softmax, weighted values, output projection, residual), the first MLP (LayerNorm 2, the 768 → 3,072 expansion, GELU with the token's neurons, projection and residual), the block as a whole (pre-LN vs. post-LN), the residual stream through all 12 blocks, the attention maps of all 144 heads with induction-head detection, a logit lens, and the output: tied unembedding, logits, temperature and sampling that appends the token and reruns the page.

It started as a zoom into the part of [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) that the original page covers only briefly, and now follows the sentence all the way to the next token.

**Live:** https://d2718281828nis.github.io/ML-Transformers/ · in Russian: https://d2718281828nis.github.io/ML-Transformers/ru/

The same site also hosts a second, independent page in [`autoencoders/`](autoencoders/): the **Autoencoder Explainer**
(https://d2718281828nis.github.io/ML-Transformers/autoencoders/). It covers autoencoders, VAEs and their use in time-series forecasting. See its own README.

## How it works

- **Real tokenizer.** `js/tokenizer.js` is a port of `src/transformers/models/gpt2/tokenization_gpt2.py` that also records every BPE merge step. `assets/gpt2/vocab.json` and `merges.txt` come from [`openai-community/gpt2`](https://huggingface.co/openai-community/gpt2) (MIT).
- **Real weights, fetched in pieces.** `js/weights.js` reads the safetensors header of `model.safetensors` (548 MB) on the Hugging Face Hub. It then downloads only what the page needs with HTTP Range requests: one 3 KB embedding row per token, the first 128 position rows and the layer-0 attention weights (about 10 MB), then the layer-0 MLP (about 19 MB). Sections 6 and 7 need the rest of the model: blocks 2–12, `ln_f` and the whole 50,257 × 768 embedding matrix for the output, about 466 MB more. That download only starts when the reader presses the button. Everything is kept in the browser's Cache Storage for later visits. The model revision is pinned.
- **Two languages.** `index.html` (English) and `ru/index.html` (Russian) hold the page text. Everything the scripts generate (labels, tooltips, messages) comes from `js/i18n.js`, which picks the language from `<html lang>`. A `?text=` URL parameter sets the starting sentence, and the EN/RU switch keeps it.
- **Plain math, no framework.** `js/model.js` computes the embeddings and block 1 (attention and MLP) and keeps every intermediate result for the visualizations. It also has a lean `blockForward` for the 12-layer stack and the output head (`finalNorm`, `logits`). The stack runs one block per tick so the page stays responsive, and the logit lens is computed only for the selected token. `js/viz.js` holds the drawing helpers, `js/app.js` renders each section, `js/training.js` runs the tokenizer-training interlude, and `js/embedding.js` with `js/mini-lm.js` (a gradient-checked toy model trained with Adam) runs the embedding interlude. There is no build step. Formulas use KaTeX from a CDN.

## Run locally

```bash
cd explainer
python3 -m http.server 8000   # then open http://localhost:8000
```

The page has to be served over HTTP (ES modules and `fetch` don't work from `file://`). It needs network access to `huggingface.co` for the weights. Tokenization works without it.

## Verify against `transformers`

```bash
python explainer/tools/verify.py          # needs torch, requests, regex and Node >= 22
python explainer/tools/verify.py --full   # also all 12 blocks and the logits (downloads the checkpoint twice)
```

This runs the page's JavaScript in Node and compares token IDs, input embeddings, all 12 attention maps, the attention output, the layer-0 MLP output and the block-1 output with `GPT2Model` from this repository's `src/transformers`. Attention weights agree to within 1e-6, block outputs to within 2e-5. `--full` compares the hidden state after every block and the next-token logits with `GPT2LMHeadModel`.

## Deploy

`.github/workflows/pages.yml` publishes this folder to GitHub Pages on every push to `main` that touches `explainer/`. One-time setup: **Settings → Pages → Source: GitHub Actions**.
