# Translating the Transformers documentation

The Transformers docs are machine-translated from English. You don't need to translate pages by hand, and translation PRs are no longer accepted.

[doc-builder](https://github.com/huggingface/doc-builder) translates the built English docs once a day and publishes them at `https://huggingface.co/docs/transformers/<language>/`. A changed English page is translated again on the next run. Code examples are copied from English unchanged.

Thank you to everyone who translated the docs by hand. Those translations are still online in the docs of earlier releases.

## Fixing a translated page

- Wrong code or content: fix the English page under `docs/source/en/`. The fix reaches every language on the next run.
- Poor translation: open an issue in [doc-builder](https://github.com/huggingface/doc-builder/issues) with the page URL, the language, and what reads wrong.
