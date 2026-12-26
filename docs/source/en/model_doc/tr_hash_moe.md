# TR-HASH MoE

TR-HASH MoE is a decoder-only language model with deterministic routing. Each layer
uses the input token ID and a persisted routing table to select its experts. The
released 200M checkpoint uses grouped-query attention, a shared SwiGLU expert,
and two routed experts per token.

Load the released checkpoint with:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "AETHORIA-AI/TR-HASH-MoE-200M-160B-SFT"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, trust_remote_code=False)

inputs = tokenizer("Hello", return_tensors="pt")
tokens = model.generate(**inputs, max_new_tokens=16, do_sample=False)
```

The [model card](https://huggingface.co/AETHORIA-AI/TR-HASH-MoE-200M-160B-SFT)
describes the checkpoint's CC BY-NC 4.0 license and evaluation results.

## TRHashMoeConfig

[[autodoc]] TRHashMoeConfig

## TRHashMoeForCausalLM

[[autodoc]] TRHashMoeForCausalLM
    - forward
