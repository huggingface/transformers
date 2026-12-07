Regarding forward pass: 
- if you inherit from a base, you should not have to mention the full forward should you? 
- how to efficiently get typing ? 
- "ocr_causal_lm" not really needed in the json
- file is something I don't want by default. Only added if its not from modeling
- per-layer like sliding or dense, how to represent this?

Comes down to the contract that the models are following.

Canonical blocks need to be dynamically extracted? No because an update would break ? Then checked-against for semver like checks?


Not super sure how I feel about the moe_mlp.shared_expert standard. Naming is a bit weird. It's just a MLP... The blocks are MLP blocks.


What about even user contracts? 
How to enforce KV cache being outside? 

Load user module is completely unused....
Today we just properly return the files the users wanted? 

Idea is to read the `user_block.py` if hub validated it's safety we could can just check the code hash against the hub's validated hash that uses our own compilator. 

Anyways, the idea is how can we write a Json file that is as simple as possible, and expresses as best as possible new models, with minimal user-code, forcing our standards of writing LLMs but also any other models? 

What happens once we merged their block ? -> is it BC because `model_type` is merged?

Now, how are we gonna adress DEEPSEEK and moe dense / mlp.

```json
  "msa": {
    "causal_lm": {
      "base": "DeepseekV2ForCausalLM",
      "class": "DeepseekV3ForCausalLM",
      "model": {
        "base": "DeepseekV2Model",
        "class": "DeepseekV2Model",
        "layers": {
          "base": "LlamaDecoderLayer",
          "class": "DeepseekV3DecoderLayer",
          "self_attn": {"base": "nn.Module", "class": "Deepseekv3Attention"},
          // mlp_layer_type from the config defines which one is used.
          "mlp": {
            "dense" : {base": "nn.Module", "class": "DeepseekV3Moe"}, 
            "sparse": {
                "base": "DeepseekV3MoE",
                "class": "ErgoMoE",
                "shared_expert": {"base": "nn.Module", "class": "ErgoSharedExpert"},
                "gate":          {"base": "nn.Module", "class": "ErgoTopkRouter"},
                "experts":       {"base": "nn.Module", "class": "ErgoExperts"},
                "expert_norm":   {"base": "nn.Module", "class": "ErgoExpertNorm", "forward": ["hidden_states", "expert_ids"]}
            },
          }
          "attention_residual_gate":   {"base": "nn.Module", "class": "ErgoResidualGate", "forward": ["hidden_states", "residual"]},
          "feedforward_residual_gate": {"base": "nn.Module", "class": "ErgoResidualGate", "forward": ["hidden_states", "residual"]}
        }
      },
      "lm_head": {"base": "nn.Linear", "class": "ErgoLinearWithFP32Output"}
    }
  }
```

# Comments from Lysandre to adress 
- The format can’t describe several real blocks. Moondream’s text decoder and vision projection are functions over ModuleDict weights. DeepSeek chooses dense or MoE layers by index and config. I mapped the containers and representative indices, since the format has no function binding or repeated-layer rule.

- Inline signatures lose information. forward is deprecated in 1.1 and can’t preserve defaults, optionality, or structured output shapes. The loader’s probe uses fixed inputs instead of reading the manifest signatures. Block parser · Probe

- The static scan flags ordinary model code. It rejected repo-relative imports, torch.stack, and the chat role literal “system”. It also flagged load hooks and serialization calls in the downloaded code. Static checker


# Other 
@use_kernel_forward_from_hub("flash_attention")
@implements_block("attention")
@block("attention") 

#    FlashLlamaAttention → LlamaAttention → nn.Module ✓
#    PASS.on 
voudrait pas arrêter le check sur LlamaAttention qui est un known block?

#  Phase 3 — Signature check:
#    forward(hidden_states, position_embeddings, attention_mask, cache, **kwargs)
#    vs BlockContract("attention"):
#      hidden_states ✓  position_embeddings ✓  attention_mask ✓  cache ✓  **kwargs ✓
#    return annotation: tuple[torch.Tensor, torch.Tensor] ✓

PASS.là tu check que le forward de ton nouveau bloc est bien compatible avec le contrat de l’attention?

[11:12 PM] nit mais dans la vérif on créé le module puis on move sur meta, on pourrait juste instancier sur meta pour gagner du temps/mémoire/jamais instancier de weights non?

Parser <-> Loader:  par exemple le loader lit le JSON sans utiliser le block tree qui a été parsed, et traite par exemple msa.hash comme de la metadata alors que le parser le lit comme un bloc
