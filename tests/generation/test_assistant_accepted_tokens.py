import copy

import pytest
import torch

from transformers import LlamaConfig, LlamaForCausalLM


@pytest.mark.parametrize("do_sample", [False, True])
@pytest.mark.parametrize("return_dict_in_generate", [False, True])
def test_accepted_tokens_per_round(do_sample, return_dict_in_generate):
    torch.manual_seed(1337)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=None,
        pad_token_id=0,
    )
    target = LlamaForCausalLM(config).eval()
    assistant = copy.deepcopy(target).eval()
    assistant.generation_config.num_assistant_tokens = 4
    assistant.generation_config.num_assistant_tokens_schedule = "constant"
    assistant.generation_config.assistant_confidence_threshold = 0.0

    prompt = torch.tensor([[1, 11, 12, 13, 14, 15, 16, 17]])
    kwargs = {
        "assistant_model": assistant,
        "max_new_tokens": 8,
        "do_sample": do_sample,
        "return_dict_in_generate": return_dict_in_generate,
    }

    with torch.inference_mode():
        torch.manual_seed(101)
        baseline = target.generate(prompt, **kwargs)
        torch.manual_seed(101)
        result = target.generate(prompt, output_accepted_tokens_per_round=True, **kwargs)

    result, counts = result
    assert type(result) is type(baseline)

    if return_dict_in_generate:
        assert "accepted_tokens_per_round" not in baseline
        assert "accepted_tokens_per_round" not in result
        assert torch.equal(baseline.sequences, result.sequences)
    else:
        assert isinstance(result, torch.Tensor)
        assert torch.equal(baseline, result)
    assert counts
    assert all(type(n) is int and 0 <= n <= 4 for n in counts)
    assert sum(counts) <= 8

    if not do_sample:
        sequences = result.sequences if return_dict_in_generate else result
        eos = int(sequences[0, prompt.shape[1]])
        with torch.inference_mode():
            stopped, stopped_counts = target.generate(
                prompt,
                assistant_model=assistant,
                eos_token_id=eos,
                max_new_tokens=8,
                return_dict_in_generate=return_dict_in_generate,
                output_accepted_tokens_per_round=True,
            )
        stopped_sequences = stopped.sequences if return_dict_in_generate else stopped
        assert stopped_sequences.shape[1] == prompt.shape[1] + 1
        assert stopped_counts == [1]

        # The flag must not change ordinary, non-assisted generation.
        with torch.inference_mode():
            ordinary = target.generate(
                prompt,
                max_new_tokens=2,
                return_dict_in_generate=return_dict_in_generate,
                output_accepted_tokens_per_round=True,
            )

        assert type(ordinary) is type(baseline)
