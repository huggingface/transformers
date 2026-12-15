from typing import TYPE_CHECKING

from ..utils import is_accelerate_available, is_torch_available, is_torch_xpu_available, logging
from .base import HfQuantizer
from .quantizers_utils import get_module_from_name


if is_torch_available():
    import torch
    from torch import nn

if TYPE_CHECKING:
    from ..modeling_utils import PreTrainedModel
    from ..utils.quantization_config import FineGrainedFP8Config

logger = logging.get_logger(__name__)


class FineGrainedFP8HfQuantizer(HfQuantizer):
    """
    FP8 quantization implementation supporting both standard and MoE models.
    Supports both e4m3fn formats based on platform.
    """

    requires_calibration = False
    quantization_config: "FineGrainedFP8Config"

    @property
    def quantized_element_size(self) -> float:
        return 1

    def validate_environment(self, *args, **kwargs):
        if not is_accelerate_available():
            raise ImportError("Loading an FP8 quantized model requires accelerate (`pip install accelerate`)")

        if self.quantization_config.dequantize:
            return

        if not torch.cuda.is_available() and not is_torch_xpu_available():
            if self.pre_quantized:
                logger.warning_once(
                    "Using FP8 quantized models requires a GPU or XPU, we will default to dequantizing the model to bf16 since no GPU or XPU is available"
                )
                self.quantization_config.dequantize = True
                return
            else:
                raise RuntimeError("No GPU or XPU found. A GPU or XPU is needed for FP8 quantization.")

        if torch.cuda.is_available():
            compute_capability = torch.cuda.get_device_capability()
            major, minor = compute_capability
            if (major < 8) or (major == 8 and minor < 9):
                logger.warning_once(
                    "FP8 quantized models is only supported on GPUs with compute capability >= 8.9 (e.g 4090/H100)"
                    f", actual = `{major}.{minor}`. We will default to dequantizing the model to bf16. Feel free "
                    f"to use a different quantization method like bitsandbytes or torchao"
                )
                self.quantization_config.dequantize = True
                return

        device_map = kwargs.get("device_map")
        if device_map is None:
            logger.warning_once(
                "You have loaded an FP8 model on CPU and have a CUDA or XPU device available, make sure to set "
                "your model on a GPU or XPU device in order to run your model. To remove this warning, "
                "pass device_map = 'cuda' or 'xpu'. "
            )
        elif isinstance(device_map, dict):
            if (
                not self.pre_quantized
                and len(device_map) > 1
                and ("cpu" in device_map.values() or "disk" in device_map.values())
            ):
                raise ValueError(
                    "You are attempting to load an FP8 model with a device_map that contains a cpu/disk device."
                    "This is not supported when the model is quantized on the fly. "
                    "Please use a quantized checkpoint or remove the cpu/disk device from the device_map."
                )

    def param_needs_quantization(self, model: "PreTrainedModel", param_name: str, **kwargs) -> bool:
        # `FP8GroupedLinear` is a subclass of `FP8Linear`, so the tuple covers it implicitly.
        from ..integrations.finegrained_fp8 import FP8Experts, FP8Linear

        module, tensor_name = get_module_from_name(model, param_name)
        if isinstance(module, (FP8Linear, FP8Experts)):
            if self.pre_quantized or tensor_name in ("bias", "weight_scale_inv", "activation_scale", "input_scale"):
                return False
            else:
                return True
        return False

    def _normalize_modules_to_not_convert(self, model: "PreTrainedModel"):
        """Rewrite the skip-list to the model's own module tree.
        For models that were already released, if they have a list of modules to not quantize
        we need to apply the weight renaming / weight conversion opérations to get the actual
        layer name of the model in `transformers`.
        """
        skip = self.quantization_config.modules_to_not_convert
        if not skip:
            return

        from ..conversion_mapping import get_model_conversion_mapping

        renamings = get_model_conversion_mapping(model)
        remapped = []
        for name in skip:
            # Renamings are written for weight names (`self_attn\.f_a_proj\.` for `self_attn.f_a_proj.weight`)
            renamed = name + "."
            for rename in renamings:
                renamed, _ = rename.rename_source_key(renamed)
            remapped.append(renamed.removesuffix("."))
        self.quantization_config.modules_to_not_convert = remapped

    def _process_model_before_weight_loading(
        self,
        model: "PreTrainedModel",
        **kwargs,
    ):
        self._normalize_modules_to_not_convert(model)
        self.swapped_modules = []  # filled by `quantized_module`, read once after loading
        self.modules_to_not_convert = self.get_modules_to_not_convert(
            model, self.quantization_config.modules_to_not_convert, model._keep_in_fp32_modules
        )
        self.text_config = model.config.get_text_config()

    def quantized_module(self, name, module):
        from ..integrations.finegrained_fp8 import (
            ALL_FP8_EXPERTS_FUNCTIONS,
            FP8Embedding,
            FP8Experts,
            FP8GroupedLinear,
            FP8Linear,
        )
        from ..integrations.moe import use_experts_implementation

        config = self.quantization_config
        if config.dequantize:
            return None

        kwargs = {
            "block_size": config.weight_block_size,
            "activation_scheme": config.activation_scheme,
            "scale_fmt": config.scale_fmt,
        }

        modules_to_convert = config.modules_to_convert if self.pre_quantized else None
        if modules_to_convert and type(module) is nn.Embedding and name.endswith(tuple(modules_to_convert)):
            new_module = FP8Embedding(module.num_embeddings, module.embedding_dim, module.padding_idx)
        elif name.endswith(".experts"):
            has_gate, has_bias = getattr(module, "has_gate", True), getattr(module, "has_bias", False)
            experts_class = use_experts_implementation(
                experts_class=FP8Experts,
                experts_interface=ALL_FP8_EXPERTS_FUNCTIONS,
                has_bias=has_bias,
                has_gate=has_gate,
            )
            experts_config = getattr(module, "config", self.text_config)
            new_module = experts_class(
                experts_config,
                has_bias=has_bias,
                has_gate=has_gate,
                expert_dtype=config.expert_dtype,
                swiglu_limit=getattr(module, "limit", None),
                **kwargs,
            )
        elif type(module) is nn.Linear:
            new_module = FP8Linear(module.in_features, module.out_features, has_bias=module.bias is not None, **kwargs)
        elif isinstance(module, nn.Linear) and "GroupedLinear" in type(module).__name__:
            new_module = FP8GroupedLinear(
                module.in_features, module.out_features, module.n_groups, has_bias=module.bias is not None, **kwargs
            )
        else:
            return None

        new_module._hf_quantized_needs_local_tp = True  # ty: ignore[unresolved-attribute]
        self.swapped_modules = getattr(self, "swapped_modules", []) + [(name, new_module)]
        return new_module

    def _process_model_after_weight_loading(self, model: "PreTrainedModel", **kwargs):
        # A module is swapped to FP8 only when the plan says it is FP8, so a parameter still in full precision means
        # the checkpoint did not quantize it (`ignore`, a partially quantized export...), and it runs in full precision
        full_precision = [
            name
            for name, module in getattr(self, "swapped_modules", [])
            if any(p.element_size() > 1 for p in module.parameters())
        ]
        if full_precision:
            logger.warning_once(
                f"{len(full_precision)} FP8 module(s) load full-precision weights, the checkpoint did not quantize "
                f"them: they run in full precision, e.g. `{full_precision[0]}`."
            )
        return model

    def update_parallel_plan(self, model, parallel_plan):
        from ..distributed.parallel_utils import _get_parameter_plan, replace_layer_number_by_wildcard

        super().update_parallel_plan(model, parallel_plan)
        # Per-tensor scales and the experts' per-expert `activation_scale`s are replicated
        for name, param in model.named_parameters():
            name = replace_layer_number_by_wildcard(name)
            if (param.ndim == 0 or name.endswith("activation_scale")) and _get_parameter_plan(name, parallel_plan):
                parallel_plan[name] = "replicate"

    def is_serializable(self):
        return True

    @property
    def is_trainable(self) -> bool:
        return True

    @property
    def is_compileable(self) -> bool:
        return True

    def get_quantize_ops(self):
        from ..integrations.finegrained_fp8 import Fp8Quantize

        return Fp8Quantize(self.quantization_config)

    serialized_names = {
        "weight": "weight",
        "weight_scale_inv": "weight",
        "activation_scale": "weight",
        "gate_up_proj": "gate_up_proj",
        "gate_up_proj_scale_inv": "gate_up_proj",
        "gate_up_proj_activation_scale": "gate_up_proj",
        "down_proj": "down_proj",
        "down_proj_scale_inv": "down_proj",
        "down_proj_activation_scale": "down_proj",
        "w13_weight": "w13_weight",
        "w13_weight_scale": "w13_weight",
        "w2_weight": "w2_weight",
        "w2_weight_scale": "w2_weight",
    }

    def get_load_operations(self):
        from ..integrations.finegrained_fp8 import Fp8Dequantize, Fp8Deserialize

        return {"deserialize": Fp8Deserialize, "dequantize": Fp8Dequantize}

    def get_new_dtype(self, converter, param, dtype: "torch.dtype | None") -> "torch.dtype | None":
        if self.quantization_config.dequantize:
            return super().get_new_dtype(converter, param, dtype)
        param_dtype = param.get_dtype() if hasattr(param, "get_dtype") else None
        is_float = param_dtype.startswith(("F", "BF")) if param_dtype is not None else param.is_floating_point()
        if not is_float:
            return None
        # Keep unquantized >1-byte weights in full precision rather than silently downcasting to FP8
        is_fp8_tensor = param_dtype.startswith("F8_") if param_dtype is not None else param.element_size() == 1
        if dtype is not None and dtype == torch.float8_e4m3fn and not is_fp8_tensor:
            return None
        return dtype

    # Exceptions, for checkpoints that don't store our names (not a pattern for new formats): DeepSeek-V4-Flash's
    # per-block `.scale`, Mistral Large 4's `.qscale_weight`, ModelOpt's names (and FP8 embeddings').
    checkpoint_renames = {
        "scale": "weight_scale_inv",
        "qscale_weight": "weight_scale_inv",
        "weight_scale": "weight_scale_inv",
        "input_scale": "activation_scale",
    }
