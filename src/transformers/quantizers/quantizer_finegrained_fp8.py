from typing import TYPE_CHECKING

from ..utils import is_accelerate_available, is_torch_available, is_torch_xpu_available, logging
from .base import HfQuantizer
from .quantizers_utils import get_module_from_name


if is_torch_available():
    import torch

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
            if self.pre_quantized or tensor_name == "bias":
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
        from ..integrations.finegrained_fp8 import replace_with_fp8_embedding, replace_with_fp8_linear

        self._normalize_modules_to_not_convert(model)
        self.modules_to_not_convert = self.get_modules_to_not_convert(
            model, self.quantization_config.modules_to_not_convert, model._keep_in_fp32_modules
        )

        modules_to_convert = self.quantization_config.modules_to_convert
        if self.pre_quantized and modules_to_convert:
            replace_with_fp8_embedding(model, modules_to_convert, self.modules_to_not_convert)

        model = replace_with_fp8_linear(
            model,
            modules_to_not_convert=self.modules_to_not_convert,
            quantization_config=self.quantization_config,
            pre_quantized=self.pre_quantized,
        )

        if self.quantization_config.experts_only:
            from torch import nn

            from ..integrations.finegrained_fp8 import FP8Linear

            # The saved config adds every linear layer left out of FP8 to the layers the checkpoint stores unquantized,
            # so that loaders that don't read `experts_only` (e.g. vLLM) don't take their weights for FP8 ones
            not_converted = [
                name
                for name, module in model.named_modules()
                if isinstance(module, nn.Linear) and not isinstance(module, FP8Linear)
            ]
            skip = self.quantization_config.modules_to_not_convert or []
            self.quantization_config.modules_to_not_convert = skip + [
                name for name in not_converted if name not in skip
            ]

    def _process_model_after_weight_loading(self, model, **kwargs):
        # Single-process multi-device is unsafe for DeepGEMM (its kernels are bound to one CUDA
        # context); route those models through Triton/grouped_mm instead.
        from ..integrations.finegrained_fp8 import _disable_deepgemm_on_multi_device, _get_ue8m0_dtype

        _disable_deepgemm_on_multi_device(model)
        if not self.pre_quantized and getattr(model, "_weight_conversions", None):
            # Scales generated on load didn't match any checkpoint keys. Save them with the same
            # split into individual experts as the weights that produced them.
            model._weight_conversions = super().update_weight_conversions(model._weight_conversions, model)
        # MXFP8 checkpoints (e.g. Inkling2) save their ue8m0 scales as bytes
        if self.pre_quantized and self.quantization_config.scale_fmt == "ue8m0":
            for module in model.modules():
                for name, param in module.named_parameters(recurse=False):
                    if name.endswith("scale_inv") and param.dtype == torch.uint8:
                        scales = torch.nn.Parameter(param.data.view(_get_ue8m0_dtype()), requires_grad=False)
                        setattr(module, name, scales)
        return model

    def update_parallel_plan(self, model, plan):
        from ..distributed.parallel_utils import _get_parameter_plan, replace_layer_number_by_wildcard

        super().update_parallel_plan(model, plan)
        # Per-tensor scales (`activation_scale`, `weight_scale_inv` without blocks) are scalars, not sharded
        scalars = {replace_layer_number_by_wildcard(n) for n, p in model.named_parameters() if p.ndim == 0}
        plan.update({name: "replicate" for name in scalars if _get_parameter_plan(name, plan) is not None})

    def is_serializable(self):
        return True

    @property
    def is_trainable(self) -> bool:
        return True

    @property
    def is_compileable(self) -> bool:
        return True

    def get_new_dtype(
        self, converter, param, dtype: "torch.dtype | None", source_key: str | None = None
    ) -> "torch.dtype | None":
        """
        Cast unquantized weights to the target dtype even when their converter includes dequantization, while preserving
        quantized weights and scales.
        """
        if source_key is not None and source_key.endswith(".weight"):
            is_unquantized = (
                param.get_dtype() in ("F16", "BF16", "F32", "F64")
                if hasattr(param, "get_dtype")
                else param.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            )
            if is_unquantized:
                return dtype

        return super().get_new_dtype(converter, param, dtype, source_key)

    def get_quantize_ops(self):
        from ..integrations.finegrained_fp8 import Fp8Quantize

        return Fp8Quantize(self)

    serialized_names = {"weight": ["weight", "weight_scale_inv", "activation_scale"]}

    def get_load_operations(self):
        from ..integrations.finegrained_fp8 import Fp8Dequantize

        return {"dequantize": Fp8Dequantize}

    def get_weight_conversions(self):
        if not (self.pre_quantized and self.quantization_config.experts_only):
            return super().get_weight_conversions()

        from ..core_model_loading import WeightConverter
        from ..integrations.finegrained_fp8 import Fp8Dequantize

        # The linear layers outside the experts are plain `nn.Linear`: their weights are dequantized as they load
        return [WeightConverter(names, param, [Fp8Dequantize(self)]) for param, names in self.serialized_names.items()]

    def update_weight_conversions(self, weight_conversions, model):
        from ..core_model_loading import WeightRenaming

        # Some FP8 checkpoints ship per-block scales under `.scale` (e.g. DeepSeek-V4-Flash) or `.qscale_weight`
        # (e.g. Mistral Large 4)
        scale_renames = [
            WeightRenaming(source_patterns=r"^(.+)\.scale", target_patterns=r"\1.weight_scale_inv"),
            WeightRenaming(source_patterns=r"\.qscale_weight", target_patterns=".weight_scale_inv"),
        ]
        # Inkling2 has params ending with `.scale` which should not be renamed (e.g. `q_norm.scale`)
        if model.config.model_type.startswith("inkling2"):
            scale_renames = scale_renames[1:]
        return scale_renames + super().update_weight_conversions(weight_conversions, model)
