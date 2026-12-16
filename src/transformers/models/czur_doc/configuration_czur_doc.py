from ...configuration_utils import PreTrainedConfig


class CZURDocConfig(PreTrainedConfig):
    """Network settings for the CZUR corner detector and geometry branch."""

    model_type = "czur_doc"

    def __init__(self, crop_config=None, uv_config=None, blur_uv=True, **kwargs):
        super().__init__(**kwargs)
        self.crop_config = crop_config
        self.uv_config = uv_config or {}
        self.blur_uv = blur_uv


__all__ = ["CZURDocConfig"]
