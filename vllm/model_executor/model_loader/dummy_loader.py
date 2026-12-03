# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
import torch.nn as nn

from vllm.config import ModelConfig
from vllm.config.load import LoadConfig
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.base_loader import BaseModelLoader
from vllm.model_executor.model_loader.reload.layerwise import (
    _get_original_loader,
    get_layerwise_info,
)
from vllm.model_executor.model_loader.reload.meta import materialize_layer
from vllm.model_executor.model_loader.reload.types import LayerReloadingInfo
from vllm.model_executor.model_loader.reload.utils import get_layer_tensors
from vllm.model_executor.model_loader.weight_utils import (
    _DUMMY_E8M0_SCALE_BYTE,
    initialize_single_dummy_weight,
)


class DummyModelLoader(BaseModelLoader):
    """Model loader that will set model weights to random values."""

    def __init__(self, load_config: LoadConfig, *, fill_weights: bool = True):
        super().__init__(load_config)
        self.fill_weights = fill_weights
        if load_config.model_loader_extra_config:
            raise ValueError(
                f"Model loader extra config is not supported for "
                f"load format {load_config.load_format}"
            )

    def download_model(self, model_config: ModelConfig) -> None:
        pass  # Nothing to download

    def load_weights(self, model: nn.Module, model_config: ModelConfig) -> None:
        for layer in model.modules():
            info = get_layerwise_info(layer)
            if info.can_load():
                self._process_online_quant_layer(layer, info)
            else:
                # NOTE(woosuk): For accurate performance evaluation, we assign
                # random values to the weights.
                # Initialize only local tensors: state_dict() would recursively
                # initialize descendants that model.modules() also visits.
                # Exclude nonpersistent buffers, matching state_dict().
                for name, tensor in get_layer_tensors(layer).items():
                    if name in layer._non_persistent_buffers_set:
                        continue
                    if self.fill_weights:
                        initialize_single_dummy_weight(tensor, name=name)
                    else:
                        self._fill_structural_dummy_tensor(tensor, name=name)

    @staticmethod
    def _fill_structural_dummy_tensor(tensor, *, name: str) -> None:
        """Fill only lightweight tensors whose values affect post-load layout
        (e.g. MXFP8 E8M0 scales checked by decode_gemv.pack_mxfp8_weight) so
        snapshot-restore skeletons match real loads even on reused GPU memory.
        """
        if tensor.device.type == "meta":
            return
        if (dummy_val := getattr(tensor, "dummy_weight_value", None)) is not None:
            tensor.detach().fill_(dummy_val)
            return
        is_e8m0 = tensor.dtype == torch.float8_e8m0fnu or (
            tensor.dtype == torch.uint8 and "scale" in name
        )
        if is_e8m0 and tensor.device.type != "cpu":
            tensor.detach().view(torch.uint8).fill_(_DUMMY_E8M0_SCALE_BYTE)

    def _process_online_quant_layer(
        self,
        layer: nn.Module,
        info: LayerReloadingInfo,
    ) -> None:
        """Materialize, apply dummy weights, and run quantization processing."""
        materialize_layer(layer, info)

        for name, tensor in get_layer_tensors(layer).items():
            if self.fill_weights:
                initialize_single_dummy_weight(tensor, name=name)
            elif tensor.device.type != "meta":
                tensor.detach().zero_()

        for param in get_layer_tensors(layer).values():
            param.weight_loader = _get_original_loader(param)

        quant_method = getattr(layer, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            quant_method.process_weights_after_loading(layer)

        info.reset()
