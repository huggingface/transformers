# Dynamic Head

[Dynamic Head](https://huggingface.co/papers/2106.08322) refines a feature pyramid with spatial, scale and task attention. The spatial branches use modulated deformable convolution on adjacent resolutions. A shared scale gate weights the responses before a dynamic activation adapts each channel.

This implementation supports inference with the [MMDetection ATSS ResNet-50 reproduction](https://github.com/open-mmlab/mmdetection/tree/main/configs/dyhead) of [Microsoft Dynamic Head](https://github.com/microsoft/DynamicHead). It needs a matching PyTorch and torchvision installation with compiled deformable convolution and NMS operators. It does not implement detector training, Faster R-CNN or RetinaNet.

## Convert the checkpoint

Download the [ATSS reproduction checkpoint](https://download.openmmlab.com/mmdetection/v2.0/dyhead/atss_r50_fpn_dyhead_for_reproduction_1x_coco/atss_r50_fpn_dyhead_for_reproduction_4x4_1x_coco_20220107_213939-162888e6.pth) as `atss.pth`. Its SHA-256 is `162888e6ffab8d9681d1ee48eae7efd892bd1c486ed24a1e5786e01ae6ddbb92`. In a source installation run the converter from the repository root.

```bash
python src/transformers/models/dyhead/convert_dyhead.py atss.pth ./dyhead-atss
```

## Detect objects

Pass an RGB image at its original resolution. The processor converts to BGR, subtracts the Caffe means and pads to a multiple of 128. Use the original height and width to clip boxes after decoding.

```python
import torch
from PIL import Image
from transformers import DyHeadForObjectDetection, DyHeadImageProcessor

processor = DyHeadImageProcessor.from_pretrained("./dyhead-atss")
model = DyHeadForObjectDetection.from_pretrained("./dyhead-atss", use_kernels=False).eval()
image = Image.open("tests/fixtures/tests_samples/COCO/000000039769.png").convert("RGB")
with torch.no_grad():
    outputs = model(**processor(image, return_tensors="pt"))
detections = processor.post_process_object_detection(outputs, threshold=0.3, target_sizes=[image.size[::-1]])
print(detections[0]["labels"])  # two cats (15) and a remote (65)
```

Class indices use the contiguous COCO ordering. Scores multiply the sigmoid class probability by the sigmoid centerness. The postprocessor filters by score, clips boxes and applies class-wise non-maximum suppression.

## DyHeadConfig

[[autodoc]] DyHeadConfig

## DyHeadImageProcessor

[[autodoc]] DyHeadImageProcessor
    - post_process_object_detection

## DyHeadModel

[[autodoc]] DyHeadModel
    - forward

## DyHeadForObjectDetection

[[autodoc]] DyHeadForObjectDetection
    - forward
