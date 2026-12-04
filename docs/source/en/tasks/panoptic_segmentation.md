<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# Panoptic segmentation

A panoptic prediction assigns each pixel a category and a segment ID. Two people in the same image get separate IDs, while all pixels of a stuff category such as sky belong to one segment. This guide fine-tunes [Mask2Former](../model_doc/mask2former) on COCO panoptic annotations and measures panoptic quality (PQ) at the original image resolution.

Install the training dependencies and the official [COCO panoptic evaluator](https://github.com/cocodataset/panopticapi).

```bash
pip install transformers accelerate torch torchvision scipy pillow
pip install git+https://github.com/cocodataset/panopticapi.git
```

## Read COCO panoptic annotations

Download the [COCO 2017 train and validation images and panoptic annotations](https://cocodataset.org/#download). With the archives extracted under `coco/`, the images are in `train2017/` and `val2017/`. The `annotations/` directory contains `panoptic_train2017.json`, `panoptic_val2017.json` and their matching directories of RGB PNGs.

The PNG encodes **segment IDs** in its three color channels. Each image's `segments_info` maps those IDs to COCO categories. The checkpoint's classification head uses contiguous labels, so map categories by name when preparing targets and reverse that mapping when exporting predictions.

```py
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from panopticapi.utils import IdGenerator, id2rgb, rgb2id
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation, Trainer, TrainingArguments

root = Path("coco")
checkpoint = "facebook/mask2former-swin-tiny-coco-panoptic"
processor = AutoImageProcessor.from_pretrained(checkpoint, ignore_index=0, do_reduce_labels=False)
model = Mask2FormerForUniversalSegmentation.from_pretrained(checkpoint)


def read_split(split):
    annotation_file = root / "annotations" / f"panoptic_{split}.json"
    data = json.loads(annotation_file.read_text())
    image_files = {image["id"]: root / split / image["file_name"] for image in data["images"]}
    records = [
        {
            "image": image_files[ann["image_id"]],
            "mask": annotation_file.with_suffix("") / ann["file_name"],
            "annotation": ann,
        }
        for ann in data["annotations"]
    ]
    return records, data["categories"]


train, categories = read_split("train2017")
validation, _ = read_split("val2017")
category_to_label = {cat["id"]: model.config.label2id[cat["name"]] for cat in categories}
label_to_category = {label: category for category, label in category_to_label.items()}
```

## Fine-tune Mask2Former

Keep one binary target mask per segment, including when two objects share a class. The collator below sends the processor each segment map together with its category mapping. COCO uses segment ID zero for void pixels. Assign crowd regions to zero as well so the processor leaves them out of the target masks. Category label zero is still a valid class.

```py
def collate(examples):
    images, masks, mappings = [], [], []
    for example in examples:
        with Image.open(example["image"]) as image:
            images.append(image.convert("RGB"))
        with Image.open(example["mask"]) as mask:
            ids = rgb2id(np.asarray(mask.convert("RGB")))
        mapping = {}
        for segment in example["annotation"]["segments_info"]:
            if segment["iscrowd"]:
                ids[ids == segment["id"]] = 0
            else:
                mapping[segment["id"]] = category_to_label[segment["category_id"]]
        masks.append(ids)
        mappings.append(mapping)
    return processor(
        images=images, segmentation_maps=masks, instance_id_to_semantic_id=mappings, return_tensors="pt"
    )


trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="mask2former-coco",
        learning_rate=1e-5,
        per_device_train_batch_size=2,
        num_train_epochs=1,
        remove_unused_columns=False,
    ),
    train_dataset=train,
    data_collator=collate,
)
trainer.train()
```

`remove_unused_columns=False` keeps the image paths and annotations available to the collator. Its output contains `pixel_values`, `pixel_mask` and two variable-length lists, `mask_labels` and `class_labels`. The number of masks in an image can differ from its neighbors in the batch.

## Predict and evaluate panoptic quality

Run inference on each validation image and resize the prediction to its original `(height, width)`. For the official evaluator, write an RGB segment-ID PNG and one JSON entry per image. The COCO ID generator gives every thing instance a fresh ID and assigns a common ID to all regions of the same stuff category, so fusion is handled when writing the PNG.

```py
from panopticapi.evaluation import pq_compute

output = Path("panoptic_predictions")
output.mkdir(exist_ok=True)
categories_by_id = {cat["id"]: cat for cat in categories}
predictions = []
model.eval()

with torch.inference_mode():
    for record in validation:
        with Image.open(record["image"]) as source:
            image = source.convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(model.device)
        result = processor.post_process_panoptic_segmentation(
            model(**inputs), target_sizes=[(image.height, image.width)], label_ids_to_fuse=set()
        )[0]
        regions = result["segmentation"].cpu().numpy()
        coco_ids = np.zeros(regions.shape, dtype=np.int32)
        generator = IdGenerator(categories_by_id)
        segments = {}
        for segment in result["segments_info"]:
            category = label_to_category[segment["label_id"]]
            segment_id = generator.get_id(category)
            coco_ids[regions == segment["id"]] = segment_id
            segments[segment_id] = {"id": segment_id, "category_id": category}

        annotation = record["annotation"]
        filename = annotation["file_name"]
        Image.fromarray(id2rgb(coco_ids)).save(output / filename)
        predictions.append({
            "image_id": annotation["image_id"], "file_name": filename, "segments_info": list(segments.values())
        })

prediction_file = output / "predictions.json"
prediction_file.write_text(json.dumps({"annotations": predictions}))
scores = pq_compute(
    str(root / "annotations/panoptic_val2017.json"), str(prediction_file),
    gt_folder=str(root / "annotations/panoptic_val2017"), pred_folder=str(output),
)
```

PQ combines segmentation quality (the overlap of matched segments) and recognition quality (how many segments were matched). The evaluator matches predictions and targets of the same category with IoU greater than 0.5 and handles void and crowd regions. It reports separate scores for things, stuff, and all categories.
