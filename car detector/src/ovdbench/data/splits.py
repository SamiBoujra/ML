"""Standard open-vocabulary class splits.

OV-COCO (Bansal et al., ECCV 2018; adopted by Zareian et al., OVR-CNN, CVPR 2021 and
all later OVD work): 48 base + 17 novel classes. The remaining 15 COCO classes are
excluded from the split because they had no WordNet synset in the original work.

IMPORTANT: for detectors pretrained on Objects365 / GoldG / web data (Grounding DINO,
OWLv2, YOLO-World), "novel" here is only a REPORTING split — these models have seen
boxes of these classes during pretraining. Only models trained under the OV-COCO
protocol make "novel" mean "never box-supervised".
"""

OV_COCO_NOVEL = [
    "airplane", "bus", "cat", "dog", "cow", "elephant", "umbrella", "tie", "snowboard",
    "skateboard", "cup", "knife", "cake", "couch", "keyboard", "sink", "scissors",
]

OV_COCO_BASE = [
    "person", "bicycle", "car", "motorcycle", "train", "truck", "boat", "bench", "bird",
    "horse", "sheep", "bear", "zebra", "giraffe", "backpack", "handbag", "suitcase",
    "frisbee", "skis", "kite", "surfboard", "bottle", "fork", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "pizza", "donut", "chair", "bed",
    "toilet", "tv", "laptop", "mouse", "remote", "microwave", "oven", "toaster",
    "refrigerator", "book", "clock", "vase", "toothbrush",
]
