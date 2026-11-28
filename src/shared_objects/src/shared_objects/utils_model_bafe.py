"""
Fixed input preprocessing for TwinLiteNet / TwinLiteNet+.

Bug in utils_model.preprocessing_image_no_normalisation():
  seg_node converts the ROS image with cv_bridge to "rgb8", so the array is already RGB.
  The old function then reversed the channels ([:, :, ::-1]) and fed BGR to the model.
  TwinLiteNet+ was trained on RGB (its dataloader reads BGR with cv2.imread and flips to RGB),
  so the model saw red and blue swapped (yellow grass looked like grey asphalt, etc.).

This module keeps the exact same resize/letterbox as before, only without the channel swap.
The original utils_model.py is left untouched.
"""
import cv2
import numpy as np
import torch

from shared_objects.utils_model import letterbox

MODEL_INPUT_SIZE = 640


def preprocess_twin_rgb(image_rgb, model_type="twinplus", half=False):
    """
    image_rgb: HxWx3 uint8 RGB image (cv_bridge "rgb8")
    model_type: "twinplus" (letterboxed to 640x384) or "twin" (plain resize to 640x360)
    Returns (tensor [1, 3, H, W] in [0, 1], dw, dh) where dw/dh are the letterbox
    paddings in model pixels (one side), needed to undo the letterbox afterwards.
    """
    if model_type == "twin":
        boxed = cv2.resize(image_rgb, (640, 360), interpolation=cv2.INTER_AREA)
        dw, dh = 0.0, 0.0
    else:
        h0, w0 = image_rgb.shape[:2]
        r = MODEL_INPUT_SIZE / max(h0, w0)
        resized = cv2.resize(image_rgb, (int(w0 * r), int(h0 * r)), interpolation=cv2.INTER_AREA)
        (boxed, _), _, (dw, dh) = letterbox((resized, None), MODEL_INPUT_SIZE, auto=True, scaleup=False)

    tensor = torch.from_numpy(np.ascontiguousarray(boxed.transpose(2, 0, 1))).float() / 255.0
    if half:
        tensor = tensor.half()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return tensor.unsqueeze(0).to(device), dw, dh