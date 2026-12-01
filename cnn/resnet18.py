import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from cnn.models import get_model


def get_standard_resnet18(pretrained=False, num_classes=2):
    return get_model("resnet18", num_classes=num_classes, pretrained=pretrained)
