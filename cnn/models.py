"""Registro modulare delle architetture CNN supportate per i benchmark IDS.

Per aggiungere una nuova architettura personalizzata basta definire una funzione
decorata con @register_model("nome_modello") che accetta (num_classes, pretrained)
e restituisce un modulo torch.nn.Module:

    @register_model("mia_cnn")
    def _build_mia_cnn(num_classes=2, pretrained=False):
        return MiaCNN(num_classes=num_classes)
"""

import torch.nn as nn
import torchvision.models as models

MODEL_REGISTRY = {}


def register_model(name: str):
    """Decoratore per registrare un costruttore CNN nel registro globale."""
    key = name.strip().lower()

    def decorator(fn):
        MODEL_REGISTRY[key] = fn
        return fn

    return decorator


def list_models():
    """Restituisce l'elenco ordinato dei nomi di modelli disponibili."""
    return list(MODEL_REGISTRY.keys())


def get_model(name: str, num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    """Istanzia un modello dal registro adattando l'ultimo layer a num_classes."""
    key = name.strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Modello '{name}' non trovato. Modelli disponibili: {list_models()}")
    return MODEL_REGISTRY[key](num_classes=num_classes, pretrained=pretrained)


@register_model("resnet18")
def _build_resnet18(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@register_model("resnet34")
def _build_resnet34(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    weights = models.ResNet34_Weights.DEFAULT if pretrained else None
    model = models.resnet34(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@register_model("mobilenet_v3_small")
def _build_mobilenet_v3_small(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


@register_model("mobilenet_v3_large")
def _build_mobilenet_v3_large(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


@register_model("shufflenet_v2_x1_0")
def _build_shufflenet_v2(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    weights = models.ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
    model = models.shufflenet_v2_x1_0(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@register_model("efficientnet_b0")
def _build_efficientnet_b0(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


class TinyIDSNet(nn.Module):
    """CNN leggera a 3 blocchi convoluzionali (~95k parametri) per scenari IoT/Edge."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.fc(x)


@register_model("tinycnn")
def _build_tinycnn(num_classes: int = 2, pretrained: bool = False) -> nn.Module:
    return TinyIDSNet(num_classes=num_classes)
