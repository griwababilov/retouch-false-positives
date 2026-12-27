import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
UNIVFD_PATH = ROOT / "third_party/UniversalFakeDetect"

sys.path.insert(0, str(UNIVFD_PATH))

from models import get_model

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_univfd(device: torch.device) -> torch.nn.Module:
    weights_path = UNIVFD_PATH / "pretrained_weights/fc_weights.pth"

    model = get_model("CLIP:ViT-L/14")
    state_dict = torch.load(weights_path, map_location="cpu")
    model.fc.load_state_dict(state_dict)

    model.eval()
    model = model.to(device)

    return model


def preprocess_image(image: Image.Image) -> torch.Tensor:
    image = image.convert("RGB")

    transofrm = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )

    return transofrm(image)


def predict_univfd(
    model: torch.nn.Module,
    image: Image.Image,
) -> tuple[float, float]:

    device = next(model.parameters()).device

    tensor = preprocess_image(image)
    tensor = tensor.unsqueeze(0)
    tensor = tensor.to(device)

    with torch.inference_mode():
        logit = model(tensor)
        score = torch.sigmoid(logit)

        return logit.item(), score.item()


if __name__ == "__main__":
    device = torch.device("cuda")
    model = load_univfd(device)

    image_path = next(
        (ROOT / "data/fivek_pilot/processed/development").rglob("neutral.png")
    )

    with Image.open(image_path) as image:
        logit, score = predict_univfd(model, image)

    print(f"Image: {image_path.parent.name}")
    print(f"Logit: {logit:.6f}")
    print(f"Fake score: {score:.6f}")
