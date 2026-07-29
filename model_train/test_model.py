"""Architecture-only sanity test; does not require VoxCeleb2 audio."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "3"

import torch
from torch import nn

from model import SpeakerVerificationModel


def count_parameters(module):
    return sum(parameter.numel() for parameter in module.parameters())


def assert_finite(tensor, name):
    if not torch.isfinite(tensor).all():
        raise AssertionError(f"{name} contains NaN or Inf.")


def main():
    # CPU fallback makes this test usable on hosts where GPU 3 is not visible.
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("CUDA unavailable; running architecture sanity test on CPU.")
    torch.manual_seed(7)
    model = SpeakerVerificationModel(num_classes=100).to(device)
    print(f"Backbone parameters: {count_parameters(model.backbone):,}")
    print(f"Full model parameters: {count_parameters(model):,}")

    inputs = torch.randn(8, 80, 200, device=device)
    labels = torch.randint(0, 100, (8,), device=device)
    embeddings, logits = model(inputs, labels)
    if logits.shape != (8, 100):
        raise AssertionError(f"Expected logits [8, 100], got {tuple(logits.shape)}.")
    assert_finite(embeddings, "embeddings")
    assert_finite(logits, "logits")

    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert_finite(parameter.grad, f"gradient for {name}")

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    parameter = next(model.parameters())
    before = parameter.detach().clone()
    optimizer.step()
    if torch.equal(before, parameter.detach()):
        raise AssertionError("Optimizer step did not change the checked parameter.")
    print(f"PASS: logits={tuple(logits.shape)}, loss={loss.item():.4f}, finite gradients, optimizer updated weights.")


if __name__ == "__main__":
    main()
