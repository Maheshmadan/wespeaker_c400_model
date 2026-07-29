"""Verify student ECAPA_TDNN_GLOB matches WeSpeaker layout at channels=400."""

from __future__ import annotations

import yaml
from pathlib import Path

import torch

from model import ECAPA_TDNN, MFA_OUT_CHANNELS, SpeakerVerificationModel

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def count_parameters(module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}: {name}{f' — {detail}' if detail else ''}")
    return ok


def main() -> None:
    config = load_config()
    channels = int(config["channels"])
    embedding_dim = int(config["embedding_dim"])

    model = SpeakerVerificationModel(
        num_classes=100,
        channels=channels,
        embedding_dim=embedding_dim,
        attention_channels=config["attention_channels"],
        res2net_scale=config["res2net_scale"],
        global_context_att=config.get("global_context_att", True),
    )
    backbone = model.backbone
    backbone_params = count_parameters(backbone)
    total_params = count_parameters(model)

    checks = [
        check("channels", channels == 400, f"{channels}"),
        check("embedding_dim", embedding_dim == 192, f"{embedding_dim}"),
        check("MFA output width", backbone.mfa.out_channels == MFA_OUT_CHANNELS, f"{backbone.mfa.out_channels}"),
        check(
            "MFA input width",
            backbone.mfa.in_channels == channels * 3,
            f"{backbone.mfa.in_channels} (expected {channels * 3})",
        ),
        check("ASTP global context", backbone.pool.global_context_att is True),
        check("ASTP bottleneck", backbone.pool.linear1.in_channels == MFA_OUT_CHANNELS * 3),
        check("pool output dim", backbone.pool_out_dim == MFA_OUT_CHANNELS * 2),
        check("linear head in_features", backbone.linear.in_features == MFA_OUT_CHANNELS * 2),
        check("Res2Net scale", config["res2net_scale"] == 8),
        check("SE is Linear (not Conv1d)", isinstance(backbone.layer2.block[3].linear1, torch.nn.Linear)),
    ]

    x = torch.randn(2, 80, config["num_frames"])
    embedding = backbone(x)
    checks.append(check("forward shape", embedding.shape == (2, embedding_dim), str(tuple(embedding.shape))))

  # Parameter budget: c400 backbone ~4.8M, total head+backbone ~6.4M (classifier excluded from total below)
    checks.append(
        check(
            "backbone param count",
            4.5e6 <= backbone_params <= 5.2e6,
            f"{backbone_params / 1e6:.2f}M",
        )
    )
    checks.append(
        check(
            "total param count (incl. AAM for 100 classes)",
            4.84e6 <= total_params <= 4.90e6,
            f"{total_params / 1e6:.2f}M",
        )
    )

    passed = sum(checks)
    print(f"\n{passed}/{len(checks)} alignment checks passed.")
    if passed != len(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
