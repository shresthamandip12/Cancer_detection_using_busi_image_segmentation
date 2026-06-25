import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# 1. Official-strength TransUNet-style model
# CNN encoder + Transformer bottleneck + U-Net decoder
# =========================================================

class TransUNet(nn.Module):
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        img_size=320,
        embed_dim=256,
        num_heads=8,
        transformer_depth=6,
    ):
        super().__init__()

        self.img_size = img_size

        # CNN encoder
        self.enc1 = self.conv_block(in_channels, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, embed_dim)

        self.pool = nn.MaxPool2d(2)

        # Transformer bottleneck
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_depth,
        )

        # Decoder
        self.up3 = nn.ConvTranspose2d(embed_dim, 256, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(128, 64)

        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        original_size = x.shape[-2:]

        # Encoder
        e1 = self.enc1(x)              # 320 x 320
        p1 = self.pool(e1)             # 160 x 160

        e2 = self.enc2(p1)             # 160 x 160
        p2 = self.pool(e2)             # 80 x 80

        e3 = self.enc3(p2)             # 80 x 80
        p3 = self.pool(e3)             # 40 x 40

        e4 = self.enc4(p3)             # 40 x 40

        # Transformer
        b, c, h, w = e4.shape
        tokens = e4.flatten(2).transpose(1, 2)   # [B, HW, C]
        tokens = self.transformer(tokens)
        x = tokens.transpose(1, 2).reshape(b, c, h, w)

        # Decoder
        x = self.up3(x)
        x = torch.cat([x, e3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = torch.cat([x, e2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = torch.cat([x, e1], dim=1)
        x = self.dec1(x)

        logits = self.final(x)

        if logits.shape[-2:] != original_size:
            logits = F.interpolate(
                logits,
                size=original_size,
                mode="bilinear",
                align_corners=False,
            )

        return logits


# ========================================================
# 2. SegFormer model
# Hugging Face transformer segmentation baseline
# ========================================================

class SegFormerModel(nn.Module):
    def __init__(
        self,
        out_channels=1,
        model_name="nvidia/segformer-b0-finetuned-ade-512-512",
    ):
        super().__init__()

        try:
            from transformers import SegformerForSemanticSegmentation
        except ImportError as exc:
            raise ImportError(
                "SegFormer requires transformers. Install using: "
                "python3 -m pip install transformers"
            ) from exc

        self.input_adapter = nn.Conv2d(1, 3, kernel_size=1)

        self.model = SegformerForSemanticSegmentation.from_pretrained(
            model_name,
            num_labels=out_channels,
            ignore_mismatched_sizes=True,
        )

    def forward(self, x):
        original_size = x.shape[-2:]

        x = self.input_adapter(x)

        output = self.model(pixel_values=x)
        logits = output.logits

        logits = F.interpolate(
            logits,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )

        return logits


# =========================================================
# 3. SAMed wrapper
# This is where official SAMed model connects
# =========================================================

class SAMedWrapper(nn.Module):
    def __init__(self, official_samed_model):
        super().__init__()
        self.official_samed_model = official_samed_model

    def forward(self, x):
        original_size = x.shape[-2:]

        # SAM expects 3-channel image
        x = x.repeat(1, 3, 1, 1)

        output = self.official_samed_model(x)

        if isinstance(output, dict):
            if "masks" in output:
                logits = output["masks"]
            elif "logits" in output:
                logits = output["logits"]
            else:
                raise ValueError(f"Unknown SAMed output keys: {output.keys()}")
        else:
            logits = output

        if logits.shape[-2:] != original_size:
            logits = F.interpolate(
                logits,
                size=original_size,
                mode="bilinear",
                align_corners=False,
            )

        return logits


# =========================================================
# 4. SAMUS / AutoSAMUS wrapper
# This is where official SAMUS model connects
# =========================================================

class SAMUSWrapper(nn.Module):
    def __init__(self, official_samus_model):
        super().__init__()
        self.official_samus_model = official_samus_model

    def forward(self, x):
        original_size = x.shape[-2:]

        # SAMUS usually expects 3-channel input
        x = x.repeat(1, 3, 1, 1)

        output = self.official_samus_model(x)

        if isinstance(output, dict):
            if "masks" in output:
                logits = output["masks"]
            elif "logits" in output:
                logits = output["logits"]
            else:
                raise ValueError(f"Unknown SAMUS output keys: {output.keys()}")
        else:
            logits = output

        if logits.shape[-2:] != original_size:
            logits = F.interpolate(
                logits,
                size=original_size,
                mode="bilinear",
                align_corners=False,
            )

        return logits


# =========================================================
# Model builder
# =========================================================

def build_sota_model(model_name, device):
    model_name = model_name.lower()

    if model_name == "transunet":
        model = TransUNet(
            in_channels=1,
            out_channels=1,
            img_size=320,
            embed_dim=256,
            num_heads=8,
            transformer_depth=6,
        )

    elif model_name == "segformer":
        model = SegFormerModel(
            out_channels=1,
        )

    else:
        raise ValueError(
            f"Unknown model name: {model_name}. "
            "Use transunet or segformer."
        )

    return model.to(device)