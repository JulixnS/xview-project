# Model definitions only. Training scripts import from here, for example:
#     from model_training.models import UNet
# Run anything in this folder from the project root as a module:
#     python -m model_training.models
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.rpn import RPNHead
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

class UNet(nn.Module):
    def __init__(self, encoder_name="resnet34", pretrained=True):
        super().__init__()
        self.net = smp.Unet(
            encoder_name= encoder_name,
            encoder_weights= "imagenet" if pretrained else None,
            in_channels= 3,
            classes= 1
        )

    def forward(self, x):
        return self.net(x)


    #Functions to temporarily stop the weights from being updated.
    def freeze_encoder(self):
        for p in self.net.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.net.encoder.parameters():
            p.requires_grad = True

class MaskRCNN(nn.Module):
    def __init__(
        self,
        pretrained=True,
        anchor_sizes=(8, 16, 32, 64, 128),
        aspect_ratios=(0.5, 1.0, 2.0),
        detections_per_img=1000,
        score_thresh=0.05,
        image_size=1024,
        rpn_post_nms_top_n_train=4000,
        rpn_post_nms_top_n_test=2000,
        trainable_backbone_layers=3,
    ):
        super().__init__()
        # one size per FPN level; 3 ratios per location keeps the pretrained RPN head's shape
        anchor_generator = AnchorGenerator(
            sizes=tuple((s,) for s in anchor_sizes),
            aspect_ratios=(tuple(aspect_ratios),) * len(anchor_sizes),
        )
        self.net = maskrcnn_resnet50_fpn(
            weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
            weights_backbone=None,
            trainable_backbone_layers=trainable_backbone_layers if pretrained else 5,
            min_size=image_size,
            max_size=image_size,
            rpn_anchor_generator=anchor_generator,
            box_detections_per_img=detections_per_img,
            box_score_thresh=score_thresh,
            rpn_pre_nms_top_n_train=rpn_post_nms_top_n_train,
            rpn_post_nms_top_n_train=rpn_post_nms_top_n_train,
            rpn_pre_nms_top_n_test=rpn_post_nms_top_n_test,
            rpn_post_nms_top_n_test=rpn_post_nms_top_n_test,
        )


        #The default classifier outputs 91 classes, change it to 2 (building/non-building) for our case.
        num_classes = 2
        box_in = self.net.roi_heads.box_predictor.cls_score.in_features
        self.net.roi_heads.box_predictor = FastRCNNPredictor(box_in, num_classes)
        mask_in = self.net.roi_heads.mask_predictor.conv5_mask.in_channels
        self.net.roi_heads.mask_predictor = MaskRCNNPredictor(mask_in, 256, num_classes)
    
    def forward(self, images, targets=None):
        return self.net(images, targets)


class OurCNN(nn.Module):
    
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            # === Encoder ===
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # === Bottleneck ===
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            # === Decoder ===
            nn.ConvTranspose2d(256, 128, 2, stride=2, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, 2, stride=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, 2, stride=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            # === Head ===
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


# Using this to avoid repeating the same code over and over again
# Similar to some of the OurCNN stuff above
def _conv_block_damage_cnn(in_channels : int, out_channels : int, negative_slope : float | int = 0.1) -> nn.Sequential:
    """Two 3x3 conv-BN-LeakyReLU layers followed by 2x2 max pooling."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(negative_slope, True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(negative_slope, True),
        nn.MaxPool2d(2),
    )


class SiameseCNN(nn.Module):
    # Dropout 40% rate to prevent overfitting
    def __init__(self, dropout: float=0.4, negative_slope: float = 0.1):
        super().__init__()
        # 3x128x128 -> 256x8x8
        self.encoder = nn.Sequential(
            _conv_block_damage_cnn(3, 32, negative_slope),
            _conv_block_damage_cnn(32, 64, negative_slope),
            _conv_block_damage_cnn(64, 128, negative_slope),
            _conv_block_damage_cnn(128, 256, negative_slope),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256 * 3, 4),  # before, after, difference, 4 cause thats the diff amount of classes
        )

    def forward(self, before, after):
        # One pass over both, so BatchNorm uses the same statistics for each
        features = self.encoder(torch.cat([before, after], dim=0)) # ensures both before/after have the same weights
        f_before, f_after = features.chunk(2, dim=0)
        fused = torch.cat([f_before, f_after, (f_after - f_before).abs()], dim=1) # Measures difference between before and after image
        return self.classifier(fused)  # raw logits for CrossEntropyLoss


# Part 2 - Plain CNN for classifying building damage
# Stacks before and after 128x128 RGB crops into 6 channels and outputs raw logits
# (no Softmax layer, since PyTorch's CrossEntropyLoss expects raw logits).
# Features:
# * Activation Function: LeakyReLU (alpha = 0.1 instead of 0.01)
# * Crop Size: 128x128 (per BuildingCropDataset; 1024x1024 was the full tile size)
# * Damage Classes: Integer labels instead of one-hot vectors, matches dataset_classes.DAMAGE_CLASSES
# * Drop Out: 0.4, so 40% of neurons will randomly shut off during each practice step
# * Input Signature: Accepts (before, after) separately to match BuildingCropDataset and SiameseCNN
# * Architecture: 4 conv blocks (32 -> 64 -> 128 -> 256) with BatchNorm2d + Global Avg Pool
class DamageCNN(nn.Module):
    def __init__(self, num_classes : int = 4, dropout : float | int = 0.4, negative_slope : float | int = 0.1):
        super().__init__()

        # 128x128 -> 64 -> 32 -> 16 -> 8
        self.features = nn.Sequential(
            _conv_block_damage_cnn(6, 32, negative_slope),
            _conv_block_damage_cnn(32, 64, negative_slope),
            _conv_block_damage_cnn(64, 128, negative_slope),
            _conv_block_damage_cnn(128, 256, negative_slope),
        )

        # Classifier Head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, before, after):
        # Stack along channel dimension: (B, 3, H, W) + (B, 3, H, W) -> (B, 6, H, W)
        x = torch.cat([before, after], 1)
        x = self.features(x)
        return self.classifier(x)


if __name__ == "__main__":
    # Data imports live here, not at the top, so importing a model doesn't load the dataset
    from torch.utils.data import DataLoader
    from sklearn.model_selection import train_test_split
    from preprocessing import pairs
    from dataset_classes import SegmentationDataset

    model = smp.Unet(
        encoder_name = "resnet34",
        encoder_weights = "imagenet",
        in_channels = 3,
        classes = 1
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
  
    disaster_names = [p["disaster"] for p in pairs]
    train_pairs, val_pairs = train_test_split(
        pairs, 
        test_size=0.15,
        random_state=42,
        stratify=disaster_names
    )
    print(train_pairs)

    train_dataset = SegmentationDataset(train_pairs)
    val_dataset = SegmentationDataset(val_pairs)

    train_dataloader = DataLoader(train_dataset, batch_size = 8, shuffle = True)
    val_dataloader = DataLoader(val_dataset, batch_size = 8, shuffle = False)

