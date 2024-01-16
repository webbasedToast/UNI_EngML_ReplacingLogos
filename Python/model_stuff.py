import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models.detection as detection_models
from torchvision.ops import complete_box_iou_loss


class CompositeLoss(nn.Module):
    def __init__(self):
        super(CompositeLoss, self).__init__()
        # self.mse_loss = nn.MSELoss(reduction='sum')
        # self.bce_loss = nn.BCEWithLogitsLoss(reduction='sum')

    def forward(self, preds, targets):
        total_loss = 0.0

        for pred, target in zip(preds, targets):
            # Separate coordinates and objectness scores
            coord_preds = pred['boxes']
            # label_preds = pred['labels'].float()

            coord_targets = target['boxes']
            # label_targets = target['labels'].float()

            # Compute losses
            coord_loss = complete_box_iou_loss(coord_preds, coord_targets)
            # coord_loss = self.mse_loss(coord_preds, coord_targets)
            # label_loss = self.bce_loss(label_preds, label_targets)

            # Combine losses
            total_loss += coord_loss  # + label_loss

        # Average the loss across the batch
        return total_loss / len(preds)


class MyFasterRcnn(torch.nn.Module):
    def __init__(self):
        super(MyFasterRcnn, self).__init__()
        # Initialize Faster R-CNN model
        self.faster_rcnn = detection_models.fasterrcnn_resnet50_fpn(pretrained=False, num_classes=2)

    def forward(self, images, targets=None):
        # Forward through Faster R-CNN
        return self.faster_rcnn(images, targets)
