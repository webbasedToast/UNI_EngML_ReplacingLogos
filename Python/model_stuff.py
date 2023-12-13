import torch
from torch import nn
import torch.nn.functional as F


class CompositeLoss(nn.Module):
    def __init__(self):
        super(CompositeLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, preds, targets):

        # Separate coordinates and objectness scores
        coord_preds = preds['boxes']
        label_preds = preds['labels']

        coord_targets = targets['boxes']
        label_targets = targets['labels'].float()

        # Compute losses
        coord_loss = self.mse_loss(coord_preds, coord_targets)
        label_loss = self.bce_loss(label_preds, label_targets)

        # Combine losses
        total_loss = coord_loss + label_loss

        return total_loss


class BoundingBoxCNN(nn.Module):
    def __init__(self, num_boxes=5):
        super(BoundingBoxCNN, self).__init__()
        self.num_boxes = num_boxes
        # Convolutional layers for feature extraction
        self.conv1 = nn.Conv2d(3, 128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(128)
        self.conv2 = nn.Conv2d(128, 512, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(512)
        self.conv3 = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(1024)
        self.conv4 = nn.Conv2d(1024, 1024, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(1024)
        self.conv5 = nn.Conv2d(1024, 1024, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(1024)
        self.conv6 = nn.Conv2d(1024, 1024, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(1024)

        # Bounding box regression head
        self.fc_bbox = nn.Linear(1024 * 8 * 8, self.num_boxes * 4)

        # Classification head for binary classification
        self.fc_cls = nn.Linear(1024 * 8 * 8, self.num_boxes)

    def forward(self, x):
        # Feature extraction
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.max_pool2d(x, 2)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.max_pool2d(x, 2)
        x = F.relu(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.max_pool2d(x, 2)
        x = F.relu(x)
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.max_pool2d(x, 2)
        x = F.relu(x)
        x = self.conv5(x)
        x = self.bn5(x)
        x = F.max_pool2d(x, 2)
        x = F.relu(x)
        x = self.conv6(x)
        x = self.bn6(x)
        x = F.max_pool2d(x, 2)
        x = F.relu(x)

        # Flatten for fully connected layers
        x = x.view(-1, 1024 * 8 * 8)

        # Bounding box regression
        bbox = self.fc_bbox(x)
        bbox = bbox.view(-1, self.num_boxes, 4)

        # Binary classification (logo or no logo)
        cls = self.fc_cls(x)
        cls = torch.sigmoid(cls)
        cls = cls.view(-1, self.num_boxes, 1)
        cls = torch.squeeze(cls, -1)

        return {'boxes': bbox, 'labels': cls}