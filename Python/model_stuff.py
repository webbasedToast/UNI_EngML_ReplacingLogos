from torch import nn
import torch.nn.functional as F


class CompositeLoss(nn.Module):
    def __init__(self):
        super(CompositeLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, preds, targets):
        # preds are of shape [batch_size, num_boxes, 5]
        # targets are of shape [batch_size, num_boxes, 5]

        # Separate coordinates and objectness scores
        coord_preds = preds[..., :4]
        objectness_preds = preds[..., 4]

        coord_targets = targets[..., :4]
        objectness_targets = targets[..., 4]

        # Compute losses
        coord_loss = self.mse_loss(coord_preds, coord_targets)
        objectness_loss = self.bce_loss(objectness_preds, objectness_targets)

        # Combine losses
        total_loss = coord_loss + objectness_loss

        return total_loss


class BoundingBoxCNN(nn.Module):
    def __init__(self, num_boxes=150):
        super(BoundingBoxCNN, self).__init__()
        self.num_boxes = num_boxes
        # Convolutional layers for feature extraction
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)

        # Fully connected layers for bounding box regression
        self.fc1 = nn.Linear(256 * 64 * 64, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.fc3 = nn.Linear(256, self.num_boxes * 5)

    def forward(self, x):
        # Feature extraction
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = F.relu(F.max_pool2d(self.conv3(x), 2))

        # Flatten for fully connected layers
        x = x.view(-1, 256 * 64 * 64)

        # Bounding box regression and objectness score
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        # Reshape output to [batch_size, num_boxes, 5 (4 coordinates + 1 score)]
        x = x.view(-1, self.num_boxes, 5)

        return x
