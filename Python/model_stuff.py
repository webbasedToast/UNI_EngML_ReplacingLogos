import torch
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

        self.fc1 = nn.Linear(1024 * 8 * 8, 2048)
        self.dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(2048, 512)
        self.dropout2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(512, 256)
        self.dropout3 = nn.Dropout(0.2)
        self.fc4 = nn.Linear(256, self.num_boxes * 5)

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

        # Bounding box regression and score
        x = self.fc1(x)
        #x = self.dropout1(x)
        x = F.relu(x)
        x = self.fc2(x)
        #x = self.dropout2(x)
        x = F.relu(x)
        x = self.fc3(x)
        #x = self.dropout3(x)
        x = F.relu(x)
        x = self.fc4(x)

        # Reshape output to [batch_size, num_boxes, 5 (4 coordinates + 1 score)]
        x = x.view(-1, self.num_boxes, 5)

        # Conf between 0 and 1
        coords = x[:, :, :4]
        confidences = torch.sigmoid(x[:, :, 4])
        x = torch.cat((coords, confidences.unsqueeze(-1)), dim=-1)

        return x
