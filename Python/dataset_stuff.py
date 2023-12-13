import os

from PIL import Image
import torch
from torch.utils.data import Dataset
from xml.etree import ElementTree as ET


class CustomDataset(Dataset):
    def __init__(self, root_dir, image_set_file, transform=None, subset = 200):
        self.root_dir = root_dir
        self.transform = transform

        # Read the image set file
        with open(image_set_file, 'r') as file:
            self.image_list = [line.strip() for line in file][:subset]

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        img_name = os.path.join(self.root_dir, 'JPEGImages', self.image_list[idx] + '.jpg')
        xml_name = os.path.join(self.root_dir, 'Annotations', self.image_list[idx] + '.xml')

        # Read the XML file
        tree = ET.parse(xml_name)
        root = tree.getroot()

        # Get image size
        original_width = int(root.find('.//width').text)
        original_height = int(root.find('.//height').text)

        # Target size for resizing
        target_width, target_height = 512, 512

        # Initialize empty lists for bounding boxes
        boxes = []
        objectness_scores = []

        # Parse bounding boxes
        for obj in root.findall('.//object'):
            bbox = obj.find('.//bndbox')
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)

            # Resize bounding box coordinates
            xmin = xmin * target_width / original_width
            ymin = ymin * target_height / original_height
            xmax = xmax * target_width / original_width
            ymax = ymax * target_height / original_height

            # Append bounding box coordinates to the list
            boxes.append([xmin, ymin, xmax, ymax])
            objectness_scores.append(1)  # 1 indicates an object

        # Padding if less than max_boxes
        while len(boxes) < 5:
            boxes.append([0, 0, 0, 0])  # Zero padding for boxes
            objectness_scores.append(0)  # 0 indicates no object

        # Convert to PyTorch tensor
        boxes = torch.tensor(boxes, dtype=torch.float32)
        objectness_scores = torch.tensor(objectness_scores, dtype=torch.float32)

        # Load the image
        image = Image.open(img_name)

        # Convert grayscale images to RGB by duplicating channels
        if image.mode != 'RGB':
            image = image.convert('RGB')

        # Resize image if provided
        if self.transform:
            image = self.transform(image)

        return image, boxes, objectness_scores
