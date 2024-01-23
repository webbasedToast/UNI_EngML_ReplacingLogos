import os
from xml.etree import ElementTree as ET

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    def __init__(self, root_dir, image_set_file, transform=None, subset=-1):
        self.root_dir = root_dir
        self.transform = transform

        # Read the image set file
        with open(image_set_file, 'r') as file:
            if subset == -1:
                self.image_list = [line.strip() for line in file]
            else:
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
        labels = []

        # Parse bounding boxes
        for obj in root.findall('.//object'):
            bbox = obj.find('.//bndbox')
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)

            # Resize bounding box coordinates
            xmin = ((xmin * target_width) / original_width) / target_width
            ymin = ((ymin * target_height) / original_height) / target_height
            xmax = ((xmax * target_width) / original_width) / target_width
            ymax = ((ymax * target_height) / original_height) / target_height

            # Append bounding box coordinates to the list
            boxes.append([xmin, ymin, xmax, ymax])
            labels.append(1)  # 1 indicates an object, 0 indicates background

        # # Padding if less than max_boxes
        # while len(boxes) < 5:
        #     boxes.append([0, 0, 0, 0])  # Zero padding for boxes
        #     labels.append(0)  # 0 indicates no object

        # Convert to PyTorch tensor
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32), "labels": torch.tensor(labels, dtype=torch.int64)}

        # Load the image
        image = Image.open(img_name)

        def convert_image(_image, _color_format):
            """ Convert images Color format. """
            if _color_format and _image.mode != 'RGB':
                _image = _image.convert('RGB')
            elif not _color_format and _image.mode != 'L':
                _image = _image.convert('L')

            return _image

        image = convert_image(image, True)  # Set 'False' if Grayscale Images wanted

        image = np.array(image) / 255.0

        # Resize image if provided
        if self.transform:
            image = self.transform(image)

        return image, target
