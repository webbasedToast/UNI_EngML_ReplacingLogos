import cv2
import numpy as np
import torch
import torchvision.models.detection as detection_models
import torchvision.transforms as transforms
from PIL import Image

model = None
color_dict = {
    'red': (0, 0, 255),
    'yellow': (0, 255, 255),
    'green': (0, 255, 0),
    'blue': (255, 0, 0),
    'black': (0, 0, 0),
    'white': (255, 255, 255),
    'orange': (0, 165, 255),
    'purple': (128, 0, 128),
    'pink': (255, 192, 203),
    'brown': (165, 42, 42),
    'gray': (128, 128, 128),
    'cyan': (0, 255, 255),
    'magenta': (255, 0, 255),
    'olive': (128, 128, 0),
    'lime': (0, 255, 0),
    'maroon': (128, 0, 0),
    'navy': (0, 0, 128),
    'teal': (0, 128, 128)
}


def init_model():
    """ Initializes the used faster RCNN Model and imports the model weights gotten in the training step. """
    global model
    # Load the model
    model = detection_models.fasterrcnn_resnet50_fpn(weights=None, num_classes=2)
    if torch.cuda.is_available():
        print("Using CUDA")
        model.load_state_dict(torch.load('../saved_epochs/240126/epoch10.pth'))
    else:
        print("Using CPU")
        model.load_state_dict(torch.load('../saved_epochs/240126/epoch10.pth', map_location=torch.device('cpu')))
    model.eval()
    model.to('cuda' if torch.cuda.is_available() else 'cpu')


def preprocess_image(image_path):
    """
    Preprocesses an image by resizing it and applying color correction to it.

    :param image_path: The file path of the image

    :return: The preprocessed image and its original width and height
    """
    image = Image.open(image_path).convert('RGB')
    original_size = image.size

    # Resize and transform
    transform = transforms.Compose([transforms.Resize((512, 512)),
                                    transforms.ToTensor(),
                                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                         std=[0.229, 0.224, 0.225])])
    image = transform(image).unsqueeze(0)  # Add batch dimension
    return image, original_size


def scale_boxes_to_original(predictions, original_size, input_size=(512, 512)):
    """
    Scales the bounding boxes returned by the ML-model back to the original image size.

    :param predictions: Predicted box coordinates and confidence scores
    :param original_size: The original size of the image
    :param input_size:  Size to which the image was rescaled for the classification. Defaults to 512x512

    :return: Coordinates of the bounding boxes scaled to the original image size and the confidence scores of each box
    """
    scaled_boxes = []
    confidence_scores = []

    boxes = predictions['boxes']
    scores = predictions['scores']

    for box, score in zip(boxes, scores):
        # Scale box coordinates
        xmin, ymin, xmax, ymax = box

        x_scale = original_size[0] / input_size[0]
        y_scale = original_size[1] / input_size[1]

        xmin, xmax = xmin * x_scale, xmax * x_scale
        ymin, ymax = ymin * y_scale, ymax * y_scale

        if score > 0.35:
            scaled_boxes.append([xmin, ymin, xmax, ymax])
            confidence_scores.append(score)

    return scaled_boxes, confidence_scores


def mark_image(image_path):
    """
    Takes an image as input and predicts the bounding boxes of potential logos inside the image.
    Will also mark the bounding boxes by drawing them on the image.

    :param image_path: Path to the image

    :return: The marked image as a numpy array readable by opencv
    """
    global model

    image, original_size = preprocess_image(image_path)
    device = next(model.parameters()).device
    image = image.to(device)

    with torch.no_grad():
        predictions = model(image)

    # Move the predictions to cpu
    predictions = [{k: v.to('cpu') for k, v in t.items()} for t in predictions]
    scaled_boxes, conf_scores = scale_boxes_to_original(predictions[0], original_size)
    print(f"Found {len(scaled_boxes)} logos in the image.")

    image_np = cv2.imread(image_path)
    # image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)  # Out for now

    # Draw bounding boxes
    for i in range(len(scaled_boxes)):
        xmin, ymin, xmax, ymax = np.asarray(scaled_boxes[i]).astype(np.int32)

        cv2.rectangle(image_np, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)
        # write the score on the image
        cv2.putText(image_np, str(conf_scores[i].numpy()), (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 255), 1)

    return image_np[..., ::-1].copy()


def wrap_text(text, box_width, font_face, font_scale, thickness):
    """ Wraps text to fit in the specified width. """
    words = text.split()
    lines = []
    current_line = ""

    for word in words:
        test_line = f"{current_line} {word}".strip()
        (test_width, _), _ = cv2.getTextSize(test_line, font_face, font_scale, thickness)
        if test_width <= box_width:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word

    # Add the last line
    lines.append(current_line)

    return lines


def blur_logos(image_path, text, _color):
    """
    Takes an image as input and predicts the bounding boxes of potential logos inside the image.
    Will also blurr the space inside any predicted bounding boxes and instead fill it with a custom message.


    :param image_path: Path to the image
    :param text: Text which shall be shown instead of the original logo
    :param _color: Defines the textcolor

    :return: The blurred image as a numpy array readable by opencv
    """
    global model

    image, original_size = preprocess_image(image_path)
    device = next(model.parameters()).device
    image = image.to(device)

    with torch.no_grad():
        predictions = model(image)

    # Move the predictions to cpu
    predictions = [{k: v.to('cpu') for k, v in t.items()} for t in predictions]
    scaled_boxes, conf_scores = scale_boxes_to_original(predictions[0], original_size)

    image_np = cv2.imread(image_path)
    # image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)  # Out for now

    def is_inside(box1, box2):
        """ Function to check if a box is inside another box. """
        return all([box1[0] >= box2[0], box1[1] >= box2[1], box1[2] <= box2[2], box1[3] <= box2[3]])

    # Exclude boxes that are fully inside another larger box
    filtered_boxes = []
    for i, box in enumerate(scaled_boxes):
        if not any(is_inside(box, other_box) for j, other_box in enumerate(scaled_boxes) if i != j):
            filtered_boxes.append(box)

    desaturation_factor = 0.9
    font_face = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 3.0
    thickness = 1

    for i in range(len(filtered_boxes)):
        xmin, ymin, xmax, ymax = np.asarray(filtered_boxes[i]).astype(np.int32)

        # Blur with margin
        new_ymin, new_ymax = max(0, ymin - 10), min(image_np.shape[0], ymax + 10)
        new_xmin, new_xmax = max(0, xmin - 10), min(image_np.shape[1], xmax + 10)

        box_width = xmax - xmin
        box_height = ymax - ymin
        lines = wrap_text(text, box_width, font_face, font_scale, thickness)

        # Calculate total text block height
        text_height_total = 0
        for line in lines:
            (_, text_height), _ = cv2.getTextSize(line, font_face, font_scale, thickness)
            text_height_total += text_height + thickness

        # Check if text fits in the box height, reduce font scale if necessary
        while text_height_total > box_height and font_scale > 0:
            font_scale -= 0.05
            lines = wrap_text(text, box_width, font_face, font_scale, thickness)
            text_height_total = 0
            for line in lines:
                (_, text_height), _ = cv2.getTextSize(line, font_face, font_scale, thickness)
                text_height_total += text_height + thickness

        # Centering the text block vertically
        y_offset = ymin + (box_height - text_height_total) // 2

        # Extract the region of interest
        roi = image_np[new_ymin:new_ymax, new_xmin:new_xmax]

        # Create a linear gradient mask
        w, h = new_xmax - new_xmin, new_ymax - new_ymin
        x_grad = np.tile(np.linspace(1, 0, w), (h, 1))
        y_grad = np.tile(np.linspace(1, 0, h), (w, 1)).T
        mask = np.minimum(x_grad, y_grad).astype(np.float32)
        mask = cv2.merge([mask, mask, mask])  # Convert to 3-channel mask

        # Convert ROI to grayscale and back to BGR (desaturated)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        color_roi = cv2.cvtColor(gray_roi, cv2.COLOR_GRAY2BGR)

        # Apply gradient mask with desaturation factor
        desaturated = cv2.addWeighted(roi, 1 - desaturation_factor, color_roi, desaturation_factor, 0)
        desaturated = mask * desaturated + (1 - mask) * roi  # Apply mask

        # Apply blur
        kernel_size = (30, 30)
        blurred = cv2.blur(desaturated, kernel_size)
        # Place the processed ROI back into the image
        image_np[new_ymin:new_ymax, new_xmin:new_xmax] = blurred

        # Draw each line of text
        for line in lines:
            (line_width, line_height), _ = cv2.getTextSize(line, font_face, font_scale, thickness)
            text_x = xmin + (box_width - line_width) // 2
            text_y = y_offset + line_height
            cv2.putText(image_np, line, (text_x, text_y), font_face, font_scale, color_dict[_color], thickness)
            y_offset += line_height + thickness

    return image_np[..., ::-1].copy()
