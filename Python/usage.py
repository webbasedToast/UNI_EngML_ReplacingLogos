import torch
import torchvision.transforms as transforms
from PIL import Image, ImageDraw
import torchvision.models.detection as detection_models
import cv2
import numpy as np

model = None


def init_model():
    global model
    # Load the model
    model = detection_models.fasterrcnn_resnet50_fpn(pretrained=False, num_classes=2)
    model.load_state_dict(torch.load('../epoch49.pth'))
    model.eval()
    model.to('cuda' if torch.cuda.is_available() else 'cpu')


def preprocess_image(image_path, input_size=(512, 512)):
    image = Image.open(image_path).convert('RGB')
    original_size = image.size

    # Resize and transform
    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        # Add any other transforms that were used during model training
    ])
    image = transform(image).unsqueeze(0)  # Add batch dimension
    return image, original_size


def scale_boxes_to_original(predictions, original_size, input_size=(512, 512)):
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
        if score > 0.0:
            scaled_boxes.append([xmin, ymin, xmax, ymax])
            confidence_scores.append(score)
    print(confidence_scores)
    return scaled_boxes, confidence_scores


def draw_boxes_on_image(image_path, boxes):
    image = Image.open(image_path)
    draw = ImageDraw.Draw(image)

    for box in boxes:
        draw.rectangle(box, outline='red', width=2)

    return image


def mark_image(image_path):
    global model
    image, original_size = preprocess_image(image_path)
    device = next(model.parameters()).device
    image = image.to(device)

    with torch.no_grad():
        predictions = model(image)
    # move the predictions to cpu
    predictions = [{k: v.to('cpu') for k, v in t.items()} for t in predictions]
    scaled_boxes, conf_scores = scale_boxes_to_original(predictions[0], original_size)
    image_np = cv2.imread(image_path)

    # Draw bounding boxes
    for i in range(len(scaled_boxes)):
        xmin, ymin, xmax, ymax = np.asarray(scaled_boxes[i]).astype(np.int32)
        cv2.rectangle(image_np, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)
        # write the score on the image
        cv2.putText(image_np, str(conf_scores[i].numpy()), (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 255), 1)
    return image_np[..., ::-1].copy()

def blur_logos(image_path):
    global model
    image, original_size = preprocess_image(image_path)
    device = next(model.parameters()).device
    image = image.to(device)

    with torch.no_grad():
        predictions = model(image)
    # move the predictions to cpu
    predictions = [{k: v.to('cpu') for k, v in t.items()} for t in predictions]
    scaled_boxes, conf_scores = scale_boxes_to_original(predictions[0], original_size)
    image_np = cv2.imread(image_path)

    for i in range(len(scaled_boxes)):
        xmin, ymin, xmax, ymax = np.asarray(scaled_boxes[i]).astype(np.int32)
        # blur with margin
        new_ymin, new_ymax = ymin - 10, ymax + 10
        new_xmin, new_xmax = xmin - 10, xmax + 10

        # Region within image boundaries
        new_ymin = max(0, new_ymin)
        new_ymax = min(image_np.shape[0], new_ymax)
        new_xmin = max(0, new_xmin)
        new_xmax = min(image_np.shape[1], new_xmax)

        # Define kernel size for blur
        kernel_size = (30, 30)

        image_np[new_ymin:new_ymax, new_xmin:new_xmax] = cv2.blur(image_np[new_ymin:new_ymax, new_xmin:new_xmax],
                                                                  kernel_size)
    return image_np[..., ::-1].copy()