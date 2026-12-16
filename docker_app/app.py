
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_resnet50

# Configuration
BASE_DIR = Path(__file__).resolve().parent
DEVICE = "cpu"

YOLO_PATH = BASE_DIR / "models" / "best.pt"
SEG_PATH = BASE_DIR / "models" / "best_deeplabv3_fp16.pth"

CLASS_NAMES = [
    "Background", "Aeroplane", "Bicycle", "Bird", "Boat",
    "Bottle", "Bus", "Car", "Cat", "Chair", "Cow",
    "Dining Table", "Dog", "Horse", "Motorbike", "Person",
    "Potted Plant", "Sheep", "Sofa", "Train", "TV Monitor"
]

st.set_page_config(
    page_title="Computer Vision Project",
    page_icon="🔍",
    layout="wide"
)

torch.set_num_threads(2)

st.title("Computer Vision: Detection & Segmentation")
st.write("PASCAL VOC 2012 | YOLOv8n and DeepLabV3-ResNet50")

# Load models only once
@st.cache_resource
def load_yolo():
    return YOLO(str(YOLO_PATH))

@st.cache_resource
def load_segmentation():
    model = deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        num_classes=21,
        aux_loss=True
    )

    state_dict = torch.load(
        SEG_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model

# Task selection
task = st.radio(
    "Choose a task",
    ["Object Detection", "Semantic Segmentation"],
    horizontal=True
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = ImageOps.exif_transpose(
        Image.open(uploaded_file)
    ).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Prediction")

        if task == "Object Detection":

            confidence = st.slider(
                "Confidence Threshold",
                0.10, 1.00, 0.25, 0.05
            )

            with st.spinner("Running YOLOv8..."):
                model = load_yolo()

                result = model.predict(
                    image,
                    conf=confidence,
                    device="cpu",
                    verbose=False
                )[0]

                output = result.plot()[:, :, ::-1]

            st.image(
                output,
                caption="Object Detection Results",
                use_container_width=True
            )

            if result.boxes is not None and len(result.boxes):
                st.write("Detected Objects:")

                for box in result.boxes:
                    class_id = int(box.cls.item())
                    score = float(box.conf.item())
                    name = result.names[class_id]

                    st.write(f"- {name}: {score:.2%}")
            else:
                st.info("No objects detected.")

        else:
            with st.spinner("Running DeepLabV3..."):
                model = load_segmentation()

                preprocess = transforms.Compose([
                    transforms.Resize((256, 256)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                ])

                input_tensor = preprocess(image).unsqueeze(0)

                with torch.inference_mode():
                    output = model(input_tensor)["out"]
                    mask = output.argmax(1).squeeze().numpy()

                mask_image = Image.fromarray(
                    mask.astype(np.uint8)
                ).resize(
                    image.size,
                    Image.Resampling.NEAREST
                )

                mask = np.array(mask_image)

                # Generate class colors
                rng = np.random.default_rng(42)
                palette = rng.integers(
                    40, 256, size=(21, 3), dtype=np.uint8
                )
                palette[0] = [0, 0, 0]

                colored_mask = palette[mask]

                overlay = (
                    0.5 * np.array(image).astype(np.float32)
                    + 0.5 * colored_mask.astype(np.float32)
                ).clip(0, 255).astype(np.uint8)

            st.image(
                overlay,
                caption="Semantic Segmentation Overlay",
                use_container_width=True
            )

            st.write("Classes Present:")

            for class_id in np.unique(mask):
                st.write(f"- {CLASS_NAMES[class_id]}")

st.divider()
st.caption("Week 3 | Computer Vision Internship | PASCAL VOC 2012")
