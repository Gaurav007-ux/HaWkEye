import sys
import os
import cv2
import torch
import numpy as np
from retinaface import RetinaFace
from torchvision import transforms
from PIL import Image

# -------------------------
# Add AdaFace Folder Path
# -------------------------
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "AdaFace"))

from net import build_model

# -------------------------
# CUDA Check
# -------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using Device:", device)

# -------------------------
# Load AdaFace Model
# -------------------------
model = build_model("ir_50")

checkpoint = torch.load(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "adaface_ir50_webface4m.ckpt"),
    map_location=device
)

# Get checkpoint weights
state_dict = checkpoint["state_dict"]

# Remove unwanted prefixes and head layers
new_state_dict = {}

for key, value in state_dict.items():

    # Remove "model." prefix
    if key.startswith("model."):
        new_key = key.replace("model.", "")

        # Skip classifier head weights
        if not new_key.startswith("head."):
            new_state_dict[new_key] = value

# Load weights
model.load_state_dict(new_state_dict, strict=False)

model.eval()
model.to(device)

# -------------------------
# Image Transform
# -------------------------
transform = transforms.Compose([
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# -------------------------
# Storage
# -------------------------
known_face_embeddings = []
known_face_names = []

# -------------------------
# Add Known Person Function
# -------------------------
def add_person(image_path, person_name):
    image = cv2.imread(image_path)

    if image is None:
        print(f"Could not load image: {image_path}")
        return

    faces = RetinaFace.detect_faces(image)

    if not isinstance(faces, dict):
        print(f"No face found in {image_path}")
        return

    for key in faces:
        facial_area = faces[key]["facial_area"]
        x1, y1, x2, y2 = facial_area

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = max(0, x2)
        y2 = max(0, y2)

        face_crop = image[y1:y2, x1:x2]

        if face_crop.size == 0:
            continue

        try:
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            face_pil = Image.fromarray(face_rgb)

            input_tensor = transform(face_pil).unsqueeze(0).to(device)

            with torch.no_grad():
                embedding, _ = model(input_tensor)

            embedding = embedding.cpu().numpy()[0]

            known_face_embeddings.append(embedding)
            known_face_names.append(person_name)

            print(f"{person_name} added successfully from {image_path}")

        except Exception as e:
            print(f"Error processing {image_path}: {e}")

# -------------------------
# Add Multiple Images Per Person
# -------------------------
# Add your faces here (update paths to your own images)
# add_person(r"path/to/person1.png", "Person1")
# add_person(r"path/to/person2.jpg", "Person2")


# -------------------------
# Webcam
# -------------------------
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to access webcam")
        break

    faces = RetinaFace.detect_faces(frame)

    if isinstance(faces, dict):

        for key in faces:
            facial_area = faces[key]["facial_area"]
            x1, y1, x2, y2 = facial_area

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = max(0, x2)
            y2 = max(0, y2)

            face_crop = frame[y1:y2, x1:x2]

            if face_crop.size == 0:
                continue

            try:
                face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                face_pil = Image.fromarray(face_rgb)

                input_tensor = transform(face_pil).unsqueeze(0).to(device)

                with torch.no_grad():
                    embedding, _ = model(input_tensor)

                embedding = embedding.cpu().numpy()[0]

                best_score = -1
                best_name = "Unknown"

                for i, known_embedding in enumerate(known_face_embeddings):

                    similarity = np.dot(embedding, known_embedding) / (
                        np.linalg.norm(embedding) *
                        np.linalg.norm(known_embedding)
                    )

                    if similarity > best_score:
                        best_score = similarity
                        best_name = known_face_names[i]

                # Recognition Threshold
                if best_score < 0.35:
                    best_name = "Unknown"

                # Bounding Box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Label
                label = f"{best_name} {best_score:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            except Exception as e:
                print(f"Recognition error: {e}")

    cv2.imshow("RetinaFace + AdaFace Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()