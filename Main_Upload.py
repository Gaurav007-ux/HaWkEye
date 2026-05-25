import customtkinter as ctk
from tkinter import filedialog, messagebox
import os
import json
import shutil
import cv2
import numpy as np
import insightface

# -------------------------
# App Setup
# -------------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app_ui = ctk.CTk()
app_ui.title("InsightFace Dashboard")
app_ui.geometry("700x600")

# -------------------------
# Files and Folders
# -------------------------
DATA_FOLDER = "saved_people"
JSON_FILE = "people.json"

os.makedirs(DATA_FOLDER, exist_ok=True)

if not os.path.exists(JSON_FILE):
    with open(JSON_FILE, "w") as f:
        json.dump([], f)

selected_image_path = ""

# -------------------------
# InsightFace Model
# -------------------------
app = insightface.app.FaceAnalysis(
    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
)
app.prepare(ctx_id=0, det_size=(640, 640))

# -------------------------
# Upload Image
# -------------------------
def upload_image():
    global selected_image_path

    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )

    if file_path:
        selected_image_path = file_path
        image_label.configure(text=os.path.basename(file_path))

# -------------------------
# Save Person
# -------------------------
def save_person():
    global selected_image_path

    person_name = name_entry.get().strip()

    if person_name == "":
        messagebox.showerror("Error", "Please enter a name")
        return

    if selected_image_path == "":
        messagebox.showerror("Error", "Please upload an image")
        return

    image = cv2.imread(selected_image_path)
    faces = app.get(image)

    if len(faces) == 0:
        messagebox.showerror("Error", "No face found in selected image")
        return

    extension = os.path.splitext(selected_image_path)[1]
    saved_image_path = os.path.join(DATA_FOLDER, person_name + extension)

    shutil.copy(selected_image_path, saved_image_path)

    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    people.append({
        "name": person_name,
        "image": saved_image_path
    })

    with open(JSON_FILE, "w") as f:
        json.dump(people, f, indent=4)

    messagebox.showinfo("Success", f"{person_name} saved successfully")

    refresh_people_list()

    name_entry.delete(0, "end")
    image_label.configure(text="No image selected")
    selected_image_path = ""

# -------------------------
# Refresh List
# -------------------------
def refresh_people_list():
    people_box.delete("0.0", "end")

    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    for person in people:
        people_box.insert("end", f"{person['name']}\n")

# -------------------------
# Start Recognition
# -------------------------
def start_recognition():
    known_face_embeddings = []
    known_face_names = []

    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    for person in people:
        image = cv2.imread(person["image"])
        faces = app.get(image)

        if len(faces) > 0:
            embedding = faces[0].embedding
            known_face_embeddings.append(embedding)
            known_face_names.append(person["name"])

    if len(known_face_embeddings) == 0:
        messagebox.showerror("Error", "No saved faces found")
        return

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        faces = app.get(frame)

        for face in faces:
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox

            current_embedding = face.embedding

            name = "Unknown"
            best_score = -1

            for i, known_embedding in enumerate(known_face_embeddings):
                similarity = np.dot(current_embedding, known_embedding) / (
                    np.linalg.norm(current_embedding) *
                    np.linalg.norm(known_embedding)
                )

                if similarity > best_score:
                    best_score = similarity
                    name = known_face_names[i]

            if best_score < 0.45:
                name = "Unknown"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"{name} {best_score:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imshow("InsightFace Recognition", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# -------------------------
# UI
# -------------------------
title_label = ctk.CTkLabel(
    app_ui,
    text="Face Recognition Dashboard",
    font=("Arial", 28, "bold")
)
title_label.pack(pady=20)

name_entry = ctk.CTkEntry(
    app_ui,
    width=300,
    height=40,
    placeholder_text="Enter Person Name"
)
name_entry.pack(pady=10)

upload_button = ctk.CTkButton(
    app_ui,
    text="Upload Image",
    width=200,
    command=upload_image
)
upload_button.pack(pady=10)

image_label = ctk.CTkLabel(
    app_ui,
    text="No image selected"
)
image_label.pack(pady=5)

save_button = ctk.CTkButton(
    app_ui,
    text="Save Person",
    width=200,
    command=save_person
)
save_button.pack(pady=10)

people_title = ctk.CTkLabel(
    app_ui,
    text="Saved People",
    font=("Arial", 18, "bold")
)
people_title.pack(pady=(20, 5))

people_box = ctk.CTkTextbox(
    app_ui,
    width=300,
    height=150
)
people_box.pack(pady=10)

start_button = ctk.CTkButton(
    app_ui,
    text="Start Recognition",
    width=250,
    height=45,
    command=start_recognition
)
start_button.pack(pady=20)

refresh_people_list()

app_ui.mainloop()