import customtkinter as ctk
from tkinter import filedialog, messagebox
import os
import json
import shutil
import cv2
import face_recognition
import numpy as np

# -------------------------
# App Setup
# -------------------------
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("Face Recognition Dashboard")
app.geometry("600x500")

# -------------------------
# Storage Setup
# -------------------------
DATA_FOLDER = "saved_faces"
JSON_FILE = "people.json"

os.makedirs(DATA_FOLDER, exist_ok=True)

if not os.path.exists(JSON_FILE):
    with open(JSON_FILE, "w") as f:
        json.dump([], f)

selected_image_path = ""

# -------------------------
# Upload Function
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

    name_entry.delete(0, "end")
    image_label.configure(text="No image selected")
    selected_image_path = ""

# -------------------------
# Start Detection
# -------------------------
def start_detection():
    known_face_encodings = []
    known_face_names = []

    with open(JSON_FILE, "r") as f:
        people = json.load(f)

    for person in people:
        image = face_recognition.load_image_file(person["image"])
        encodings = face_recognition.face_encodings(image)

        if len(encodings) > 0:
            known_face_encodings.append(encodings[0])
            known_face_names.append(person["name"])

    if len(known_face_encodings) == 0:
        messagebox.showerror("Error", "No valid faces found")
        return

    video_capture = cv2.VideoCapture(0)

    while True:
        ret, frame = video_capture.read()

        if not ret:
            break

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(
            rgb_small_frame,
            model="hog"
        )

        face_encodings = face_recognition.face_encodings(
            rgb_small_frame,
            face_locations
        )

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(
                known_face_encodings,
                face_encoding,
                tolerance=0.5
            )

            face_distances = face_recognition.face_distance(
                known_face_encodings,
                face_encoding
            )

            name = "Unknown"

            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)

                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) == 27:
            break

    video_capture.release()
    cv2.destroyAllWindows()

# -------------------------
# UI
# -------------------------
title_label = ctk.CTkLabel(app, text="Face Recognition Dashboard", font=("Arial", 24, "bold"))
title_label.pack(pady=20)

name_entry = ctk.CTkEntry(app, width=300, placeholder_text="Enter Person Name")
name_entry.pack(pady=10)

upload_button = ctk.CTkButton(app, text="Upload Image", command=upload_image)
upload_button.pack(pady=10)

image_label = ctk.CTkLabel(app, text="No image selected")
image_label.pack(pady=5)

save_button = ctk.CTkButton(app, text="Save Person", command=save_person)
save_button.pack(pady=10)

start_button = ctk.CTkButton(app, text="Start Face Recognition", command=start_detection)
start_button.pack(pady=20)

app.mainloop()