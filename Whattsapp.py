import cv2
import face_recognition
import numpy as np
import dlib

# -------------------------
# Check CUDA Support
# -------------------------
print("CUDA Available:", dlib.DLIB_USE_CUDA)

# -------------------------
# Known Faces
# -------------------------
known_face_encodings = []
known_face_names = []

# Person 1
# img1 = face_recognition.load_image_file(r"path/to/person1.png")
# encoding1 = face_recognition.face_encodings(img1)[0]
# known_face_encodings.append(encoding1)
# known_face_names.append("Person1")

# Person 2
# img2 = face_recognition.load_image_file(r"path/to/person2.jpg")
# encoding2 = face_recognition.face_encodings(img2)[0]
# known_face_encodings.append(encoding2)
# known_face_names.append("Person2")

# Person 3 (optional)
# img3 = face_recognition.load_image_file(r"path/to/person3.jpg")
# encoding3 = face_recognition.face_encodings(img3)[0]
# known_face_encodings.append(encoding3)
# known_face_names.append("Person3")

# -------------------------
# Webcam
# -------------------------
video_capture = cv2.VideoCapture(0)

# Higher resolution because GPU can handle more
video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

face_locations = []
face_names = []

process_this_frame = True

while True:
    ret, frame = video_capture.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    if process_this_frame:

        # Resize frame to half for balance between speed and accuracy
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)

        # Convert BGR to RGB
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Use CNN for GPU
        face_locations = face_recognition.face_locations(
            rgb_small_frame,
            model="cnn"
        )

        face_encodings = face_recognition.face_encodings(
            rgb_small_frame,
            face_locations
        )

        face_names = []

        for face_encoding in face_encodings:

            matches = face_recognition.compare_faces(
                known_face_encodings,
                face_encoding,
                tolerance=0.5
            )

            name = "Unknown"

            face_distances = face_recognition.face_distance(
                known_face_encodings,
                face_encoding
            )

            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)

                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            face_names.append(name)

    process_this_frame = not process_this_frame

    # Draw boxes and names
    for (top, right, bottom, left), name in zip(face_locations, face_names):

        # Scale back up because frame was resized by 0.5
        top *= 2
        right *= 2
        bottom *= 2
        left *= 2

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        cv2.rectangle(
            frame,
            (left, bottom - 35),
            (right, bottom),
            (0, 255, 0),
            cv2.FILLED
        )

        cv2.putText(
            frame,
            name,
            (left + 6, bottom - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2
        )

    cv2.imshow("GPU Face Recognition", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

video_capture.release()
cv2.destroyAllWindows()