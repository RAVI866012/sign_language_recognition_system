import cv2
import mediapipe as mp
import os
import pandas as pd

# Initialize mediapipe holistic (pose + hands)
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def extract_landmarks_from_frames(frames_dir):
    # Output CSV will be saved in the same folder as frames
    output_csv = os.path.join(frames_dir, "hand_pose_landmarks.csv")

    holistic = mp_holistic.Holistic(
        static_image_mode=True,
        model_complexity=2,
        enable_segmentation=False,
        refine_face_landmarks=False
    )

    all_data = []

    # Loop through all frames
    for frame_file in sorted(os.listdir(frames_dir)):
        if not (frame_file.endswith(".jpg") or frame_file.endswith(".png")):
            continue

        frame_path = os.path.join(frames_dir, frame_file)
        image = cv2.imread(frame_path)
        if image is None:
            continue

        # Convert to RGB for mediapipe
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        row = {"frame": frame_file}

        # ---- Pose landmarks (shoulder, elbow, wrist only) ----
        if results.pose_landmarks:
            pose_points = {
                "LEFT_SHOULDER": 11,
                "RIGHT_SHOULDER": 12,
                "LEFT_ELBOW": 13,
                "RIGHT_ELBOW": 14,
                "LEFT_WRIST": 15,
                "RIGHT_WRIST": 16,
            }
            for name, idx in pose_points.items():
                lm = results.pose_landmarks.landmark[idx]
                row[f"{name}_X"] = lm.x
                row[f"{name}_Y"] = lm.y
                row[f"{name}_Z"] = lm.z
        else:
            for name in ["LEFT_SHOULDER", "RIGHT_SHOULDER",
                         "LEFT_ELBOW", "RIGHT_ELBOW",
                         "LEFT_WRIST", "RIGHT_WRIST"]:
                row[f"{name}_X"] = None
                row[f"{name}_Y"] = None
                row[f"{name}_Z"] = None

        # ---- Left hand landmarks ----
        if results.left_hand_landmarks:
            for i, lm in enumerate(results.left_hand_landmarks.landmark):
                row[f"LEFT_HAND_{i}_X"] = lm.x
                row[f"LEFT_HAND_{i}_Y"] = lm.y
                row[f"LEFT_HAND_{i}_Z"] = lm.z
        else:
            for i in range(21):
                row[f"LEFT_HAND_{i}_X"] = None
                row[f"LEFT_HAND_{i}_Y"] = None
                row[f"LEFT_HAND_{i}_Z"] = None

        # ---- Right hand landmarks ----
        if results.right_hand_landmarks:
            for i, lm in enumerate(results.right_hand_landmarks.landmark):
                row[f"RIGHT_HAND_{i}_X"] = lm.x
                row[f"RIGHT_HAND_{i}_Y"] = lm.y
                row[f"RIGHT_HAND_{i}_Z"] = lm.z
        else:
            for i in range(21):
                row[f"RIGHT_HAND_{i}_X"] = None
                row[f"RIGHT_HAND_{i}_Y"] = None
                row[f"RIGHT_HAND_{i}_Z"] = None

        all_data.append(row)

    # Save all landmarks to CSV
    df = pd.DataFrame(all_data)
    df.to_csv(output_csv, index=False)
    print(f"✅ Saved landmarks to {output_csv}")

    holistic.close()

# ------------------------------
# 🔹 HOW TO USE
# ------------------------------
# Just change this path to your frames folder
frames_dir = r"D:\archive\frames_dataset\thick\MVI_9745"
extract_landmarks_from_frames(frames_dir)
