import cv2
import mediapipe as mp
import os
import glob
import csv

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5)
mp_draw = mp.solutions.drawing_utils


def extract_hand_landmarks_from_frame(frame):
    """
    Extracts 21 hand landmarks (x,y,z) for each detected hand in a frame.
    Returns a list with landmark coordinates (or None if no hands detected).
    """
    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    frame_landmarks = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            single_hand = []
            for lm in hand_landmarks.landmark:
                single_hand.extend([lm.x, lm.y, lm.z])  # Flatten x,y,z
            frame_landmarks.append(single_hand)
    
    return frame_landmarks  # [[hand1], [hand2]]


def process_frames(input_frames_dir, output_csv):
    """
    Processes all frames in a folder and saves hand landmarks into CSV.
    """
    frame_files = sorted(glob.glob(os.path.join(input_frames_dir, "*.jpg")))

    if not frame_files:
        print(f"❌ No frames found in {input_frames_dir}")
        return

    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)

        # Write header (2 hands × 21 landmarks × 3 coords)
        header = []
        for hand in ["Left", "Right"]:
            for i in range(21):
                header.extend([f"{hand}_x{i}", f"{hand}_y{i}", f"{hand}_z{i}"])
        writer.writerow(header)

        for frame_file in frame_files:
            frame = cv2.imread(frame_file)
            landmarks = extract_hand_landmarks_from_frame(frame)

            # Initialize row with NaNs
            row = [None] * (21*3*2)

            if landmarks:
                for h, hand in enumerate(landmarks):  # h = 0 or 1
                    start_idx = h * 21 * 3
                    row[start_idx:start_idx+len(hand)] = hand

            writer.writerow(row)

    print(f"✅ Saved hand landmarks to {output_csv}")


def process_all_videos_frames(frames_root, output_root):
    """
    Processes all extracted frames (for each video) and saves CSVs.
    """
    frame_dirs = [d for d, _, _ in os.walk(frames_root) if d != frames_root]

    for frame_dir in frame_dirs:
        rel_path = os.path.relpath(frame_dir, frames_root)
        output_csv = os.path.join(output_root, rel_path + ".csv")

        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        process_frames(frame_dir, output_csv)


# ---------------- Example Usage ----------------
# Path to extracted frames (output from your previous script)
frames_root = "frames_dataset/thick"

# Path where landmark CSVs will be saved
landmarks_output_root = "landmarks_dataset/thick"

process_all_videos_frames(frames_root, landmarks_output_root)
