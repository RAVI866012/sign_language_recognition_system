import cv2
import os
import glob

def extract_frames(video_path, output_dir):
    """
    Extracts frames from a video and saves them as images.
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Error: Cannot open video {video_path}")
        return

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:  # End of video
            break

        # Save frame as jpg
        frame_filename = os.path.join(output_dir, f"frame_{frame_count:04d}.jpg")
        cv2.imwrite(frame_filename, frame)
        frame_count += 1

    cap.release()
    print(f"✅ Extracted {frame_count} frames from {video_path} → {output_dir}")


def process_all_videos(input_dir, output_root):
    """
    Loops through all videos in input_dir and extracts frames
    while maintaining folder structure.
    """
    video_extensions = ["*.mp4", "*.MP4", "*.avi", "*.AVI", "*.mov", "*.MOV"]

    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(input_dir, "**", ext), recursive=True))

    if not video_files:
        print("❌ No video files found!")
        return

    for video in video_files:
        # Keep relative folder structure
        rel_path = os.path.relpath(video, input_dir)
        video_name = os.path.splitext(rel_path)[0]  

        # Create output folder for frames
        output_dir = os.path.join(output_root, video_name)
        extract_frames(video, output_dir)


# ---------------- Example Usage ----------------
# Folder where your dataset videos are stored
input_videos_dir = r"D:\archive\Dataset\Adjectives_2of8\Adjectives\22. loose"

# Where to save extracted frames
output_frames_dir = "frames_dataset/loose"

process_all_videos(input_videos_dir, output_frames_dir)
