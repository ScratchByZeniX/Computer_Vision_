from google.colab import files
import os
from ultralytics import YOLO
import glob
from IPython.display import HTML
from base64 import b64encode

# 1. Upload your video file
print("Please select and upload your video file:")
uploaded = files.upload()

if uploaded:
    # Get the uploaded video filename
    custom_video_path = list(uploaded.keys())[0]
    full_video_path = os.path.abspath(custom_video_path)
    print(f"\nUploaded: {full_video_path}")

    # 2. Run YOLO Tracking
    print("\nRunning YOLO tracker on your video...")
    model = YOLO("yolov8n.pt")

    # Track objects and save results
    results = model.track(
        source=full_video_path,
        tracker="bytetrack.yaml",
        persist=True,
        save=True
    )

    # Find the newly created track directory (typically the latest runs/detect/track*)
    run_dirs = sorted(glob.glob("/content/runs/detect/track*"))
    if run_dirs:
        latest_track_dir = run_dirs[-1]
        tracked_videos = glob.glob(os.path.join(latest_track_dir, "*"))

        if tracked_videos:
            output_video = tracked_videos[0]
            print(f"\nTracking completed! Output saved to: {output_video}")

            # 3. Convert and display video
            display_path = output_video
            if output_video.endswith(".avi"):
                display_path = output_video.replace(".avi", "_display.mp4")
                print("Converting video format for browser playback...")
                !ffmpeg -y -i "{output_video}" -vcodec libx264 -f mp4 "{display_path}" -loglevel quiet

            # Embed to display
            mp4_data = open(display_path, 'rb').read()
            data_url = "data:video/mp4;base64," + b64encode(mp4_data).decode()
            display(HTML(f"""
            <h3>Processed Video:</h3>
            <video width=640 controls>
                  <source src="{data_url}" type="video/mp4">
            </video>
            """))
        else:
            print("Could not locate the processed video file inside the runs folder.")
    else:
        print("No tracking runs directories found.")
else:
    print("No file was uploaded.")dvvv
