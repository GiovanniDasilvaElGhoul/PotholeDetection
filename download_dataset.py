from roboflow import Roboflow

API_KEY = "w7Ae7q14JTcO4NHTlwWQ"  # keep your real key here

rf = Roboflow(api_key=API_KEY)
project = rf.workspace("pothole-vsmtu").project("potholes-and-roads-instance-segmentation")

# Use version 5
version = project.version(5)

# Download in YOLOv11 segmentation format
dataset = version.download("yolov11")

print(f"\n✅ Dataset downloaded to: {dataset.location}")