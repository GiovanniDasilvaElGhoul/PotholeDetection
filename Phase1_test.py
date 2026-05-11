from ultralytics import YOLO

# Load the pretrained YOLO segmentation model
# This will auto-download yolo11n-seg.pt (~6 MB) the first time you run it
model = YOLO("yolo11n-seg.pt")

# Path to your test image
image_path = "image2.jpg"

# Run inference (detection + segmentation)
results = model(image_path)

# Show the result in a popup window with masks and boxes drawn on it
results[0].show()

# Save the result to a file so you can open it later
results[0].save(filename="result.jpg")

# Print what was detected
print("\n--- Detection results ---")
for box in results[0].boxes:
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])
    print(f"Found: {model.names[cls_id]} (confidence: {conf:.2f})")

print("\n✅ Done! Check result.jpg in your project folder.")

##w7Ae7q14JTcO4NHTlwWQ