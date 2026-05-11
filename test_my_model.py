from ultralytics import YOLO

# Load YOUR trained model (NOT the generic one anymore!)
model = YOLO("runs/segment/runs/segment/pothole_run1-5/weights/best.pt")

# Test on the pothole image from Phase 1
results = model("image6.jpg", conf=0.25)  # lower confidence = more detections shown

# Show and save
results[0].show()
results[0].save(filename="my_model_result.jpg")

# Print what it found
print("\n--- Detections ---")
for box in results[0].boxes:
    cls_id = int(box.cls[0])
    conf = float(box.conf[0])
    print(f"Found: {model.names[cls_id]} (confidence: {conf:.2f})")