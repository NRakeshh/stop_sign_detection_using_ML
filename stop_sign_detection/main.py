from ultralytics import YOLO
import cv2
import math
import time
import uuid

cap = cv2.VideoCapture(0)

model = YOLO("yolov8n.pt")
capture_interval = 1
last_capture_time = time.time()
frame_count = 0
session_id = uuid.uuid4().hex

while True:
    success, img = cap.read()
    if not success:
        print("Unable to read from the webcam.")
        break

    results = model(img, stream=True)
    detected_object = False

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            confidence = math.ceil((box.conf[0]*100))/100
            print("Confidence --->",confidence)

            cls = int(box.cls[0])
            class_name = model.names[cls]
            print("Class name -->", class_name)

            org = [x1, y1]
            font = cv2.FONT_HERSHEY_SIMPLEX
            fontScale = 1
            color = (255, 0, 0)
            thickness = 2
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.putText(img, class_name, org, font, fontScale, color, thickness)
            detected_object = True

    if detected_object and time.time() - last_capture_time >= capture_interval:
        frame_count += 1
        capture_name = f"captured_frame_{session_id}_{frame_count}.jpg"
        if cv2.imwrite(capture_name, img):
            print(f"Frame captured: {capture_name}")
            last_capture_time = time.time()
        else:
            print(f"Unable to save frame: {capture_name}")

    cv2.imshow('Webcam', img)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()