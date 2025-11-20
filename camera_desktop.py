import cv2
import math
from ultralytics import YOLO
import winsound

class Camera:
    def __init__(self):
        # Initialize webcam
        self.cap = cv2.VideoCapture(0)
        self.cap.set(3, 640)
        self.cap.set(4, 480)
        # Load YOLO model
        self.model = YOLO("best.pt")
        self.classNames = ["without_mask", "with_mask", "mask_weared_incorrect"]

    def get_frame(self):
        # Read frame from webcam
        success, img = self.cap.read()
        if not success:
            return None

        # Run YOLO model on the frame
        results = self.model(img, stream=True)

        # Process the results (draw bounding boxes and add class names)
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)  # convert to int values

                # Draw bounding box
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)

                # Confidence
                confidence = math.ceil((box.conf[0] * 100)) / 100
                print("Confidence --->", confidence)

                # Class name
                cls = int(box.cls[0])
                print("Class name --->", self.classNames[cls])
                if self.classNames[cls] == 'without_mask' or self.classNames[cls] == 'mask_weared_incorrect':
                    winsound.Beep(1000, 500) 

                # Add text for class name
                org = [x1, y1]
                font = cv2.FONT_HERSHEY_SIMPLEX
                fontScale = 1
                color = (255, 0, 0)
                thickness = 2
                cv2.putText(img, self.classNames[cls], org, font, fontScale, color, thickness)

        # Encode frame as JPEG
        _, jpeg = cv2.imencode('.jpg', img)
        return jpeg.tobytes()

    def __del__(self):
        # Release the video capture object when the camera is no longer needed
        self.cap.release()
