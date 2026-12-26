import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")   # downloads on first run

# 0 = person, 32 = sports ball
for result in model.track("game.mp4", stream=True, classes=[0, 32]):
    cv2.imshow("Tracking", result.plot())
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cv2.destroyAllWindows()