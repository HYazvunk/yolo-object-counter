"""
Problem tanimi: YOLOv8 ile videodaki insanlarin saga mi sola mi gittigini sayma.

data: https://www.kaggle.com/datasets/khitthanhnguynphan/crowduit
"""

import cv2
import numpy as np
from ultralytics import YOLO


def run():
    model = YOLO("yolov8n.pt")
    cap   = cv2.VideoCapture("2.mp4")

    success, frame = cap.read()
    if not success:
        exit("Video acilamadi")

    frame = cv2.resize(frame, (0, 0), fx=0.6, fy=0.6)
    frame_height, frame_width = frame.shape[:2]

    # ekranin ortasina dikey sayim cizgisi
    line_x = int(frame_width * 0.5)

    # sayaclar
    giren  = 0
    cikan  = 0
    counted_ids  = set()
    person_last_x = {}

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame   = cv2.resize(frame, (0, 0), fx=0.6, fy=0.6)
        results = model.track(frame, persist=True, stream=False,
                              conf=0.25, iou=0.3, tracker="bytetrack.yaml")

        if results[0].boxes.id is not None:
            ids     = results[0].boxes.id.int().tolist()
            classes = results[0].boxes.cls.int().tolist()
            xyxy    = results[0].boxes.xyxy

            for i, box in enumerate(xyxy):
                if model.names[classes[i]] != "person":
                    continue  # sadece insanlari al

                track_id = ids[i]
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                previous_x = person_last_x.get(track_id)
                person_last_x[track_id] = cx

                if previous_x is not None and track_id not in counted_ids:
                    # sagdan sola gecenler (cikan)
                    if previous_x > line_x >= cx:
                        cikan += 1
                        counted_ids.add(track_id)
                    # soldan saga gecenler (giren)
                    elif previous_x < line_x <= cx:
                        giren += 1
                        counted_ids.add(track_id)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{track_id}",
                            (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)

        # dikey ayrim cizgisi ve sayaclar
        cv2.line(frame, (line_x, 0), (line_x, frame_height), (0, 0, 255), 2)
        cv2.putText(frame, f"Giren (saga): {giren}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Cikan (sola): {cikan}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Insan Yon Takibi", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()