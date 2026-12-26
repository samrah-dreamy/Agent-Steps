import json

from ultralytics import YOLO

model = YOLO("yolov8n.pt")

results = model("C:\\Users\\saminshahbazi\\Downloads\\bus.jpg")
detections = []

for result in results:
    for box in result.boxes:

        class_id = int(box.cls.item())

        label = model.names[class_id]

        confidence = float(box.conf.item())

        coordinates = box.xyxy[0].tolist()

        detection = {
            "label": label,
            "confidence": confidence,
            "box": coordinates
        }

        detections.append(detection)

print(json.dumps(detections, indent=4))


# for result in results:
#     print(model.names)
#     print(model.names[5])
#     # print(result.boxes)
# for result in results:
#     for box in result.boxes:
#         print(box.cls)
#         print(box.conf)
#         print(box.xyxy)
#         print("----------------")
# for result in results:
#     for box in result.boxes:
#
#         class_id = int(box.cls.item())
#
#         label = model.names[class_id]
#
#         confidence = float(box.conf.item())
#
#         coordinates = box.xyxy[0].tolist()
#
#         print(label)
#         print(confidence)
#         print(coordinates)
#         print("----------------")