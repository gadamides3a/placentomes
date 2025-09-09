from ultralytics import YOLO
import cv2
import os

def main():
    model = YOLO('runs/detect/train/weights/best.pt')  # Load trained model
    metrics = model.val(data='yolodata.yaml', split='test', conf=0.5, iou=0.75, augment=True, agnostic_nms=True)  # Evaluate on test set
    print(metrics)

    results = model.predict(
        source='C:/Users/George/Desktop/nnUNet_raw/Dataset016_Placentomes_2classes/yolo/test/images',
        save=True,
        save_txt=True,
        conf=0.5,
        iou=0.75,
        augment=True,
        agnostic_nms=True
    )

    output_dir = 'runs/detect/no_labels'
    os.makedirs(output_dir, exist_ok=True)

    class_colors = {
        0: (0, 255, 0),  # Green for class 0
        1: (0, 0, 255),  # Red for class 1
    }

    for i, result in enumerate(results):
        im = result.orig_img.copy()
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int)  # [x1, y1, x2, y2]

            class_id = int(box.cls[0].item())
            color = class_colors.get(class_id, (255, 255, 255))
            cv2.rectangle(im, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), color, 2)  # green box

        filename = os.path.basename(result.path)
        cv2.imwrite(os.path.join(output_dir, filename), im)

if __name__ == "__main__":
    main()