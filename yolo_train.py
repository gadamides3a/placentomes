from ultralytics import YOLO

model = YOLO('yolo11x.pt')  # load pretrained YOLO model

if __name__ == '__main__':
    model.train(data='./yolodata.yaml', epochs=500, imgsz=384)
