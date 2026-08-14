from ultralytics import YOLO

def yolo_train():
    # model = YOLO()

    yaml_path = r'./yolo_setting.yaml'

    # YOLO 훈련
    result = YOLO('yolov8n.pt').train(data=yaml_path,
                        epochs=100,
                        imgsz=640,
                        batch=16,
                        save=True,
                        device='cuda',
                        plots=True,
                        name='peach_train01'
                    )

    print('finish')