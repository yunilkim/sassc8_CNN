# 딥러닝 시퀀스
# 1. 데이터 로드
# 2. 데이터 정제(preprocessing)
# 3. 알고리즘 선택
# 4. 훈련
# 5. 검증
# 6. 평가
# 7. 배포
import os, json
import matplotlib.pyplot as plt
import cv2
import re
import shutil
from ultralytics import YOLO
from models.yolo import yolo_train
from models.faster_rcnn import load_model, train, evaluate

from utils.Visualize import show_yolo_label
import Preprocessing.yolo_prepocessing as yolo_pre

# 생성 구조 (Ultralytics 표준):
#   Data/PeachDataset/yolo_dataset/
#     images/train/*.jpg
#     images/valid/*.jpg
#     labels/train/*.txt
#     labels/valid/*.txt


if __name__ == "__main__":
    # base_dir = r'./Data/PeachDataset/YoloDataset'
    # sample_label_path = r'C:\Leacture\DL\sassc8_CNN\Data\PeachDataset\peach_label\A220120XX_10306.json'

    # image_folder = r'./Data/PeachDataset/peach_image'
    # label_folder = r'./Data/PeachDataset/peach_label'
    # create_yolo_label(label_folder)

    # image_file = r'./Data/PeachDataset/peach_image/train/A220120XX_10317.jpg'
    # txt_file = r'./Data/PeachDataset/peach_label/yolo_txt_label/A220120XX_10317.txt'
    # show_yolo_label(image_file, txt_file)

    # src_folder = rf'./Data/PeachDataset/peach_image/'
    # destination_folder = rf'./data/peachdataset/yolodataset/images/'
    # files = yolo_pre.move_datas(src_folder, destination_folder)

    # get_folder = r'./Data/PeachDataset/peach_label/yolo_txt_label'
    # target_folder = r'./Data/PeachDataset/YoloDataset/labels'
    # in_names = ['train', 'valid']
    # yolo_pre.move_label_dates(get_folder, destination_folder, in_names)

    # 머신러닝 객체 생성 -> 훈련 -> 예측 -> 평가
    # YOLO 라이브러리 세팅(pip)
    
    # YOLO 훈련
    # yolo_train()

    # YOLO 평가
    # source = r'./Data/PeachDataset/YoloDataset/images/test/NR_Press_Details_07-4.png' # 복숭아 이미지

    # model = YOLO('./runs/detect/peach_train01-5/weights/best.pt')
    # model.predict(source=source,
    #                 device = 'cuda',
    #                 save=True)

    pass
