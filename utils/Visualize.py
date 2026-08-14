import os
import cv2
import matplotlib.pyplot as plt

def draw_plot(history, save_path=r'./result/result.jpg'):
    # 히스토리의 길이를 체크
    # 히스토리 안 -> train_acc, train_loss, valid_acc, valid_loss
    epochs = range(1, len(history['train_acc'])+1)

    # 왼쪽 -> loss, 오른쪽 -> acc
    fig, ax = plt.subplots(1, 2,  figsize=(14, 6))

    ax[0].plot(epochs, history['train_loss'], label='TR_loss')
    ax[0].plot(epochs, history['valid_loss'], label='VR_loss')
    ax[0].legend()
    ax[0].set_title('Loss')

    ax[1].plot(epochs, history['train_acc'], label='TR_acc')
    ax[1].plot(epochs, history['valid_acc'], label='VR_acc')
    ax[1].legend()
    ax[1].set_title('ACC(%)')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)
        print(f'save complite : {save_path}')

# 이미지에 라벨 위치 표시 시각화
def show_yolo_label(image_file, txt_file):
    image = cv2.imread(image_file)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_h, image_w = image.shape[:2]

    with open(txt_file, 'r', encoding='utf-8') as f:
        for l in f:
            label, cx, cy, w, h = l.strip().split()
            # print(label, cx, cy, w, h)
            cx, cy, w, h = float(cx), float(cy), float(w), float(h)

            x1 = int((cx - (w/2)) * image_w)
            y1 = int((cy - (h/2)) * image_h)
            x2 = int((cx + (w/2)) * image_w)
            y2 = int((cy + (h/2)) * image_h)

            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 3)
    plt.imshow(image)
    plt.show()