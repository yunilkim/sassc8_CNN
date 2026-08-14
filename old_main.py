import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

import matplotlib.pyplot as plt

from utils.DataLoader import get_dataloader
from utils.Visualize import draw_plot
from models.vgg import get_model
from models.resnet_pre import get_resnet_model
from train import train_one_epoch
from eval import evaluate

def run_epochs(model, history, EPOCHS=10):
    # gpu 사용
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    # 에포크마다 train_one_epoch 랑 eval 함수를 돌림
    # 오차함수, 최적화 함수, 히스토리 딕셔너리 추가
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters())

    best_acc = 0.0
    progress_bar = tqdm(range(1, EPOCHS+1))

    for e in progress_bar:
        # 평균 loss, 맞춘 비율 %
        # model, loader, criterion, optimizer, device
        train_loss, train_acc = train_one_epoch(model,
                                                train_loader,
                                                criterion=criterion,
                                                optimizer=optimizer,
                                                device=device)

        valid_loss, valid_acc = evaluate(model,
                                            valid_loader,
                                            criterion=criterion,
                                            optimizer=optimizer,
                                            device=device)

        history['train_loss'].append(train_loss)
        history['valid_loss'].append(valid_loss)
        history['train_acc'].append(train_acc)
        history['valid_acc'].append(valid_acc)
        progress_bar.set_postfix({'train_loss:': f'{train_loss:.2f}',
                                    'train_acc:': f'{train_acc:.2f}',
                                    'valid_loss:': f'{valid_loss:.2f}',
                                    'valid_acc:': f'{valid_acc:.2f}'})

        if valid_acc > best_acc:
            best_acc = valid_acc
            save_path = f'./pth/CIFAR10_ResNet_{e}epoch_{valid_acc:.2f}.pth'
            torch.save(model.state_dict(), save_path)

            tqdm.write(f'best record. {e} epoch => {valid_acc:.2f}')
        # print(f'success {e+1}')

    return history

if __name__ == "__main__":
    # print(torch.cuda.is_available())
    # 데이터 로딩 함수
    train_loader, valid_loader = get_dataloader()
    images, labels = next(iter(train_loader))
    print(labels)

    model = get_resnet_model()
    print(model)
    # # vgg11 모델과 가중치를 로딩하는 함수
    # model = get_model()

    history = {'train_loss':[], 'train_acc':[], 'valid_loss':[], 'valid_acc':[]}
    model_history = run_epochs(model, history, EPOCHS=5)
    draw_plot(model_history, save_path=r'./result/result.jpg')
# 전처리
# 데이터셋로드
# 훈련(def train)
# 검증(def evaluate)
# 시각화