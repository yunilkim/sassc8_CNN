# 전이학습 모델 가중치
from torchvision.models import resnet34, ResNet34_Weights

def get_resnet_model():
    model = resnet34(weights = ResNet34_Weights.DEFAULT)
    # 모델의 기억을 일부 동결, 일부 학습용으로 비워놓음
    # features 파트 가중치는 '학습 불가' 동결,
    # classifier 만 수정
    for params in model.parameters():
        # 전체 가중치에 대해 동결
        params.requires_grad = False

    # 분류기(fc)만 동결 해제
    for params in model.fc.parameters():
        params.requires_grad = True

    return model