import os, json, random, shutil
from PIL import Image

import torch
from torch.utils.data import Dataset, dataloader
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, random_split


NUTS_CATEGORY_MAP = {
    208: 1,   # 도토리
    209: 2,   # 밤
    210: 3,   # 은행
    211: 4,   # 피칸
    212: 5,   # 호박씨
    213: 6,   # 마카다미아
    214: 7,   # 브라질너트
    215: 8,   # 잣
    216: 9,   # 호두
    217: 10,  # 해바라기씨
    218: 11,  # 밤송이
    219: 12,  # 아몬드
    220: 13,  # 피스타치오
    221: 14,  # 땅콩
    222: 15,  # 캐슈넛
}

NUTS_CLASS_NAMES = {v: k_name for k_name, v in {
    '도토리': 1, '밤': 2, '은행': 3, '피칸': 4, '호박씨': 5,
    '마카다미아': 6, '브라질너트': 7, '잣': 8, '호두': 9, '해바라기씨': 10,
    '밤송이': 11, '아몬드': 12, '피스타치오': 13, '땅콩': 14, '캐슈넛': 15,
}.items()}


# 모델 -> 전처리 ""
class NutDataset(Dataset):
    # 데이터셋을 만들 때 필요한 핵심 정보 : 이미지, 라벨 폴더의 경로 / 트랜스폼
    # transforms=None / transforms 값을 주지 않았을때는 None이 디폴트
    def __init__(self, image_dir, label_dir):
        self.image_dir = image_dir
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5), (0.5))
        ])
        self.label_dir = label_dir
        self.samples = []

        self.extract_label_data(self.label_dir)

    def __len__(self):
        # 데이터가 있는 위치의 파일 개수 변환 -> 한개의 이미지에 여러개의 라벨 존재 가능
        # 라벨의 개수를 데이터 개수라고 보는 것이 맞다.
        return len(self.samples)

    # 이미지-라벨 쌍 반환
    def __getitem__(self, index):
        # self.samples 안에 이미지, 라벨 전부 존재
        sample = self.samples[index]

        # 이미지
        image = Image.open(sample['img_path']).convert('RGB')

        # 라벨 -> bbox, cls(어떤 오브젝트인지)
        boxes = torch.tensor(sample['boxes'], dtype=torch.float32)
        cls = torch.tensor(sample['labels'], dtype=torch.int64)

        # boxes = [x1, y1, x2, y2] # 이런형태

        # faster rcnn
        target = {
            'boxes' : boxes,
            'labels' : cls,
            'image_id' : torch.tensor([index]),
            'area' : (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            'iscrowd' : torch.zeros(len(cls))
        }
        if self.transform is not None:                                               
            image = self.transform(image)                                            
        else:                                                                        
            image = transforms.ToTensor()(image)
        # image = self.transform(image)

        return image, target

    def extract_label_data(self, label_dir):
        for f in sorted(os.listdir(label_dir)):
            if not f.endswith('.json'):
                continue

            file_path = os.path.join(label_dir, f) 
            with open(file_path, 'r', encoding='utf-8') as rf:
                data = json.load(rf)

            file_name = data['images'][0]['file_name']
            image_path = os.path.join(self.image_dir, file_name)
            boxes, labels =  [], []
            for ann in data['annotations']:
                x, y, w, h = ann['bbox']
                x1, y1 = x, y
                x2, y2 = x+w, y+h

                if x2 <= x1 or y2 < y1:
                    continue

                label = NUTS_CATEGORY_MAP.get(ann['category_id'])
                if label is None:
                    continue

                boxes.append([x1, y1, x2, y2])
                labels.append(label)

            if not boxes:
                continue

            self.samples.append({
                'img_path' : image_path,
                'boxes' : boxes,
                'labels' : labels
            })
            # print(self.samples)

# image와 label 폴더 위치를 주면 일정 비율로 쪼개서 train_image, train_lanel, valid_image, valid_label
def copy_split_files(file_list, image_dir, label_dir, out_image_dir, out_label_dir):

    if not os.path.exists(out_image_dir):                                           
        os.makedirs(out_image_dir, exist_ok=True)  

    if not os.path.exists(out_label_dir):                                           
        os.makedirs(out_label_dir, exist_ok=True)  

    for f in file_list:
        filename = os.path.splitext(f)[0] + '.jpg'

        src_img = os.path.join(image_dir, filename)
        if os.path.exists(src_img):
            shutil.copy2(src_img, os.path.join(out_image_dir, filename))
            # print(f'{src_img}를 {os.path.join(out_image_dir, f)}로')

        src_lab = os.path.join(label_dir, f)
        if os.path.exists(src_lab):
            shutil.copy2(src_lab, os.path.join(out_label_dir, f))
            # print(f'{src_lab}를 {os.path.join(out_label_dir, f)}로')

def split_json_files(label_dir, ratio=0.8, seed=42):
    file_list = sorted([f for f in os.listdir(label_dir) if f.endswith('.json')])

    random.seed(seed)
    random.shuffle(file_list)

    split = int(len(file_list) * ratio)
    return file_list[:split], file_list[:split]

def get_nuts_dataloader(image_dir, label_dir):
    '''
    Nuts 이미지와 라벨을 바탕으로 train_image, train_label,
    valid_image, valid_label을 추출
    앞서 정의한 copy_split_files와 split_json_files를 사용하기 위한 함수
    '''
    train_path = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\train'
    valid_path = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\valid'

    if not os.path.exists(train_path):                                           
        os.makedirs(train_path, exist_ok=True)  

    if not os.path.exists(valid_path):                                           
        os.makedirs(valid_path, exist_ok=True)  
    train_image = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\train\image'
    train_label = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\train\label'
    valid_image = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\valid\image'
    valid_label = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\valid\label'

    train_files, valid_files = split_json_files(label_dir, ratio=0.8, seed=42)

    copy_split_files(train_files, image_dir, label_dir, train_image, train_label)
    copy_split_files(valid_files, image_dir, label_dir, valid_image, valid_label)

    train_ds = NutDataset(train_image, train_label)
    valid_ds = NutDataset(valid_image, valid_label)

    train_loader = DataLoader(train_ds,
                                batch_size=2,
                                shuffle=True,
                                num_workers=0,
                                collate_fn=collate_fn)

    valid_loader = DataLoader(valid_ds,
                                batch_size=2,
                                shuffle=True,
                                num_workers=0,
                                collate_fn=collate_fn)

    return train_loader, valid_loader

# 배치별로 데이터를 묶음 -> ObjectDetection에서 하나의 이미지에 여러개의 객체가 있을때 묶어주는 역할
# Pytorch model zoo의 faster rcnn 쓸 때는 필수
def collate_fn(batch):
    return tuple(zip(*batch))

if __name__ == '__main__':

    image_dir = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\images'
    label_dir = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\labels'
    # trans = None
    
    # nuts = NutDataset(image_dir=image_dir, label_dir=label_dir, transforms=trans)
    # print(nuts.samples)
    out_image_dir = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\sample_images'
    out_label_dir = r'C:\Leacture\DL\sassc8_CNN\Data\NutsDataset\sample_labels'

    file_list = sorted([f for f in os.listdir(label_dir) if f.endswith('.json')])
    copy_split_files(file_list, image_dir, label_dir, out_image_dir, out_label_dir)