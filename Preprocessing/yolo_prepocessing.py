import json
import os
import re
import shutil

# json 파일 기준으로 라벨 추출
def label_from_json(data_list):
    # i=> 한 개의 라벨
    #'Code Name': 'A220120XX_10337.jpg' -> .을 기준으로 나눠서 앞부분 가져옴 -> A220120XX_10337
    filename = data_list['Code Name']

    #너비, 높이 추출
    w = data_list['W']
    h = data_list['H']

    #x, y 센터 포인트
    x, y = data_list['Point(x,y)'].split(',')

    w = float(w)
    h = float(h)
    x = float(x)
    y = float(y)

    # print(f'{filename}에서 추출된 대상 : {x}, {y}, {w}, {h}')
    return x, y, w, h, filename

# txt 파일 기준으로 라벨 추출
def label_from_text(sample_path):
    with open(sample_path, 'r') as f:
        lines = f.readlines()
        words = []
        for line in lines:
            # 공백제거
            # data_dict = json.loads(line)
            # print(data_dict)
            parts = line.strip().split()
            words.append([re.sub(r'[^a-zA-Z0-9.]','', x) for x in parts])

        Width, Height = 0, 0
        point_x, point_y = 0, 0
        for w in words:
            if 'W' in w:
                Width = w[1]

            if 'H' in w:
                Height = w[1]

            if 'Pointx,y' in w:
                point_x, point_y = w[1].split(',')[0], w[1].split(',')[1]

            if 'Code' in w:
                path = w[2]
            
            print(Width, Height, point_x, point_y)
            # print(parts)

def create_yolo_label(label_folder):
    json_list = [os.path.join(label_folder, x) for x in os.listdir(label_folder) if 'json' in x]

    for i in range(len(json_list)):
        lines = []
        with open(json_list[i], 'r', encoding='utf-8') as f:
            data_list = json.load(f)

            for data in data_list:
                x, y, w, h, filename = label_from_json(data)

                # text 파일로 변환
                lines.append(f'0    {x}     {y}     {w}     {h}\n')

            out_path = os.path.join(label_folder, 'yolo_txt_label')
            if not os.path.exists(out_path):
                os.mkdir(out_path)

            txt_path = os.path.join(out_path, f"{filename.split('.')[0]}.txt")
            # '파일이름'으로 lines 리스트를 txt파일로 저장
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.writelines(lines)

def create_data_directory(base_dir):
    # base_dir/images_train
    image = os.path.join(base_dir, 'images')
    label = os.path.join(base_dir, 'labels')
    image_train = os.path.join(base_dir, 'images', 'train')
    image_valid = os.path.join(base_dir, 'images', 'valid')
    label_train = os.path.join(base_dir, 'labels', 'train')
    label_valid = os.path.join(base_dir, 'labels', 'valid')

    for p in [image, label, image_train, image_valid, label_train, label_valid]:
        if not os.path.exists(p):
            os.mkdir(p)


def move_datas(src_folder, destination_folder):
    all_list = {}
    folder_list = ['train', 'valid']
    for name in folder_list:
        file_list = []
        image_folder = os.path.join(src_folder, name)

        for i in os.listdir(image_folder):
            file_list.append(os.path.join(image_folder, i))

        all_list[f'{name}_list'] = file_list
        destination = os.path.join(destination_folder, name)

        for i in file_list:
            f = i.split('\\')[-1]

            shutil.copy2(i, os.path.join(destination, f))

    return all_list
        
def move_label_dates(get_folder, destination_folder, target_folder, in_names):
    for name in in_names:
        # file_list = files[f'{name}_list']
        file_list = os.listdir(os.path.join(destination_folder, name))
        get_list = os.listdir(get_folder)
        get_new_list = [x.split('.')[0] for x in get_list]

        for file in file_list:
            full_filename = file.split('\\')[-1]
            filename = full_filename.split('.')[0]
            # print(filename)
            if filename in get_new_list:
                # print(filename)
                shutil.copy2(os.path.join(get_folder, f'{filename}.txt'), os.path.join(target_folder, name))

    for name in in_names:
        search_fd = os.path.join(destination_folder, name)
        # print(search_fd)
        target_fd = os.path.join(target_folder, name)
        # print(target_fd)
        count_list = os.listdir(search_fd)
        target_list = os.listdir(target_fd)
        if len(count_list) == len(target_list):
            print(f'{len(count_list)} {name} same')
        else:
            print(f'origin {len(count_list)}')
            print(f'target {len(target_list)}')
            print(f'{name} fail')
