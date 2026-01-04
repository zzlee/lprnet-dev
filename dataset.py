import os
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# 根據台灣車牌定義字典 (與合成腳本一致)
CHARS = ['blank', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
		 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M',
		 'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

CHARS_DICT = {char: i for i, char in enumerate(CHARS)}

class LPRDataset(Dataset):
	def __init__(self, img_dir, transform=None):
		self.img_dir = img_dir
		self.img_paths = [os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith('.jpg')]
		self.transform = transform

	def __len__(self):
		return len(self.img_paths)

	def __getitem__(self, idx):
		path = self.img_paths[idx]
		# 從檔名解析標籤：ABC1234_0.jpg -> ABC1234
		filename = os.path.basename(path)
		label_str = filename.split('_')[0]

		# 將字串轉為數字索引序列
		label = [CHARS_DICT[c] for c in label_str if c in CHARS_DICT]

		# 讀取影像並轉為 RGB
		image = cv2.imread(path)
		image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

		if self.transform:
			image = self.transform(image)

		return image, torch.IntTensor(label), len(label)
