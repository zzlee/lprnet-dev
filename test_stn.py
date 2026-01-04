import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
import sys;
from model import *
from dataset import *

def test_stn_visualization(model_path, image_path):
	# 1. 設置裝置
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	# 2. 初始化模型並載入權重
	# 註：請確保 STN_LPRNet 類別已在上下文中定義
	model = STN_LPRNet(class_num=len(CHARS))
	checkpoint = torch.load(model_path, map_location=device)
	if 'model_state_dict' in checkpoint:
		model.load_state_dict(checkpoint['model_state_dict'])
	else:
		model.load_state_dict(checkpoint)
	model.to(device)
	model.eval()

	# 3. 影像預處理
	transform = transforms.Compose([
		transforms.Resize((24, 94)),
		transforms.ToTensor(),
		transforms.Normalize((0.5,), (0.5,))
	])

	# 讀取原始圖
	orig_img = Image.open(image_path).convert('RGB')
	input_tensor = transform(orig_img).unsqueeze(0).to(device)

	# 4. 提取 STN 輸出
	with torch.no_grad():
		# 我們直接呼叫 model.stn 模組
		stn_output = model.stn(input_tensor)

	# 5. 將 Tensor 轉回可顯示的影像格式
	def tensor_to_np(tensor):
		img = tensor.cpu().squeeze().numpy()
		img = img.transpose(1, 2, 0) # CHW -> HWC
		img = (img * 0.5 + 0.5) * 255 # 反正規化
		return img.astype(np.uint8)

	input_img_np = tensor_to_np(input_tensor)
	stn_img_np = tensor_to_np(stn_output)

	# 6. 使用 Matplotlib 併排顯示
	plt.figure(figsize=(12, 5))

	plt.subplot(1, 2, 1)
	plt.title("Original Input (Distorted)")
	plt.imshow(input_img_np)
	plt.axis('off')

	plt.subplot(1, 2, 2)
	plt.title("STN Corrected Output")
	plt.imshow(stn_img_np)
	plt.axis('off')

	plt.tight_layout()
	plt.show()

	# 儲存結果以便檢查
	cv2.imwrite("stn_comparison.jpg", cv2.cvtColor(np.hstack((input_img_np, stn_img_np)), cv2.COLOR_RGB2BGR))
	print("對比圖已儲存為 stn_comparison.jpg")

# 執行測試
test_stn_visualization("lprnet_best.pth", sys.argv[1])