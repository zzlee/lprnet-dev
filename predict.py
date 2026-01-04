import torch
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
from model import *
from dataset import *
import sys, time, random;

# 1. 定義字元字典 (必須與訓練時完全一致)
CHARS = ['blank', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
     'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M',
     'N', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

class LPRPredictor:
  def __init__(self, model_path, device=None):
    self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化模型架構
    self.model = STN_LPRNet(class_num=len(CHARS))

    # 載入權重
    checkpoint = torch.load(model_path, map_location=self.device)
    if 'model_state_dict' in checkpoint:
      self.model.load_state_dict(checkpoint['model_state_dict'])
    else:
      self.model.load_state_dict(checkpoint) # 處理直接存 state_dict 的情況

    self.model.to(self.device)
    self.model.eval()

    # 定義影像預處理
    self.transform = transforms.Compose([
      transforms.Resize((24, 94)),
      transforms.ToTensor(),
      transforms.Normalize((0.5,), (0.5,))
    ])

  def decode_ctc(self, preds):
    """CTC 貪婪解碼：移除重複字元與空白標籤"""
    res = []
    for i in range(len(preds)):
      if preds[i] != 0: # 0 是 blank
        if i == 0 or preds[i] != preds[i-1]:
          res.append(CHARS[preds[i]])
    return "".join(res)

  def predict(self, image_path):
    # 讀取影像
    img = Image.open(image_path).convert('RGB')
    img_tensor = self.transform(img).unsqueeze(0).to(self.device)

    with torch.no_grad():
      # 取得模型輸出 [1, Class, TimeSteps]
      logits = self.model(img_tensor)

      # 取得機率最高的索引
      preds = logits.argmax(1).squeeze().cpu().numpy()

      # 解碼
      plate_number = self.decode_ctc(preds)

      # (進階) 取得信心度：對機率維度做 Softmax 後取平均
      probs = torch.softmax(logits, dim=1)
      conf = probs.max(1)[0].mean().item()

      return plate_number, conf

# --- 執行範例 ---
if __name__ == "__main__":
  # 請確保腳本能存取到之前定義的 STN_LPRNet 類別
  predictor = LPRPredictor(model_path="lprnet_best.pth")

  img_dir = sys.argv[1];

  # 隨機選擇一個檔案
  all_files = [f for f in os.listdir(img_dir) if f.endswith('.jpg')]
  if all_files:
    random_file_name = random.choice(all_files)
    test_image = os.path.join(img_dir, random_file_name)
    print(f"隨機選擇的檔案: {random_file_name}")

    start_time = time.time()
    result, confidence = predictor.predict(test_image)
    duration = time.time() - start_time

    print("-" * 30)
    print(f"辨識結果: {result}")
    print(f"信心程度: {confidence:.2%}")
    print(f"耗時: {duration:.4f}s")
    print("-" * 30)
  else:
    print("資料夾中沒有任何 JPG 檔案。")
