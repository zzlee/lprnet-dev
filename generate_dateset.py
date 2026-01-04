import cv2
import numpy as np
import random
import os, sys
from PIL import Image, ImageDraw, ImageFont

class TaiwanPlateGenerator:
	def __init__(self, font_path, output_dir="dataset"):
		self.font_path = font_path
		self.output_dir = output_dir
		# 台灣車牌常用字元（排除易混淆的 I, O）
		self.char_list = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
		self.letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
		self.numbers = "0123456789"

		if not os.path.exists(output_dir):
			os.makedirs(output_dir)

	def _random_plate_num(self):
		"""生成隨機台灣 7 碼車牌 (例如 ABC-1234)"""
		prefix = "".join(random.choices(self.letters, k=3))
		suffix = "".join(random.choices(self.numbers, k=4))
		return f"{prefix}{suffix}"

	def _apply_env_effects(self, img):
		"""模擬真實環境：雜訊、模糊、光影"""
		# 1. 隨機調整亮度 (模擬白天/黃昏)
		alpha = random.uniform(0.5, 1.2)
		img = cv2.convertScaleAbs(img, alpha=alpha, beta=0)

		# 2. 隨機模糊 (模擬運動模糊或失焦)
		if random.random() > 0.8:
			k_size = random.choice([3, 5])
			img = cv2.GaussianBlur(img, (k_size, k_size), 0)

		# 3. 隨機雜訊
		if random.random() > 0.8:
			noise = np.random.randint(0, 30, img.shape, dtype='uint8')
			img = cv2.add(img, noise)

		return img

	def _apply_stn_distortion(self, img):
		"""幾何歪斜變換 (訓練 STN 的關鍵)"""
		rows, cols, _ = img.shape
		# 設定原始點
		pts1 = np.float32([[0, 0], [cols, 0], [0, rows], [cols, rows]])

		# 設定隨機偏移量 (模擬相機斜拍)
		d = random.randint(5, 20)
		pts2 = np.float32([
			[random.randint(0, d), random.randint(0, d)],
			[cols - random.randint(0, d), random.randint(0, d)],
			[random.randint(0, d), rows - random.randint(0, d)],
			[cols - random.randint(0, d), rows - random.randint(0, d)]
		])

		M = cv2.getPerspectiveTransform(pts1, pts2)
		img = cv2.warpPerspective(img, M, (cols, rows), borderValue=(128, 128, 128))
		return img

	def generate_one(self, index):
		plate_num = self._random_plate_num()

		# 1. 建立底色 (白底)
		bg = np.ones((72, 240, 3), dtype=np.uint8) * 255
		img_pil = Image.fromarray(bg)
		draw = ImageDraw.Draw(img_pil)

		# 2. 繪製文字 (需指定字體路徑)
		try:
			font = ImageFont.truetype(self.font_path, 55)
		except:
			print("錯誤：找不到字體檔，請確認路徑。")
			return

		# 稍微調整字元間距以模擬台灣格式
		text_to_draw = plate_num[:3] + " " + plate_num[3:]
		# w, h = draw.textsize(text_to_draw, font=font)

		left, top, right, bottom = draw.textbbox((0, 0), text_to_draw, font=font)
		w = right - left
		h = bottom - top

		draw.text(((240-w)/2, (72-h)/2 - 5), text_to_draw, font=font, fill=(0, 0, 0))

		# 3. 轉回 OpenCV 並加入效果
		img = np.array(img_pil)
		img = self._apply_env_effects(img)
		img = self._apply_stn_distortion(img)

		# 4. 儲存圖片，檔名即標籤 (LPRNet 格式)
		file_name = f"{plate_num}_{index}.jpg"
		cv2.imwrite(os.path.join(self.output_dir, file_name), img)

	def build_dataset(self, count):
		print(f"開始生成 {count} 張合成車plate...")
		for i in range(count):
			self.generate_one(i)
			if i % 100 == 0:
				print(f"已完成: {i}/{count}")
		print("資料集生成完畢！")

# --- 執行區 ---
if __name__ == "__main__":
	# 請將 'your_font.ttf' 替換為您下載的台灣車牌字體路徑
	gen = TaiwanPlateGenerator(font_path="PlateFont.ttf", output_dir=sys.argv[1])
	gen.build_dataset(10000) # 生成 10000 張圖片