import torch
import torch.nn as nn
import torch.nn.functional as F

# --- 1. STN 模組 (校正器) ---
class STN(nn.Module):
	def __init__(self):
		super(STN, self).__init__()
		# 定位網路：決定影像如何轉換
		self.localization = nn.Sequential(
			nn.Conv2d(3, 32, kernel_size=3),
			nn.MaxPool2d(2, stride=2),
			nn.ReLU(True),
			nn.Conv2d(32, 64, kernel_size=3),
			nn.MaxPool2d(2, stride=2),
			nn.ReLU(True)
		)

		# --- 核心修正：自動偵測維度 ---
		# 建立一個虛擬輸入來計算卷積後的尺寸
		self.dummy_input = torch.zeros(1, 3, 24, 94) # 根據你的 DataLoader 尺寸設定
		self.n_flatten = self._get_flatten_shape(self.dummy_input)

		# 迴歸層：輸出 2x3 仿射矩陣參數
		self.fc_loc = nn.Sequential(
			nn.Linear(self.n_flatten, 32), # 假設輸入為 94x24，計算後的尺寸
			nn.ReLU(True),
			nn.Linear(32, 3 * 2)
		)
		# 初始化為恆等矩陣 (關鍵！)
		self.fc_loc[2].weight.data.zero_()
		self.fc_loc[2].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))

	def _get_flatten_shape(self, x):
		with torch.no_grad():
			output = self.localization(x)
			return output.view(1, -1).size(1)

	def forward(self, x):
		xs = self.localization(x)
		xs = xs.view(xs.size(0), -1)
		theta = self.fc_loc(xs).view(-1, 2, 3)
		grid = F.affine_grid(theta, x.size(), align_corners=True)
		x = F.grid_sample(x, grid, align_corners=True)
		return x

# --- 2. LPRNet 基礎塊 (Small Basic Block) ---
class small_basic_block(nn.Module):
	def __init__(self, ch_in, ch_out):
		super(small_basic_block, self).__init__()
		self.block = nn.Sequential(
			nn.Conv2d(ch_in, ch_out // 4, kernel_size=1),
			nn.ReLU(),
			nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(3, 1), padding=(1, 0)),
			nn.ReLU(),
			nn.Conv2d(ch_out // 4, ch_out // 4, kernel_size=(1, 3), padding=(0, 1)),
			nn.ReLU(),
			nn.Conv2d(ch_out // 4, ch_out, kernel_size=1),
		)
	def forward(self, x):
		return self.block(x)

# --- 3. 完整的 STN-LPRNet 整合架構 ---
class STN_LPRNet(nn.Module):
	def __init__(self, class_num, export=False):
		super(STN_LPRNet, self).__init__()
		self.class_num = class_num
		self.export = export

		# 整合 STN
		self.stn = STN()

		# 將 Backbone 拆開，以便抓取中間層輸出
		self.stage1 = nn.Sequential(
			nn.Conv2d(3, 64, kernel_size=3),
			nn.BatchNorm2d(64),
			nn.ReLU()
		) # 輸出通道: 64

		self.stage2 = nn.Sequential(
			nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 1, 1), padding=(0, 1, 1)),
			small_basic_block(64, 128),
			nn.BatchNorm2d(128),
			nn.ReLU()
		) # 輸出通道: 128

		self.stage3 = nn.Sequential(
			nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
			small_basic_block(128, 256),
			nn.BatchNorm2d(256),
			nn.ReLU()
		) # 輸出通道: 256

		# 448 = 64 (stage1) + 128 (stage2) + 256 (stage3)
		self.container = nn.Sequential(
			nn.Conv2d(448, 256, kernel_size=(1, 1)),
			nn.BatchNorm2d(256),
			nn.ReLU(),
			nn.Conv2d(256, class_num, kernel_size=(1, 13))
		)

	def forward(self, x):
		x = self.stn(x)

		f1 = self.stage1(x)
		f2 = self.stage2(f1)
		f3 = self.stage3(f2)

		# 1. 統一 W (寬度)，以 f3 的寬度為準 (例如 34)
		target_w = f3.size(3)
		# 2. 強制將 H (高度) 壓縮為 1
		target_size = (1, target_w)

		f1_res = F.adaptive_avg_pool2d(f1, target_size)
		f2_res = F.adaptive_avg_pool2d(f2, target_size)
		f3_res = F.adaptive_avg_pool2d(f3, target_size)

		# 現在 f1_res, f2_res, f3_res 的尺寸都是 [Batch, Channel, 1, 34]
		combined = torch.cat([f1_res, f2_res, f3_res], dim=1)

		# 3. 經過 container
		logits = self.container(combined) # 輸出 [32, 35, 1, 34-kernel_offset]

		# 4. 移除高度維度 (H=1)
		# 使用 squeeze(2) 現在會成功，因為 H 已經被我們強制轉成 1 了
		logits = logits.squeeze(2) # 變為 [32, 35, TimeSteps]

		return logits

# --- 執行測試 ---
if __name__ == "__main__":
	# 假設字典包含 0-9, A-Z 加一個空白標籤 = 37
	model = STN_LPRNet(class_num=37)
	dummy_input = torch.randn(1, 3, 24, 94) # 標準 LPRNet 輸入尺寸
	output = model(dummy_input)
	print(f"輸入尺寸: {dummy_input.shape}")
	print(f"輸出尺寸 (Logits): {output.shape}") # [1, 37, 18]