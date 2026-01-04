import torch;
import torch.optim as optim
from model import *
from dataset import *
import time;

# 1. 初始化模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = STN_LPRNet(class_num=len(CHARS)).to(device)

# 2. 定義數據轉換與加載
transform = transforms.Compose([
  transforms.ToPILImage(),
  transforms.Resize((24, 94)),
  transforms.ToTensor(),
  transforms.Normalize((0.5,), (0.5,))
])

img_dir = "train_data/";

dataset = LPRDataset(img_dir=img_dir, transform=transform)
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

# 3. 定義優化器與 CTC Loss
optimizer = optim.Adam(model.parameters(), lr=0.001)
ctc_loss = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)

def save_checkpoint(model, optimizer, epoch, loss, path="lprnet_checkpoint.pth"):
  checkpoint = {
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
    'chars': CHARS # 順便存下字典，確保下次讀取時字元對應正確
  }
  torch.save(checkpoint, path)
  print(f"成功儲存訓練狀態至: {path} (Epoch: {epoch+1})")

def load_checkpoint(path, model, optimizer=None):
  if not os.path.exists(path):
    print("找不到儲存檔，將從頭開始訓練。")
    return 0 # 從第 0 個 Epoch 開始

  checkpoint = torch.load(path, map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu"))

  # 加載模型參數
  model.load_state_dict(checkpoint['model_state_dict'])

  # 如果有提供優化器，也加載優化器狀態
  if optimizer:
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

  start_epoch = checkpoint['epoch'] + 1
  print(f"成功載入模型！將從第 {start_epoch} Epoch 繼續訓練。上次 Loss: {checkpoint['loss']:.4f}")

  return start_epoch

# 4. 訓練迴圈
def train(model, train_loader, optimizer, ctc_loss, device, epochs=50, start_epoch=0):
  print(f"開始訓練... 裝置: {device} | 從 Epoch {start_epoch + 1} 開始")
  model.to(device)

  best_loss = float('inf')

  for epoch in range(start_epoch, epochs):
    model.train()
    start_time = time.time()
    running_loss = 0.0

    for batch_idx, (imgs, labels, label_lens) in enumerate(train_loader):
      imgs = imgs.to(device)

      # 1. Forward
      logits = model(imgs) # [N, C, T]

      # 2. 轉換為 CTC 格式 [T, N, C]
      logits = logits.permute(2, 0, 1)
      logits = logits.log_softmax(2)

      # 3. 準備長度
      T, N, C = logits.size()
      input_lengths = torch.full(size=(N,), fill_value=T, dtype=torch.long)
      target_lengths = label_lens.flatten().long()

      # 4. 計算 Loss & Backward
      optimizer.zero_grad()
      loss = ctc_loss(logits, labels.flatten(), input_lengths, target_lengths)

      if torch.isnan(loss):
        print(f"警告: Loss 變為 NaN, 跳過此 Batch")
        continue

      loss.backward()
      optimizer.step()

      running_loss += loss.item()

      # 每 10 個 batch 打印一次進度
      if (batch_idx + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] | Batch [{batch_idx+1}/{len(train_loader)}] "
            f"| Loss: {loss.item():.4f}")

    # Epoch 結束後的統計
    epoch_loss = running_loss / len(train_loader)
    duration = time.time() - start_time
    print("-" * 50)
    print(f"==> Epoch {epoch+1} 完成! 平均 Loss: {epoch_loss:.4f} | 耗時: {duration:.2f}s")

    # 建議每隔幾個 Epoch 就存一次檔，避免當機前功盡棄
    if (epoch + 1) % 10 == 0:
      save_checkpoint(model, optimizer, epoch, epoch_loss, path=f"checkpoint_epoch_{epoch+1}.pth")

    if epoch_loss < best_loss:
      best_loss = epoch_loss
      save_checkpoint(model, optimizer, epoch, epoch_loss, path="lprnet_best.pth")
      print("檢測到更低的 Loss，已更新最佳模型檔。")

    # --- 每 5 個 Epoch 進行一次簡單的視覺化推論測試 ---
    if (epoch + 1) % 5 == 0:
      test_inference(model, train_loader, device)
    print("-" * 50)

def test_inference(model, loader, device):
  """從 Loader 抓取一組數據進行測試，打印預測結果"""
  model.eval()
  with torch.no_grad():
    imgs, labels, _ = next(iter(loader))
    imgs = imgs[:1].to(device)
    logits = model(imgs) # [1, C, T]

    # Greedy Decode (取最大機率字元)
    preds = logits.argmax(1).squeeze().cpu().numpy() # [T]

    # 移除重複與空白 (CTC 解碼邏輯)
    res = []
    for i in range(len(preds)):
      if preds[i] != 0 and (i == 0 or preds[i] != preds[i-1]):
        res.append(CHARS[preds[i]])

    print(f"實時測試結果預覽: {''.join(res)}")
    model.train()


# 執行訓練
if __name__ == "__main__":
  checkpoint_path = "lprnet_best.pth"
  start_epoch = load_checkpoint(checkpoint_path, model, optimizer)
  train(model, train_loader, optimizer, ctc_loss, device, epochs=100, start_epoch=start_epoch);
