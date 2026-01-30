# train.py
# Đã thêm trực quan hóa biểu đồ (Loss & Accuracy)
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
import time
import matplotlib.pyplot as plt # Thư viện vẽ biểu đồ
from model import ParkNet

# --- CẤU HÌNH ---
DATA_DIR = r'D:\ADVANCE_TOPIC\ADVANCE_TOPIC\Dataset\PKLot'  # Đảm bảo đường dẫn đúng
BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.005
INPUT_SIZE = (64, 64)
NUM_WORKERS = 4  # Nếu gặp lỗi trên Windows, hãy thử giảm về 0

def plot_history(history, save_dir='.'):
    """Hàm vẽ và lưu biểu đồ từ lịch sử huấn luyện"""
    # 1. Biểu đồ Loss
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Train Loss', color='blue', linestyle='-')
    plt.plot(history['val_loss'], label='Validation Loss', color='red', linestyle='--')
    plt.title('Training & Validation Loss per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'loss_plot.png'))
    plt.close()

    # 2. Biểu đồ Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_acc'], label='Train Accuracy', color='blue', linestyle='-')
    plt.plot(history['val_acc'], label='Validation Accuracy', color='green', linestyle='--')
    plt.title('Training & Validation Accuracy per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'accuracy_plot.png'))
    plt.close()
    print("📊 Đã lưu 2 biểu đồ: loss_plot.png và accuracy_plot.png")

def main():
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Đang sử dụng thiết bị: {DEVICE}")

    # --- CHUẨN BỊ DỮ LIỆU ---
    train_transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
    ])
    val_transform = transforms.Compose([
        transforms.Resize(INPUT_SIZE),
        transforms.ToTensor(),
    ])

    train_dir_path = os.path.join(DATA_DIR, 'train')
    val_dir_path = os.path.join(DATA_DIR, 'valid')
    if not os.path.exists(train_dir_path) or not os.path.exists(val_dir_path):
        print(f"❌ LỖI: Không tìm thấy thư mục dữ liệu tại {DATA_DIR}")
        return

    train_dataset = datasets.ImageFolder(train_dir_path, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir_path, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=NUM_WORKERS, pin_memory=True)

    print(f"✅ Đã load dữ liệu. Classes: {train_dataset.classes}")

    # --- KHỞI TẠO ---
    model = ParkNet(num_classes=len(train_dataset.classes)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

    # --- LỊCH SỬ HUẤN LUYỆN (Để vẽ biểu đồ) ---
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_acc = 0.0

    print("🏋️ Bắt đầu huấn luyện...")
    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # --- TRAIN LOOP ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
        avg_train_loss = train_loss / len(train_loader)
        avg_train_acc = 100 * train_correct / train_total
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)

        # --- VALIDATION LOOP ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels) # Tính thêm val loss
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
        avg_val_loss = val_loss / len(val_loader)
        avg_val_acc = 100 * val_correct / val_total
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)
        
        duration = time.time() - start_time
        scheduler.step(avg_val_acc)

        print(f"⏰ Epoch [{epoch+1}/{EPOCHS}] | {duration:.0f}s | "
              f"Train Loss: {avg_train_loss:.4f}, Acc: {avg_train_acc:.2f}% | "
              f"Val Loss: {avg_val_loss:.4f}, Acc: {avg_val_acc:.2f}% | "
              f"LR: {optimizer.param_groups[0]['lr']:.1e}")
        
        if avg_val_acc > best_acc:
            best_acc = avg_val_acc
            torch.save(model.state_dict(), "best_parknet.pth")
            print("   └── 🎉 Đã lưu model mới tốt nhất!")

    # --- KẾT THÚC & VẼ BIỂU ĐỒ ---
    print(f"\n🏁 Hoàn tất! Độ chính xác tốt nhất: {best_acc:.2f}%")
    plot_history(history)

if __name__ == '__main__':
    main()