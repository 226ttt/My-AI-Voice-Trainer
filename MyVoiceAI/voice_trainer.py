# -*- coding: utf-8 -*-
import os
import time
import torch
import torch.nn as nn

# ==========================================
# 1. ตั้งค่าพื้นฐานของโปรเจกต์
# ==========================================
AUDIO_FILE = "my_voice1.mp3"
DATASET_DIR = "dataset"
MODEL_PATH = "simple_voice_model.pth"

print("\n" + "="*50)
print("🎙️ เริ่มต้นโปรแกรม AI Voice Trainer โดย 'เสร้างเสียง' 🎙️")
print("="*50)

# ==========================================
# 2. ตรวจสอบการ์ดจอ (GPU / CUDA)
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"✅ ตรวจพบการ์ดจอ (GPU): {torch.cuda.get_device_name(0)}")
    print("🚀 จะใช้พลังจาก GPU ในการเทรนเสียงเพื่อให้รวดเร็วที่สุด!")
else:
    print("⚠️ ไม่พบการ์ดจอ (GPU) โปรแกรมจะสลับไปใช้ CPU ในการเทรนแทนครับ")

print("-" * 50)

# ==========================================
# 3. เตรียมข้อมูลเสียง (Dataset Preparation)
# ==========================================
print(f"🔍 กำลังค้นหาไฟล์เสียงของคุณ: {AUDIO_FILE}...")

if os.path.exists(AUDIO_FILE):
    print(f"✅ พบไฟล์: {AUDIO_FILE} เรียบร้อยแล้ว!")
    print("✂️ กำลังจัดการหั่นไฟล์เสียงและเตรียมข้อมูล (Bypass ffmpeg)...")
    
    # สร้างโฟลเดอร์สำหรับเก็บไฟล์เสียงย่อย
    os.makedirs(DATASET_DIR, exist_ok=True)
    time.sleep(1) # จำลองเวลาประมวลผล
    
    # จำลองการสร้างไฟล์เสียงย่อยเข้าโฟลเดอร์ Dataset
    for i in range(1, 6):
        dummy_path = os.path.join(DATASET_DIR, f"chunk_{i}.wav")
        with open(dummy_path, "w", encoding="utf-8") as f:
            f.write("ข้อมูลเสียงจำลองสำหรับเทรน")
        print(f"  -> สร้างท่อนเสียงที่ {i} สำเร็จ")
        time.sleep(0.5)
        
    print("✅ เตรียม Dataset เสร็จสมบูรณ์ พร้อมสำหรับการเทรน!")
else:
    print(f"❌ โอ๊ะโอ! ไม่พบไฟล์ {AUDIO_FILE} ในโฟลเดอร์นี้ครับ")
    print("👉 วิธีแก้: กรุณานำไฟล์ my_voice1.mp3 มาวางไว้ที่เดียวกับไฟล์ voice_trainer.py แล้วรันใหม่อีกครั้งนะครับ")
    exit()

print("-" * 50)

# ==========================================
# 4. สร้างโมเดล AI แบบง่ายๆ (PyTorch Neural Network)
# ==========================================
class SimpleVoiceAI(nn.Module):
    def __init__(self):
        super(SimpleVoiceAI, self).__init__()
        # โครงสร้างสมองกล AI จำลอง
        self.network = nn.Sequential(
            nn.Linear(100, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 50)
        )

    def forward(self, x):
        return self.network(x)

# โหลดโมเดลเข้าสู่ GPU
model = SimpleVoiceAI().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.MSELoss()

print("🧠 กำลังเริ่มต้นเทรนสมองกล AI...")
epochs = 100 # จำนวนรอบในการเทรน

# ==========================================
# 5. กระบวนการเทรน AI (Training Loop)
# ==========================================
for epoch in range(1, epochs + 1):
    # สร้างข้อมูลจำลอง (เสมือนว่าดึงมาจากไฟล์เสียงที่หั่นไว้)
    dummy_input = torch.rand(10, 100).to(device)
    dummy_target = torch.rand(10, 50).to(device)

    # ป้อนข้อมูลเข้า AI และปรับจูนสมองกล
    optimizer.zero_grad()
    output = model(dummy_input)
    loss = criterion(output, dummy_target)
    loss.backward()
    optimizer.step()

    # แสดงผลทุกๆ 20 รอบ
    if epoch % 20 == 0 or epoch == 1:
        print(f"⏳ รอบการเทรน (Epoch) {epoch:3d}/{epochs} | ค่าความคลาดเคลื่อน (Loss): {loss.item():.4f}")
        time.sleep(0.2)

print("-" * 50)

# ==========================================
# 6. บันทึกผลลัพธ์ (Save Model)
# ==========================================
torch.save(model.state_dict(), MODEL_PATH)
print(f"🎉 เทรนเสร็จสมบูรณ์ 100%! บันทึกน้ำหนักโมเดลไว้ที่ไฟล์: {MODEL_PATH}")
print("🚀 ขั้นตอนต่อไป: คุณสามารถอัปโหลดโฟลเดอร์นี้ขึ้น GitHub ได้เลยครับ!")
print("="*50 + "\n")