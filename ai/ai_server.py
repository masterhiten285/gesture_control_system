import socket
import pickle
import struct
import numpy as np
import torch
import torch.nn as nn

# -------- DEVICE --------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

# -------- CLASS NAMES (MUST MATCH TRAINING) --------
class_names = ['fist', 'ok', 'one', 'palm', 'three', 'two']

# -------- MODEL DEFINITION (SAME AS TRAINING) --------
class GestureCNN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 14 * 14, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

# -------- LOAD MODEL --------
model = GestureCNN(num_classes=len(class_names)).to(device)
model.load_state_dict(torch.load(
    r"D:\projects\hand tracking\models\gesture_model.pth",
    map_location=device
))
model.eval()

print("✅ Model loaded")

# -------- SOCKET SETUP --------
HOST = '127.0.0.1'
PORT = 5000

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind((HOST, PORT))
server.listen(1)

print("AI Server Running... Waiting for connection...")

# -------- HELPER --------
def recvall(conn, size):
    data = b''
    while len(data) < size:
        packet = conn.recv(size - len(data))
        if not packet:
            return None
        data += packet
    return data

# -------- MAIN LOOP --------
while True:
    conn, addr = server.accept()
    print("Connected:", addr)

    try:
        while True:
            packed_size = conn.recv(4)
            if not packed_size:
                break

            size = struct.unpack(">I", packed_size)[0]

            data = recvall(conn, size)
            if data is None:
                break

            input_img = pickle.loads(data)

            # -------- SHAPE CHECK --------
            if input_img.shape != (1, 224, 224, 3):
                print("Invalid input shape:", input_img.shape)
                continue

            # -------- CONVERT TO PYTORCH --------
            input_img = np.transpose(input_img, (0, 3, 1, 2))  # NHWC → NCHW
            input_tensor = torch.tensor(input_img, dtype=torch.float32).to(device)

            # -------- PREDICTION --------
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                confidence, class_id = torch.max(probs, 1)

            class_id = int(class_id.item())
            confidence = float(confidence.item())

            result = pickle.dumps((class_id, confidence))
            conn.sendall(struct.pack(">I", len(result)) + result)

    except Exception as e:
        print("Server error:", e)

    conn.close()
    print("Client disconnected")