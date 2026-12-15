import cv2
import dlib
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision import models
import torch.nn as nn
import pygame
import winsound 
print("[INFO] Đang tải hệ thống âm thanh...")
pygame.mixer.init()
HAS_ALARM_FILE = False
try:
    alarm_sound = pygame.mixer.Sound("alarm.wav")
    HAS_ALARM_FILE = True
except:
    print("[CẢNH BÁO] Chưa có file 'alarm.wav'. Hệ thống tự động chuyển sang chuông dự phòng của Windows!")


MODEL_PATH = "eye_state.pth" 

print("[INFO] Đang tải mô hình...")
checkpoint = torch.load(MODEL_PATH, map_location=torch.device('cpu'), weights_only=False)

INPUT_SIZE = checkpoint.get('input_size', 224) 
class_to_idx = checkpoint.get('class_to_idx', {'open': 0, 'closed': 1})
idx_to_class = {v: k for k, v in class_to_idx.items()} 


IDX_OPEN = class_to_idx.get('open', 0)
    
IDX_CLOSED = class_to_idx.get('closed', 1)

mean = checkpoint.get('normalization_mean', [0.485, 0.456, 0.406])
std = checkpoint.get('normalization_std', [0.229, 0.224, 0.225])

model = models.resnet18(weights=None)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2) 
model.load_state_dict(checkpoint['model_state'])
model.eval() 

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])


print("[INFO] Đang tải Dlib Detector...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

def crop_eye(frame, eye_points):
    x_min, x_max = min(eye_points[:, 0]), max(eye_points[:, 0])
    y_min, y_max = min(eye_points[:, 1]), max(eye_points[:, 1])
    
    cx = (x_min + x_max) // 2
    cy = (y_min + y_max) // 2
    
    
    w = x_max - x_min
    half_size = int(w * 1.0) 
    
    x1 = max(0, cx - half_size)
    y1 = max(0, cy - half_size)
    x2 = min(frame.shape[1], cx + half_size)
    y2 = min(frame.shape[0], cy + half_size)
    
    return frame[y1:y2, x1:x2]

def predict_eye_state(eye_img):
    if eye_img.size == 0: return "open", 1.0 
    
    eye_rgb = cv2.cvtColor(eye_img, cv2.COLOR_BGR2RGB)
    input_tensor = transform(eye_rgb).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        
        prob_closed = probabilities[IDX_CLOSED].item()
        prob_open = probabilities[IDX_OPEN].item()
        
    
    if prob_closed > 0.4:
        return "closed", prob_closed
    else:
        return "open", prob_open


print("[INFO] Khởi động Camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
COUNTER = 0

while True:
    ret, frame = cap.read()
    if not ret: break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = np.uint8(gray)
    faces = detector(gray)

    for face in faces:
        shape = predictor(gray, face)
        shape = np.array([[p.x, p.y] for p in shape.parts()])

        leftEye = shape[42:48]
        rightEye = shape[36:42]

        left_eye_img = crop_eye(frame, leftEye)
        right_eye_img = crop_eye(frame, rightEye)

        if left_eye_img.size > 0 and right_eye_img.size > 0:
            
            
            cv2.imshow("Goc Nhin AI (Trai)", left_eye_img)
            cv2.imshow("Goc Nhin AI (Phai)", right_eye_img)
            
            pred_left, prob_left = predict_eye_state(left_eye_img)
            pred_right, prob_right = predict_eye_state(right_eye_img)

            
            
            
            if pred_left == 'closed' and pred_right == 'closed':
                COUNTER += 1
                status_text = "NHAM MAT"
                color = (0, 0, 255) 
                
                
                if COUNTER >= 5: 
                    cv2.putText(frame, "CANH BAO NGU GAT!", (50, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    
                    
                    if HAS_ALARM_FILE:
                        if not pygame.mixer.get_busy():
                            alarm_sound.play()
                    else:
                        
                        winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC)
            else:
                COUNTER = 0 
                status_text = "MO MAT"
                color = (0, 255, 0) 
                
                
                if HAS_ALARM_FILE:
                    pygame.mixer.stop()
                else:
                    winsound.PlaySound(None, winsound.SND_PURGE)
                
            cv2.putText(frame, f"Trang thai: {status_text}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.polylines(frame, [leftEye], True, (255, 255, 0), 1)
        cv2.polylines(frame, [rightEye], True, (255, 255, 0), 1)

    cv2.imshow("He thong Canh bao Ngu gat AI", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()