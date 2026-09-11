import cv2
from facenet_pytorch import MTCNN
import torch

device = torch.device('cpu')
detector = MTCNN(keep_all=True, min_face_size=40, device=device, post_process=False)

img = cv2.imread("data/reference_faces/image.jpg")
print(f"Image loaded: {img.shape if img is not None else 'FAILED'}")

if img is not None:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    boxes, probs = detector.detect(rgb)
    
    if boxes is not None:
        print(f"\n✅ Found {len(boxes)} face(s):")
        for i, (box, prob) in enumerate(zip(boxes, probs)):
            x1, y1, x2, y2 = [int(v) for v in box]
            print(f"   Face {i+1}: {x2-x1}x{y2-y1}px, confidence {prob:.2f}")
    else:
        print("\n❌ NO FACE detected in image.jpg!")