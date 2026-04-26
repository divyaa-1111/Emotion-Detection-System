import cv2
import numpy as np

# FER2013 standard sequence. 
# Agar results ulte-pulte aayein, toh is order ko change karna hoga.
labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def prepare_image(img):
    # 1. PIL to Grayscale
    img = np.array(img.convert('RGB'))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # 2. Face Detection
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    if len(faces) > 0:
        (x, y, w, h) = faces[0]
        roi = gray[y:y+h, x:x+w]
    else:
        roi = gray

    # 3. Resize with High Quality Interpolation
    resized = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_CUBIC)

    # 4. Normalization (0 to 1 range)
    # KUCH MODELS MEIN YE: (resized / 127.5) - 1.0 HOTA HAI. Pehle 255 try karein.
    normalized = resized.astype('float32') / 255.0
    
    # 5. Reshape (1, 48, 48, 1)
    reshaped = np.reshape(normalized, (1, 48, 48, 1))
    
    return reshaped