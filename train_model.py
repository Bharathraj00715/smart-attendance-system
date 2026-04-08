import cv2
import os
import numpy as np

data_path = "dataset"
people = os.listdir(data_path)

faces = []
labels = []

label_map = {}
label_id = 0

for person in people:
    label_map[label_id] = person
    person_path = os.path.join(data_path, person)
    
    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        faces.append(img)
        labels.append(label_id)
    
    label_id += 1

faces = np.array(faces)
labels = np.array(labels)

model = cv2.face.LBPHFaceRecognizer_create()
model.train(faces, labels)

model.save("encodings/model.xml")

print("Training Completed ✅")