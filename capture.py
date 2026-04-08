import cv2
import os

name = input("Enter student name: ")

path = f"dataset/{name}"

if not os.path.exists(path):
    os.makedirs(path)

cap = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = cap.read()
    
    if not ret:
        break

    cv2.imshow("Capture Face", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):  # press 's' to save image
        img_path = f"{path}/{count}.jpg"
        cv2.imwrite(img_path, frame)
        print(f"Saved {img_path}")
        count += 1

    elif key == ord('q'):  # press 'q' to quit
        break

cap.release()
cv2.destroyAllWindows()