import cv2
from fer import FER

# Initialize webcam (0 = default; try 1 if issues)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam. Check connection and permissions.")
    exit()

# Optional: Reduce resolution for smoother performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Initialize FER detector
detector = FER(mtcnn=True)  # MTCNN for accurate face detection

print("Starting emotion detection. Face the camera and try expressions. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame.")
        break

    # Detect emotions
    result = detector.detect_emotions(frame)
    for face in result:
        # Bounding box
        x, y, w, h = face['box']
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Green rectangle
        
        # Emotions dict
        emotions = face['emotions']
        dominant_emotion = max(emotions, key=emotions.get)
        emotion_score = emotions[dominant_emotion]
        
        # Display label
        text = f"{dominant_emotion}: {emotion_score:.2f}"
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Show the video feed
    cv2.imshow('Emotion Detection', frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Stopped.")