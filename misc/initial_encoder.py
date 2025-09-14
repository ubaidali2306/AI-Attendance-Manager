import cv2
import pickle
import face_recognition
import os
import firebase_admin
from firebase_admin import credentials
from firebase_admin import db

# Initialize Firebase app (only for database, not storage)
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(
    cred,
    {
        "databaseURL": "https://face-recognition-84d45-default-rtdb.firebaseio.com/",
        # Storage bucket removed
    },
)

# Path to student images
folderPath = "./static/Files/Images"
imgPathList = os.listdir(folderPath)
print("Images found:", imgPathList)

imgList = []
studentIDs = []

for path in imgPathList:
    # Read each image
    img = cv2.imread(os.path.join(folderPath, path))
    imgList.append(img)

    # Extract student ID from filename
    studentIDs.append(os.path.splitext(path)[0])

print("Student IDs:", studentIDs)

# Function to find face encodings
def findEncodings(images):
    encodeList = []

    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        # Ensure at least one face is detected
        encodings = face_recognition.face_encodings(img)
        if encodings:
            encodeList.append(encodings[0])
        else:
            print("Warning: No face found in image!")

    return encodeList

print("Encoding Started")
encodeListKnown = findEncodings(imgList)
encodeListKnownWithIds = [encodeListKnown, studentIDs]

# Save encodings to file
with open("EncodeFile.p", "wb") as file:
    pickle.dump(encodeListKnownWithIds, file)

print("Encoding Ended. Encodings saved to EncodeFile.p")
