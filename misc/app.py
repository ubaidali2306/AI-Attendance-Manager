import cv2
import os
import pickle
import face_recognition
import numpy as np
import cvzone
from datetime import datetime

import firebase_admin
from firebase_admin import credentials
from firebase_admin import db

# Initialize Firebase (only database)
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(
    cred,
    {
        "databaseURL": "https://face-recognition-84d45-default-rtdb.firebaseio.com/",
    },
)

# Paths
IMAGE_FOLDER = "./static/Files/Images"
BACKGROUND_PATH = "static/Files/Resources/background.png"
MODES_PATH = "static/Files/Resources/Modes/"

# Video capture
capture = cv2.VideoCapture(0)
capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Background image
imgBackground = cv2.imread(BACKGROUND_PATH)

# Load mode images
imgModeList = [cv2.imread(os.path.join(MODES_PATH, f)) for f in os.listdir(MODES_PATH)]

# Load encodings
with open("EncodeFile.p", "rb") as file:
    encodeListKnownWithIds = pickle.load(file)
encodedFaceKnown, studentIds = encodeListKnownWithIds

# Variables
modeType = 0
id = -1
imgStudent = []
counter = 0

def get_student_image(student_id):
    """
    Read image from local folder, fallback to blank if missing
    """
    img_path_jpg = os.path.join(IMAGE_FOLDER, f"{student_id}.jpg")
    img_path_png = os.path.join(IMAGE_FOLDER, f"{student_id}.png")

    if os.path.exists(img_path_jpg):
        return cv2.imread(img_path_jpg)
    elif os.path.exists(img_path_png):
        return cv2.imread(img_path_png)
    else:
        # blank placeholder if image missing
        return np.zeros((216, 216, 3), np.uint8)

while True:
    success, img = capture.read()
    if not success:
        break

    imgSmall = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)

    faceCurrentFrame = face_recognition.face_locations(imgSmall)
    encodeCurrentFrame = face_recognition.face_encodings(imgSmall, faceCurrentFrame)

    # Overlay camera on background
    imgBackground[162:162+480, 55:55+640] = img
    imgBackground[44:44+633, 808:808+414] = imgModeList[modeType]

    if faceCurrentFrame:
        for encodeFace, faceLocation in zip(encodeCurrentFrame, faceCurrentFrame):
            matches = face_recognition.compare_faces(encodedFaceKnown, encodeFace)
            faceDistance = face_recognition.face_distance(encodedFaceKnown, encodeFace)
            matchIndex = np.argmin(faceDistance)

            y1, x2, y2, x1 = [v*4 for v in faceLocation]
            bbox = (55+x1, 162+y1, x2-x1, y2-y1)
            imgBackground = cvzone.cornerRect(imgBackground, bbox, rt=0)

            if matches[matchIndex]:
                id = studentIds[matchIndex]
                if counter == 0:
                    cvzone.putTextRect(imgBackground, "Face Detected", (65, 200), thickness=2)
                    cv2.waitKey(1)
                    counter = 1
                    modeType = 1
            else:
                cvzone.putTextRect(imgBackground, "Face Not Found", (65, 200), thickness=2)
                modeType = 4
                counter = 0
                imgBackground[44:44+633, 808:808+414] = imgModeList[modeType]

        # Attendance handling
        if counter != 0:
            if counter == 1:
                studentInfo = db.reference(f"Students/{id}").get()
                imgStudent = get_student_image(id)

                datetimeObject = datetime.strptime(
                    studentInfo["last_attendance_time"], "%Y-%m-%d %H:%M:%S"
                )
                secondElapsed = (datetime.now() - datetimeObject).total_seconds()

                if secondElapsed > 30:
                    ref = db.reference(f"Students/{id}")
                    studentInfo["total_attendance"] += 1
                    ref.child("total_attendance").set(studentInfo["total_attendance"])
                    ref.child("last_attendance_time").set(
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    )
                else:
                    modeType = 3
                    counter = 0
                    imgBackground[44:44+633, 808:808+414] = imgModeList[modeType]

            # Overlay info
            if modeType != 3:
                if 10 < counter <= 20:
                    modeType = 2

                imgBackground[44:44+633, 808:808+414] = imgModeList[modeType]

                if counter <= 10:
                    # Student Info Overlay
                    cv2.putText(imgBackground, str(studentInfo["total_attendance"]), (861, 125), cv2.FONT_HERSHEY_COMPLEX, 1, (255,255,255), 1)
                    cv2.putText(imgBackground, str(studentInfo["major"]), (1006, 550), cv2.FONT_HERSHEY_COMPLEX, 0.5, (255,255,255),1)
                    cv2.putText(imgBackground, str(id), (1006, 493), cv2.FONT_HERSHEY_COMPLEX, 0.5, (255,255,255),1)
                    cv2.putText(imgBackground, str(studentInfo["standing"]), (910,625), cv2.FONT_HERSHEY_COMPLEX, 0.6, (100,100,100),1)
                    cv2.putText(imgBackground, str(studentInfo["year"]), (1025,625), cv2.FONT_HERSHEY_COMPLEX, 0.6, (100,100,100),1)
                    cv2.putText(imgBackground, str(studentInfo["starting_year"]), (1125,625), cv2.FONT_HERSHEY_COMPLEX, 0.6, (100,100,100),1)

                    (w,h), _ = cv2.getTextSize(str(studentInfo["name"]), cv2.FONT_HERSHEY_COMPLEX, 1,1)
                    offset = (414 - w)//2
                    cv2.putText(imgBackground, str(studentInfo["name"]), (808+offset,445), cv2.FONT_HERSHEY_COMPLEX,1,(50,50,50),1)

                    imgStudentResize = cv2.resize(imgStudent, (216,216))
                    imgBackground[175:175+216, 909:909+216] = imgStudentResize

                counter += 1
                if counter >= 20:
                    counter = 0
                    modeType = 0
                    studentInfo = []
                    imgStudent = []
                    imgBackground[44:44+633, 808:808+414] = imgModeList[modeType]
    else:
        modeType = 0
        counter = 0

    cv2.imshow("Face Attendance", imgBackground)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

capture.release()
cv2.destroyAllWindows()
