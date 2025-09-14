from flask import Flask, render_template, Response, redirect, url_for, request
import cv2
import os
import pickle
import face_recognition
import numpy as np
import cvzone
from datetime import datetime
import json

import firebase_admin
from firebase_admin import credentials
from firebase_admin import db

app = Flask(__name__)  # initializing

# Firebase database credentials
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(
    cred,
    {"databaseURL": "https://face-recognition-84d45-default-rtdb.firebaseio.com/"}
)

# --------------------- Helper Functions ---------------------

def dataset(id):
    studentInfo = db.reference(f"Students/{id}").get()

    if not studentInfo:
        studentInfo = {
            "name": "Unknown",
            "last_attendance_time": "2000-01-01 00:00:00",
            "total_attendance": 0,
            "major": "N/A",
            "standing": "N/A",
            "year": "N/A",
            "starting_year": "N/A"
        }

    img_path = f"./static/Files/Images/{id}.jpg"
    if os.path.exists(img_path):
        imgStudent = cv2.imread(img_path)
    else:
        imgStudent = cv2.imread("./static/Files/Resources/placeholder.jpg")

    # 👇 Safe fallback if even placeholder is missing
    if imgStudent is None:
        imgStudent = 255 * np.ones((216, 216, 3), dtype=np.uint8)  # white box

    last_time = studentInfo.get("last_attendance_time", "2000-01-01 00:00:00")
    datetimeObject = datetime.strptime(last_time, "%Y-%m-%d %H:%M:%S")
    secondElapsed = (datetime.now() - datetimeObject).total_seconds()

    return studentInfo, imgStudent, secondElapsed



already_marked_id_student = []
already_marked_id_admin = []

def add_image_database():
    """Load all student images and IDs from local folder"""
    folderPath = "./static/Files/Images"
    imgPathList = os.listdir(folderPath)
    imgList = []
    studentIDs = []

    for path in imgPathList:
        imgList.append(cv2.imread(os.path.join(folderPath, path)))
        studentIDs.append(os.path.splitext(path)[0])

    return studentIDs, imgList

def findEncodings(images):
    """Generate face encodings from images"""
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

# --------------------- Video Frame Generator ---------------------

def generate_frame():
    capture = cv2.VideoCapture(0)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    imgBackground = cv2.imread("static/Files/Resources/background.png")
    folderModePath = "static/Files/Resources/Modes/"
    modePathList = os.listdir(folderModePath)
    imgModeList = [cv2.imread(os.path.join(folderModePath, path)) for path in modePathList]

    modeType = 0
    id = -1
    imgStudent = []
    counter = 0

    # Load encodings
    with open("EncodeFile.p", "rb") as file:
        encodeListKnownWithIds = pickle.load(file)
    encodedFaceKnown, studentIDs = encodeListKnownWithIds

    while True:
        success, img = capture.read()
        if not success:
            break

        imgSmall = cv2.resize(img, (0, 0), None, 0.25, 0.25)
        imgSmall = cv2.cvtColor(imgSmall, cv2.COLOR_BGR2RGB)
        faceCurrentFrame = face_recognition.face_locations(imgSmall)
        encodeCurrentFrame = face_recognition.face_encodings(imgSmall, faceCurrentFrame)

        imgBackground[162:162 + 480, 55:55 + 640] = img
        imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]

        if faceCurrentFrame:
            for encodeFace, faceLocation in zip(encodeCurrentFrame, faceCurrentFrame):
                matches = face_recognition.compare_faces(encodedFaceKnown, encodeFace)
                faceDistance = face_recognition.face_distance(encodedFaceKnown, encodeFace)
                matchIndex = np.argmin(faceDistance)

                y1, x2, y2, x1 = [v * 4 for v in faceLocation]
                bbox = 55 + x1, 162 + y1, x2 - x1, y2 - y1
                imgBackground = cvzone.cornerRect(imgBackground, bbox, rt=0)

                if matches[matchIndex]:
                    id = studentIDs[matchIndex]
                    if counter == 0:
                        cvzone.putTextRect(imgBackground, "Face Detected", (65, 200), thickness=2)
                        cv2.waitKey(1)
                        counter = 1
                        modeType = 1
                else:
                    cvzone.putTextRect(imgBackground, "Face Detected", (65, 200), thickness=2)
                    cv2.waitKey(3)
                    cvzone.putTextRect(imgBackground, "Face Not Found", (65, 200), thickness=2)
                    modeType = 4
                    counter = 0
                    imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]

            if counter != 0:
                if counter == 1:
                    studentInfo, imgStudent, secondElapsed = dataset(id)

                    if secondElapsed > 60:
                        ref = db.reference(f"Students/{id}")
                        studentInfoCheck = ref.get()   # ✅ Check if student exists in Firebase

                        if studentInfoCheck:
                            # Update attendance only if record exists
                            new_attendance = studentInfoCheck.get("total_attendance", 0) + 1
                            ref.update({
                                "total_attendance": new_attendance,
                                "last_attendance_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            })
                            print(f"✅ Attendance marked for {studentInfoCheck['name']} ({id})")
                        else:
                            print(f"⚠️ Skipped unknown ID {id} — not found in Firebase")

                    else:
                        modeType = 3
                        counter = 0
                        imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]
                        already_marked_id_student.append(id)
                        already_marked_id_admin.append(id)

                if modeType != 3:
                    if 5 < counter <= 10:
                        modeType = 2
                    imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]
                    if counter <= 5:
                        cv2.putText(imgBackground, str(studentInfo["total_attendance"]), (861, 125),
                                    cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)
                        cv2.putText(imgBackground, str(studentInfo["major"]), (1006, 550),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)
                        cv2.putText(imgBackground, str(id), (1006, 493),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)
                        cv2.putText(imgBackground, str(studentInfo["standing"]), (910, 625),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.6, (100, 100, 100), 1)
                        cv2.putText(imgBackground, str(studentInfo["year"]), (1025, 625),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.6, (100, 100, 100), 1)
                        cv2.putText(imgBackground, str(studentInfo["starting_year"]), (1125, 625),
                                    cv2.FONT_HERSHEY_COMPLEX, 0.6, (100, 100, 100), 1)
                        (w, h), _ = cv2.getTextSize(str(studentInfo["name"]), cv2.FONT_HERSHEY_COMPLEX, 1, 1)
                        offset = (414 - w) // 2
                        cv2.putText(imgBackground, str(studentInfo["name"]), (808 + offset, 445),
                                    cv2.FONT_HERSHEY_COMPLEX, 1, (50, 50, 50), 1)
                        imgStudentResize = cv2.resize(imgStudent, (216, 216))
                        imgBackground[175:175 + 216, 909:909 + 216] = imgStudentResize
                    counter += 1
                    if counter >= 10:
                        counter = 0
                        modeType = 0
                        studentInfo = []
                        imgStudent = []
                        imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[modeType]

        else:
            modeType = 0
            counter = 0

        ret, buffer = cv2.imencode(".jpeg", imgBackground)
        frame = buffer.tobytes()
        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")


# --------------------- Flask Routes ---------------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/video")
def video():
    return Response(generate_frame(), mimetype="multipart/x-mixed-replace; boundary=frame")

# --------------------- Student & Admin Login ---------------------

@app.route("/student_login", methods=["GET", "POST"])
def student_login():
    id = request.form.get("id_number", False)
    email = request.form.get("email", False)
    password = request.form.get("password", False)
    studentIDs, _ = add_image_database()

    if id:
        if id not in studentIDs:
            return render_template("student_login.html", data=" ❌ The id is not registered")
        else:
            secret_key = f"{id}{email}{password}anythingyoulike"
            hash_secret_key = str(hash(secret_key))
            if dataset(id)[0]["password"] == password and dataset(id)[0]["email"] == email:
                return redirect(url_for("student", data=id, title=hash_secret_key))
            else:
                return render_template("student_login.html", data=" ❌ Email/Password Incorrect")
    else:
        return render_template("student_login.html")

@app.route("/student/<data>/<title>")
def student(data, title=None):
    studentInfo, imgStudent, secondElapsed = dataset(data)
    hoursElapsed = round((secondElapsed / 3600), 2)
    info = {"studentInfo": studentInfo, "lastlogin": hoursElapsed, "image": imgStudent}
    return render_template("student.html", data=info)

@app.route("/student_attendance_list")
def student_attendance_list():
    unique_id_student = list(set(already_marked_id_student))
    student_info = [dataset(i) for i in unique_id_student]
    return render_template("student_attendance_list.html", data=student_info)

# --------------------- Admin Routes ---------------------

@app.route("/admin_login", methods=["GET", "POST"])
def admin_login():
    id = request.form.get("id_number", False)
    email = request.form.get("email", False)
    password = request.form.get("password", False)
    studentIDs, _ = add_image_database()

    if id:
        if id not in studentIDs:
            return render_template("admin_login.html", data=" ❌ The id is not registered")
        else:
            if dataset(id)[0]["password"] == password and dataset(id)[0]["email"] == email:
                return redirect(url_for("admin"))
            else:
                return render_template("admin_login.html", data=" ❌ Email/Password Incorrect")
    else:
        return render_template("admin_login.html")

@app.route("/admin")
def admin():
    studentIDs, _ = add_image_database()
    all_student_info = [dataset(i) for i in studentIDs]
    return render_template("admin.html", data=all_student_info)

# --------------------- Add / Edit / Delete Users ---------------------

@app.route("/admin/add_user", methods=["GET", "POST"])
def add_user():
    if request.method == "POST":
        # Get form data
        id = request.form.get("id")
        name = request.form.get("name")
        password = request.form.get("password")
        dob = request.form.get("dob")
        city = request.form.get("city")
        country = request.form.get("country")
        phone = request.form.get("phone")
        email = request.form.get("email")
        major = request.form.get("major")
        starting_year = int(request.form.get("starting_year"))
        standing = request.form.get("standing")
        total_attendance = int(request.form.get("total_attendance"))
        year = int(request.form.get("year"))
        last_attendance_date = request.form.get("last_attendance_date")
        last_attendance_time = request.form.get("last_attendance_time")
        content = request.form.get("content")

        address = f"{city}, {country}"
        last_attendance_datetime = f"{last_attendance_date} {last_attendance_time}:00"

        # Save uploaded image as .jpg
        image = request.files["image"]
        filename = f"./static/Files/Images/{id}.jpg"
        image.save(filename)

        # Update face encodings
        imgList = []
        studentIDs = []

        folderPath = "./static/Files/Images"
        imgPathList = os.listdir(folderPath)

        for path in imgPathList:
            imgList.append(cv2.imread(os.path.join(folderPath, path)))
            studentIDs.append(os.path.splitext(path)[0])

        # Function to encode faces
        def findEncodings(images):
            encodeList = []
            for img in images:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(img)
                if encodings:
                    encodeList.append(encodings[0])
                else:
                    print(f"Warning: No face found in image {img}")
            return encodeList

        encodeListKnown = findEncodings(imgList)
        encodeListKnownWithIds = [encodeListKnown, studentIDs]

        # Save updated encodings
        with open("EncodeFile.p", "wb") as file:
            pickle.dump(encodeListKnownWithIds, file)

        # Add student info to Firebase database
        db.reference(f"Students/{id}").set(
            {
                "id": id,
                "name": name,
                "password": password,
                "dob": dob,
                "address": address,
                "phone": phone,
                "email": email,
                "major": major,
                "starting_year": starting_year,
                "standing": standing,
                "total_attendance": total_attendance,
                "year": year,
                "last_attendance_time": last_attendance_datetime,
                "content": content,
            }
        )

    return render_template("add_user.html")


def delete_image(student_id):
    for ext in [".jpg", ".png", ".jpeg"]:
        filepath = f"./static/Files/Images/{student_id}{ext}"
        if os.path.exists(filepath):
            os.remove(filepath)
            break
    return "Successful"


@app.route("/admin/delete_user", methods=["POST", "GET"])
def delete_user():
    content = json.loads(request.get_data())
    student_id = content
    delete_student = db.reference(f"Students")
    delete_student.child(student_id).delete()
    delete_image(student_id)

    studentIDs, imgList = add_image_database()
    encodeListKnown = findEncodings(imgList)
    encodeListKnownWithIds = [encodeListKnown, studentIDs]
    with open("EncodeFile.p", "wb") as file:
        pickle.dump(encodeListKnownWithIds, file)
    return "Successful"

# --------------------- Run App ---------------------

if __name__ == "__main__":
    app.run(debug=True)
