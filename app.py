print("Script is starting...")
import cv2
import os
from flask import Flask, render_template_string, request, redirect, url_for, Response
from pymongo import MongoClient
from deepface import DeepFace
from datetime import datetime
import threading
import time
import base64

app = Flask(__name__)

# --- MongoDB Atlas Connection ---
# !! IMPORTANT: Replace with your actual MongoDB Atlas connection string !!
MONGO_URI = "mongodb+srv://<username>:<password>@cluster0.abcde.mongodb.net/facial_recog_db?retryWrites=true&w=majority"
try:
    client = MongoClient(MONGO_URI)
    db = client.facial_recog_db
    students_collection = db.students
    attendance_collection = db.attendance
    print("Successfully connected to MongoDB Atlas.")
except Exception as e:
    print(f"Error connecting to MongoDB: {e}")
    client = None

# --- Global state for the attendance system ---
# A simple way to control the video stream and attendance process
is_attendance_running = False
students_present_today = []
attendance_frame = None
video_capture = None
lock = threading.Lock()

# --- Utility Functions ---
def log_attendance_to_db(student_name, student_id):
    """Logs a student's attendance to the MongoDB database."""
    now = datetime.now()
    today_date_str = now.strftime("%Y-%m-%d")
    current_time_str = now.strftime("%H:%M:%S")
    
    # Check if a record already exists for today to avoid duplicates
    existing_record = attendance_collection.find_one({
        "student_id": student_id,
        "date": today_date_str
    })
    
    if existing_record:
        print(f"Attendance already logged for {student_name} today.")
        return False
    else:
        attendance_data = {
            "student_id": student_id,
            "name": student_name,
            "date": today_date_str,
            "time": current_time_str,
            "status": "Present"  # Default status for auto-logged attendance
        }
        attendance_collection.insert_one(attendance_data)
        print(f"Attendance logged for {student_name} at {current_time_str}.")
        return True

def get_student_info(name):
    """Retrieves student details from the database by name."""
    return students_collection.find_one({"name": name})

# --- Facial Recognition Thread ---
def recognize_and_log_thread():
    """Background thread to handle face recognition and attendance logging."""
    global is_attendance_running, students_present_today, attendance_frame, video_capture, lock

    video_capture = cv2.VideoCapture(0)
    known_faces_path = 'images'
    students_present_today = []
    
    print("Facial recognition thread started. Press 'Stop Attendance' to end.")
    
    while is_attendance_running:
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to grab frame from camera.")
            break
        
        try:
            results = DeepFace.find(
                img_path=frame,
                db_path=known_faces_path,
                model_name='VGG-Face',
                enforce_detection=False,
                detector_backend='opencv'
            )
            
            # Draw a bounding box around any detected faces
            face_objs = DeepFace.extract_faces(frame, detector_backend='opencv')
            for face_obj in face_objs:
                x, y, w, h = face_obj['facial_area']['x'], face_obj['facial_area']['y'], \
                             face_obj['facial_area']['w'], face_obj['facial_area']['h']
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            if results and 'identity' in results[0].columns:
                matched_identity_path = results[0].iloc[0]['identity']
                student_name = os.path.basename(os.path.dirname(matched_identity_path))
                
                with lock:
                    student_info = get_student_info(student_name)
                    if student_info and student_name not in students_present_today:
                        student_id = student_info.get("student_id")
                        if log_attendance_to_db(student_name, student_id):
                            students_present_today.append(student_name)
            
        except Exception as e:
            # This is normal if no faces are detected
            # print(f"DeepFace error: {e}")
            pass

        with lock:
            attendance_frame = frame.copy()

    # Clean up
    if video_capture:
        video_capture.release()
    attendance_frame = None
    students_present_today = []
    print("Facial recognition thread stopped.")

# --- Flask Routes and HTML Templates ---

# Inline HTML Templates (for simplicity, you can move these to a 'templates' folder)
HOME_HTML = """
    <h1>Attendance Management System</h1>
    <p>Select your portal:</p>
    <ul>
        <li><a href="/register">Student Registration</a></li>
        <li><a href="/teacher">Teacher Portal</a></li>
        <li><a href="/admin">Admin Portal</a></li>
    </ul>
"""

REGISTER_HTML = """
    <h1>Student Registration</h1>
    <form method="post" enctype="multipart/form-data">
        Name: <input type="text" name="name" required><br>
        Student ID: <input type="text" name="student_id" required><br>
        Photo: <input type="file" name="image" required><br>
        <input type="submit" value="Register Student">
    </form>
    <a href="/">Back to Home</a>
"""

TEACHER_DASHBOARD_HTML = """
    <h1>Teacher Portal</h1>
    <h2>Attendance for Today ({{ date }})</h2>
    <a href="/start_attendance" style="background-color: green; color: white; padding: 10px; text-decoration: none;">Start Live Attendance</a>
    <a href="/stop_attendance" style="background-color: red; color: white; padding: 10px; text-decoration: none;">Stop Attendance</a>
    <br><br>
    <table border="1">
        <tr>
            <th>Student ID</th>
            <th>Name</th>
            <th>Status</th>
            <th>Action</th>
        </tr>
        {% for student in students %}
        <tr>
            <td>{{ student.student_id }}</td>
            <td>{{ student.name }}</td>
            <td>
                {% if student.status %}
                    <span style="color: green;">{{ student.status }}</span>
                {% else %}
                    <span style="color: red;">Absent</span>
                {% endif %}
            </td>
            <td>
                {% if student.status != "Present" %}
                    <form action="/manual_override" method="post" style="display:inline;">
                        <input type="hidden" name="student_id" value="{{ student.student_id }}">
                        <input type="hidden" name="status" value="Present">
                        <button type="submit">Mark Present</button>
                    </form>
                {% endif %}
                {% if student.status == "Present" %}
                    <form action="/manual_override" method="post" style="display:inline;">
                        <input type="hidden" name="student_id" value="{{ student.student_id }}">
                        <input type="hidden" name="status" value="Absent">
                        <button type="submit">Mark Absent</button>
                    </form>
                {% endif %}
            </td>
        </tr>
        {% endfor %}
    </table>
"""

ADMIN_PORTAL_HTML = """
    <h1>Admin Portal</h1>
    <h2>All Students</h2>
    <table border="1">
        <tr>
            <th>Name</th>
            <th>Student ID</th>
            <th>Image Path</th>
        </tr>
        {% for student in students %}
        <tr>
            <td>{{ student.name }}</td>
            <td>{{ student.student_id }}</td>
            <td>{{ student.image_path }}</td>
        </tr>
        {% endfor %}
    </table>
"""

# --- Main Routes ---

@app.route('/')
def home():
    return render_template_string(HOME_HTML)

@app.route('/register', methods=['GET', 'POST'])
def register_student():
    if request.method == 'POST':
        name = request.form['name']
        student_id = request.form['student_id']
        image_file = request.files['image']
        
        if students_collection.find_one({"student_id": student_id}):
            return "Error: Student ID already exists.", 400
            
        # Create a directory for the student's images
        student_folder = os.path.join('images', name)
        os.makedirs(student_folder, exist_ok=True)
        image_path = os.path.join(student_folder, f"{student_id}.jpg")
        
        image_file.save(image_path)
        
        student_data = {
            "name": name,
            "student_id": student_id,
            "image_path": image_path
        }
        students_collection.insert_one(student_data)
        
        return redirect(url_for('home'))
    return render_template_string(REGISTER_HTML)

@app.route('/teacher')
def teacher_portal():
    today_date_str = datetime.now().strftime("%Y-%m-%d")
    
    # Get all students from the students collection
    all_students = list(students_collection.find({}))
    
    # Get attendance for today and merge with student list
    for student in all_students:
        record = attendance_collection.find_one({
            "student_id": student.get("student_id"),
            "date": today_date_str
        })
        if record:
            student['status'] = record.get("status", "Present")
        else:
            student['status'] = "Absent"
            
    return render_template_string(TEACHER_DASHBOARD_HTML, students=all_students, date=today_date_str)

@app.route('/manual_override', methods=['POST'])
def manual_override():
    student_id = request.form['student_id']
    status = request.form['status']
    today_date_str = datetime.now().strftime("%Y-%m-%d")
    
    # Find or create attendance record for today
    attendance_collection.update_one(
        { "student_id": student_id, "date": today_date_str },
        { "$set": { "status": status, "manual_override": True } },
        upsert=True  # Inserts a new record if one doesn't exist
    )
    
    return redirect(url_for('teacher_portal'))

@app.route('/admin')
def admin_portal():
    all_students = list(students_collection.find({}))
    return render_template_string(ADMIN_PORTAL_HTML, students=all_students)

# --- Live Attendance Routes ---

@app.route('/start_attendance')
def start_attendance():
    global is_attendance_running
    if not is_attendance_running:
        is_attendance_running = True
        thread = threading.Thread(target=recognize_and_log_thread)
        thread.daemon = True # Thread will exit when the main program exits
        thread.start()
        # Give the thread a moment to start
        time.sleep(2)
    return redirect(url_for('live_video_stream'))

@app.route('/stop_attendance')
def stop_attendance():
    global is_attendance_running
    is_attendance_running = False
    # Give the thread a moment to stop
    time.sleep(2)
    return redirect(url_for('teacher_portal'))

@app.route('/live_video_stream')
def live_video_stream():
    return render_template_string("""
        <h1>Live Attendance</h1>
        <img src="/video_feed" style="max-width: 100%;"><br>
        <a href="/stop_attendance">Stop Attendance</a>
        <br><br>
        <p>This page shows the live webcam feed for attendance.</p>
    """)

def generate_frames():
    global attendance_frame, lock
    while True:
        with lock:
            if attendance_frame is None:
                continue
            ret, buffer = cv2.imencode('.jpg', attendance_frame)
            frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    # Ensure the 'images' directory exists for deepface
    if not os.path.exists('images'):
        os.makedirs('images')
    app.run(debug=True)
