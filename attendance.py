import cv2
import os
from deepface import DeepFace
from datetime import datetime
import pandas as pd

# This script is a modified version to use DeepFace instead of face_recognition

def run_attendance_system_deepface():
    # Store names of students who have already been marked present
    students_present_today = []
    
    # Load known faces and their unique IDs from a directory.
    # We will assume a simple directory structure for this example.
    # In a real system, you'd use a database.
    known_faces_path = 'images'
    
    # Initialize webcam
    video_capture = cv2.VideoCapture(0)

    print("Press 'q' to quit.")
    print("Using DeepFace for attendance tracking. This may take a moment to initialize.")

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Convert frame to a format DeepFace can use
        # DeepFace can analyze a frame directly, but it's a bit slow.
        # This will detect faces and verify them against the 'images' directory.
        try:
            # The verify function can be used to compare a live face with a known face
            # This will process the live video feed.
            # We are using the verify function to check if the face in the frame
            # belongs to any of the images in the known_faces_path.
            
            # DeepFace.find returns a list of dataframes, with each dataframe containing
            # the results for a detected face.
            result = DeepFace.find(
                img_path=frame, 
                db_path=known_faces_path, 
                model_name='VGG-Face', 
                enforce_detection=False
            )

            # Check if any faces were found and if a match was made
            if len(result) > 0 and 'identity' in result[0].columns:
                # Get the name of the matched person from the result
                matched_identity_path = result[0].iloc[0]['identity']
                name = os.path.basename(os.path.dirname(matched_identity_path))
                
                # You can also get other info like distance etc.
                # distance = result[0].iloc[0]['VGG-Face_euclidean']
                
                if name != "Unknown" and name not in students_present_today:
                    print(f"Attendance marked for: {name}")
                    students_present_today.append(name)
                    
                    # Log attendance to a CSV file (same as before)
                    now = datetime.now()
                    current_time = now.strftime("%H:%M:%S")
                    current_date = now.strftime("%Y-%m-%d")
                    
                    file_exists = os.path.isfile('attendance_log.csv')
                    with open('attendance_log.csv', 'a') as f:
                        if not file_exists:
                            f.write("Student_Name,Date,Time\n")
                        f.write(f"{name},{current_date},{current_time}\n")

                # You can add logic here to draw a box around the face
                # DeepFace provides face locations, but they are not as straightforward
                # as in face_recognition. You would need to add separate face detection.
                # For simplicity, we will skip drawing the box for now.

        except Exception as e:
            # DeepFace can throw errors if no face is detected or if an issue occurs
            # print(f"Error: {e}")
            pass

        # Display the resulting image
        cv2.imshow('Face Recognition Attendance', frame)

        # Break the loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release handle to the webcam
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_attendance_system_deepface()