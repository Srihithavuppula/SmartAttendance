import tkinter as tk
from capture_faces import capture_faces
from recognize_atten import mark_attendance

root = tk.Tk()
root.title("Smart Attendance System")
root.geometry("400x260")
root.resizable(False, False)

title = tk.Label(root, text="Smart Attendance System",
                 font=("Arial", 16, "bold"))
title.pack(pady=20)

btn1 = tk.Button(root, text="Capture Faces",
                 width=25, command=capture_faces)
btn1.pack(pady=10)

btn2 = tk.Button(root, text="Mark Attendance",
                 width=25, command=mark_attendance)
btn2.pack(pady=10)

btn3 = tk.Button(root, text="Exit",
                 width=25, command=root.destroy)
btn3.pack(pady=10)

root.mainloop()
