import tkinter as tk
import pyautogui

def update_position():
    x, y = pyautogui.position()
    label.config(text=f"X: {x}  Y: {y}")
    root.after(50, update_position)


def close(e):
    root.destroy()

root = tk.Tk()
root.title("")
root.overrideredirect(True)
root.attributes("-topmost", True)
root.attributes("-alpha", 0.8)
root.configure(bg="black")         # root bg matches label bg

root.geometry("+90+10")            # position only, no size

label = tk.Label(
    root,
    text="X: 0  Y: 0",
    font=("Consolas", 12),
    bg="black",
    fg="lime",
    padx=8, pady=4
)
label.pack()

root.bind("<Button-3>", close)
label.bind("<Button-3>", close) 

update_position()
root.mainloop()