import os
import glob
count = 1
folder = r"C:\Users\abhas\Documents\Abdurrahmans real code"
while True:
    os.remove("C:\\Users\\abhas\\Documents\\Abdurrahmans real code\\screenshot" + str(count) + ".png")
    files = glob.glob(folder + "\\screenshot*.png")

    if len(files) == 0:
        break
    count += 1
