import math
import cv2
import cvzone
from cvzone.ColorModule import ColorFinder
import numpy as np

cap = cv2.VideoCapture("vid (4).mp4")

if not cap.isOpened():
    print("Error: VideoCapture failed to open. Check path and file.")
    raise SystemExit

myColorFinder = ColorFinder(False)
hsvVals = {'hmin': 8, 'smin': 96, 'vmin': 115, 'hmax': 14, 'smax': 255, 'vmax': 255}


posListX, posListY = [], []
prediction = False

while True:
    success, img = cap.read()

    if not success or img is None:
       
        print("Info: no more frames or failed to read frame — exiting loop.")
        break

    if img.shape[0] >= 900:
        frame = img[0:900, :]
    else:
        frame = img.copy()


    imgColor, mask = myColorFinder.update(frame, hsvVals)

   
    imgContours, contours = cvzone.findContours(frame, mask, minArea=500)

    if contours:
        # center is (x,y)
        cx = int(contours[0]['center'][0])
        cy = int(contours[0]['center'][1])
        posListX.append(cx)
        posListY.append(cy)

    if len(posListX) >= 3:  
      
        try:
            A, B, C = np.polyfit(posListX, posListY, 2)
        except Exception as e:
            print("polyfit error:", e)
            A = B = C = None

        if A is not None:
          
            for i, (posX, posY) in enumerate(zip(posListX, posListY)):
                pos = (int(posX), int(posY))
                cv2.circle(imgContours, pos, 8, (0, 255, 0), cv2.FILLED)
                if i > 0:
                    prev = (int(posListX[i - 1]), int(posListY[i - 1]))
                    cv2.line(imgContours, pos, prev, (0, 255, 0), 3)

            height, width = imgContours.shape[:2]
            for x in range(0, width, 5):   
                y_f = A * x ** 2 + B * x + C
                y = int(y_f)
                if 0 <= y < height:
                    cv2.circle(imgContours, (x, y), 2, (255, 0, 255), cv2.FILLED)

            
            if len(posListX) < 10:
                a, b, c = A, B, C - 590
           
                disc = b * b - 4 * a * c
                if a != 0 and disc >= 0:
                    x_root1 = int((-b - math.sqrt(disc)) / (2 * a))
                    x_root2 = int((-b + math.sqrt(disc)) / (2 * a))
              
                    x_candidate = None
                    for xr in (x_root1, x_root2):
                        if 0 <= xr <= width:
                            x_candidate = xr
                            break
                    if x_candidate is not None:
                        prediction = 330 < x_candidate < 430
                    else:
                        prediction = False
                else:
                    prediction = False

            if prediction:
                cvzone.putTextRect(imgContours, "Basket", (50, 150),
                                   scale=3, thickness=3, colorR=(0, 200, 0), offset=10)
            else:
                cvzone.putTextRect(imgContours, "No Basket", (50, 150),
                                   scale=3, thickness=3, colorR=(0, 0, 200), offset=10)

    try:
        imgContours = cv2.resize(imgContours, (0, 0), fx=0.7, fy=0.7)
    except Exception:
    
        imgContours = cv2.resize(frame, (0, 0), fx=0.7, fy=0.7)

    cv2.imshow("ImageColor", imgContours)
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
