import cv2
import numpy as np
def sobel_magnitude(sx, sy):
    return np.sqrt(sx**2 + sy**2).astype(np.uint8)
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return
    mode = 'o'
    sigma = 3
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        k = int(6 * sigma + 1)
        blurred = cv2.GaussianBlur(gray, (k, k), sigma)
        sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        sobel_x_disp = cv2.convertScaleAbs(sobel_x)
        sobel_y_disp = cv2.convertScaleAbs(sobel_y)
        mag = sobel_magnitude(sobel_x, sobel_y)
        _, sobel_thresh = cv2.threshold(mag, 50, 255, cv2.THRESH_BINARY)
        log = cv2.Laplacian(blurred, cv2.CV_64F)
        log_disp = cv2.convertScaleAbs(log)
        if mode == 'o':
            output = frame
        elif mode == 'x':
            output = sobel_x_disp
        elif mode == 'y':
            output = sobel_y_disp
        elif mode == 'm':
            output = mag
        elif mode == 's':
            output = sobel_thresh
        elif mode == 'l':
            output = log_disp
        else:
            output = frame
        cv2.putText(output, f"Mode: {mode} | sigma={sigma}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Webcam Edge Detection", output)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in [ord('o'), ord('x'), ord('y'), ord('m'), ord('s'), ord('l')]:
            mode = chr(key)
        elif key == ord('+'):
            sigma += 1
        elif key == ord('-'):
            sigma = max(1, sigma - 1)
    cap.release()
    cv2.destroyAllWindows()
if __name__ == "__main__":
    main()
