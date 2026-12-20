
import cv2
import numpy as np

# -------------------------------
# 1. Video Input
# -------------------------------

cap = cv2.VideoCapture(
    "D:/Python/image_process/projects/object_detection/videos/inputs/test.mp4"
)

if not cap.isOpened():
    print("Cannot open video")
    exit()

ret, prev_frame = cap.read()

if not ret:
    print("Cannot read video")
    cap.release()
    exit()

# Video properties
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

height, width = prev_frame.shape[:2]

# -------------------------------
# 2. Video Writers
# -------------------------------

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

out_marked = cv2.VideoWriter(
    "marked_output.mp4",
    fourcc,
    fps,
    (width, height)
)

out_threshold = cv2.VideoWriter(
    "threshold_output.mp4",
    fourcc,
    fps,
    (width, height)
)

if not out_marked.isOpened() or not out_threshold.isOpened():
    print("Cannot create output videos")
    cap.release()
    out_marked.release()
    out_threshold.release()
    exit()

# -------------------------------
# 3. Preprocessing
# -------------------------------

prev_gray = cv2.cvtColor(
    prev_frame,
    cv2.COLOR_BGR2GRAY
)

prev_blur = cv2.GaussianBlur(
    prev_gray,
    (5, 5),
    0
)

kernel = np.ones((3, 3), np.uint8)

# -------------------------------
# 4. Main Loop
# -------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # Frame Differencing
    diff = cv2.absdiff(prev_blur, blur)

    # Threshold
    _, thresh = cv2.threshold(
        diff,
        25,
        255,
        cv2.THRESH_BINARY
    )

    # Morphological Operations
    thresh = cv2.morphologyEx(
        thresh,
        cv2.MORPH_OPEN,
        kernel
    )

    thresh = cv2.dilate(
        thresh,
        kernel,
        iterations=2
    )

    # Find Contours
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    object_count = 0

    # Object Detection
    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 500:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        object_count += 1

    # Display Object Count
    cv2.putText(
        frame,
        f"Objects: {object_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    # -------------------------------
    # 5. Save Outputs
    # -------------------------------

    thresh_bgr = cv2.cvtColor(
        thresh,
        cv2.COLOR_GRAY2BGR
    )

    out_marked.write(frame)

    out_threshold.write(thresh_bgr)

    # Update Previous Frame
    prev_blur = blur.copy()

    # Display
    cv2.imshow("Motion Detection", frame)
    cv2.imshow("Threshold", thresh)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -------------------------------
# 6. Release Resources
# -------------------------------

cap.release()

out_marked.release()
out_threshold.release()

cv2.destroyAllWindows()

print("Videos saved successfully!")
