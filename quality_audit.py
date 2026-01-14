
import cv2
import os

# Constants
WINDOW_NAME = 'Quality Audit - Verification Mode'
IMAGE_DIR = 'images'
LABEL_DIR = 'labels'
CLASSES_FILE = 'classes.txt'
COLORS = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (255, 255, 0), (0, 255, 255)]

def load_classes():
    if not os.path.exists(CLASSES_FILE):
        print(f"Error: {CLASSES_FILE} not found.")
        return []
    with open(CLASSES_FILE, 'r') as f:
        return [line.strip() for line in f.readlines() if line.strip()]

def main():
    classes = load_classes()
    if not classes:
        return

    if not os.path.exists(IMAGE_DIR):
        print(f"Error: Directory '{IMAGE_DIR}' not found.")
        return

    images = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    images.sort()
    
    if not images:
        print("No images found to audit.")
        return

    print("--------------------------------------------------")
    print(" Quality Audit Tool")
    print("--------------------------------------------------")
    print(" Target: Visual verification of YOLO labels.")
    print(" Press any key to next image.")
    print(" Press 'q' to quit.")
    print("--------------------------------------------------")

    # Target screen size (max width/height)
    TARGET_W, TARGET_H = 1280, 720

    for img_name in images:
        img_path = os.path.join(IMAGE_DIR, img_name)
        img = cv2.imread(img_path)
        
        if img is None:
            continue
            
        h, w = img.shape[:2]
        
        # Handle Scaling for large images
        scale_w = TARGET_W / w
        scale_h = TARGET_H / h
        scale = min(scale_w, scale_h, 1.0)

        if scale < 1.0:
            display_img = cv2.resize(img, (int(w * scale), int(h * scale)))
        else:
            display_img = img.copy()

        disp_h, disp_w = display_img.shape[:2]
        
        # Check for label file
        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(LABEL_DIR, label_name)
        
        has_labels = False
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    try:
                        parts = line.strip().split()
                        if len(parts) < 5: continue
                        class_id = int(parts[0])
                        xc = float(parts[1])
                        yc = float(parts[2])
                        bw = float(parts[3])
                        bh = float(parts[4])
                        
                        # Denormalize relative to DISPLAY size
                        x1 = int((xc - bw / 2) * disp_w)
                        y1 = int((yc - bh / 2) * disp_h)
                        x2 = int((xc + bw / 2) * disp_w)
                        y2 = int((yc + bh / 2) * disp_h)
                        
                        color = (0, 255, 0) # Green for verified
                        cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 2)
                        
                        label_text = classes[class_id] if class_id < len(classes) else str(class_id)
                        cv2.putText(display_img, label_text, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        has_labels = True
                    except (ValueError, IndexError):
                        pass
        
        # Audit Overlay
        status_text = "LABELED" if has_labels else "MISSING LABELS"
        status_color = (0, 255, 0) if has_labels else (0, 0, 255)
        
        # Draw semi-transparent background for text
        cv2.rectangle(display_img, (0, 0), (disp_w, 40), (0, 0, 0), -1)
        cv2.putText(display_img, f"Audit: {status_text} | File: {img_name}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(display_img, "Press any key for NEXT / 'q' to QUIT", (10, disp_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow(WINDOW_NAME, display_img)
        key = cv2.waitKey(0)
        if key == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
