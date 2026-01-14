
import cv2
import os
import sys

# Constants
WINDOW_NAME = 'Traffic & Road Object Annotation Assistant'
IMAGE_DIR = 'images'
LABEL_DIR = 'labels'
CLASSES_FILE = 'classes.txt'
COLORS = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (255, 255, 0), (0, 255, 255), (255, 0, 255), (255, 255, 255), (128, 128, 128), (0, 0, 0), (128, 0, 0)]

# Global variables
drawing = False
ix, iy = -1, -1
current_image_index = 0
images = []
classes = []
current_class_id = 0
bboxes = [] # List of tuples: (class_id, x_center, y_center, width, height)
scale = 1.0 # Scale for display

def load_classes():
    global classes
    if not os.path.exists(CLASSES_FILE):
        print(f"Error: {CLASSES_FILE} not found.")
        return False
    with open(CLASSES_FILE, 'r') as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]
    return True

def load_images():
    global images
    if not os.path.exists(IMAGE_DIR):
        print(f"Error: Directory '{IMAGE_DIR}' not found.")
        try:
            os.makedirs(IMAGE_DIR)
            print(f"Created '{IMAGE_DIR}'. Please add images to this folder.")
        except OSError as e:
            print(f"Could not create directory '{IMAGE_DIR}': {e}")
        return False
        
    supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    images = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(supported_extensions)]
    images.sort()
    
    if not images:
        print(f"No images found in '{IMAGE_DIR}'. Please add .jpg or .png files.")
        return False
    return True

def get_label_path(image_name):
    if not os.path.exists(LABEL_DIR):
        try:
            os.makedirs(LABEL_DIR)
        except OSError:
            pass
            
    base_name = os.path.splitext(image_name)[0]
    return os.path.join(LABEL_DIR, base_name + '.txt')

def load_labels(image_name):
    global bboxes
    bboxes = []
    label_path = get_label_path(image_name)
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) == 5:
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        bboxes.append([class_id, x_center, y_center, width, height])
                    except ValueError:
                        continue

def save_labels(image_name):
    label_path = get_label_path(image_name)
    with open(label_path, 'w') as f:
        for bbox in bboxes:
            f.write(f"{bbox[0]} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f} {bbox[4]:.6f}\n")
    print(f"Saved {len(bboxes)} labels to {label_path}")

def draw_info(img):
    # Overlay text info
    font = cv2.FONT_HERSHEY_SIMPLEX
    h, w = img.shape[:2]
    
    # Background for top text
    cv2.rectangle(img, (0, 0), (w, 40), (0, 0, 0), -1)
    
    text = f"Image: {current_image_index + 1}/{len(images)} | Class: {current_class_id} ({classes[current_class_id]})"
    cv2.putText(img, text, (10, 25), font, 0.7, (255, 255, 255), 2)
    
    # Instructions at bottom
    cv2.rectangle(img, (0, h-30), (w, h), (0, 0, 0), -1)
    instructions = "[n]ext [p]rev [c]lear [u]ndole [s]ave [q]uit | Right-Click to Delete"
    cv2.putText(img, instructions, (10, h - 10), font, 0.5, (0, 255, 255), 1)

def draw_bboxes(img):
    h, w = img.shape[:2]
    for i, bbox in enumerate(bboxes):
        class_id, xc, yc, bw, bh = bbox
        color = COLORS[class_id % len(COLORS)]
        
        # Convert YOLO format back to corners (relative to CURRENT display image size)
        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)
        
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        
        label = classes[class_id] if class_id < len(classes) else str(class_id)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

def mouse_callback(event, x, y, flags, param):
    global drawing, ix, iy, bboxes
    
    # Get current display dimensions
    disp_h, disp_w = param['disp_shape']
    
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_RBUTTONDOWN:
        # Delete box under cursor
        found_idx = -1
        # Check from newest to oldest
        for i in range(len(bboxes) - 1, -1, -1):
            class_id, xc, yc, bw, bh = bboxes[i]
            # Convert to display coordinates
            bx1 = (xc - bw / 2) * disp_w
            by1 = (yc - bh / 2) * disp_h
            bx2 = (xc + bw / 2) * disp_w
            by2 = (yc + bh / 2) * disp_h
            
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                found_idx = i
                break
        
        if found_idx != -1:
            del bboxes[found_idx]
            print(f"Deleted box index {found_idx}")

    elif event == cv2.EVENT_LBUTTONUP:
        if not drawing: return
        drawing = False
        
        # Normalize coordinates relative to DISPLAY size
        # (This correctly maps back to the 0-1 range of the original image)
        x1 = min(ix, x)
        y1 = min(iy, y)
        x2 = max(ix, x)
        y2 = max(iy, y)
        
        # Avoid zero-size boxes
        if x2 - x1 < 5 or y2 - y1 < 5:
            return

        w = x2 - x1
        h = y2 - y1
        
        # Convert to YOLO format (normalized to 0-1)
        x_center = (x1 + w / 2) / disp_w
        y_center = (y1 + h / 2) / disp_h
        width_norm = w / disp_w
        height_norm = h / disp_h
        
        # Clamp values to 0-1
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width_norm = max(0, min(1, width_norm))
        height_norm = max(0, min(1, height_norm))
        
        bboxes.append([current_class_id, x_center, y_center, width_norm, height_norm])
        print(f"Added box: Class {current_class_id}")

def main():
    global current_image_index, current_class_id, bboxes, scale
    
    if not load_classes():
        return
    if not load_images():
        return

    print("--------------------------------------------------")
    print(" Traffic & Road Object Annotation Assistant")
    print("--------------------------------------------------")
    print(" Controls:")
    print("  Mouse Drag  : Draw bounding box")
    print("  Right-Click : Delete box under cursor")
    print("  0-9         : Select class ID")
    print("  n / d       : Next image (saves current)")
    print("  p / a       : Previous image")
    print("  u           : Undo (remove last box)")
    print("  c           : Clear all boxes for image")
    print("  s           : Save manually")
    print("  q           : Quit")
    print("--------------------------------------------------")

    cv2.namedWindow(WINDOW_NAME)
    
    # Target screen size (max width/height)
    TARGET_W, TARGET_H = 1280, 720

    while True:
        if current_image_index < 0:
            current_image_index = 0
        if current_image_index >= len(images):
            current_image_index = len(images) - 1

        img_name = images[current_image_index]
        img_path = os.path.join(IMAGE_DIR, img_name)
        
        img = cv2.imread(img_path)
        if img is None:
            print(f"Could not read image: {img_path}")
            current_image_index += 1
            if current_image_index >= len(images): break
            continue

        if not bboxes: 
             load_labels(img_name)

        # Handle Scaling for large images
        h, w = img.shape[:2]
        scale_w = TARGET_W / w
        scale_h = TARGET_H / h
        scale = min(scale_w, scale_h, 1.0) # Downscale only, don't upscale

        if scale < 1.0:
            display_img = cv2.resize(img, (int(w * scale), int(h * scale)))
        else:
            display_img = img.copy()

        # Update shapes for callback logic
        disp_h, disp_w = display_img.shape[:2]
        
        draw_bboxes(display_img)
        draw_info(display_img)
        
        cv2.imshow(WINDOW_NAME, display_img)
        cv2.setMouseCallback(WINDOW_NAME, mouse_callback, {'disp_shape': (disp_h, disp_w)})
        
        key = cv2.waitKey(20) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('n') or key == ord('d'):
            save_labels(img_name)
            bboxes = []
            current_image_index += 1
            if current_image_index < len(images):
                 load_labels(images[current_image_index])
        elif key == ord('p') or key == ord('a'):
            save_labels(img_name)
            bboxes = []
            current_image_index -= 1
        elif key == ord('s'):
            save_labels(img_name)
        elif key == ord('u'):
            if bboxes:
                bboxes.pop()
                print("Undo: Removed last box.")
        elif key == ord('c'):
            bboxes = []
            print("Cleared annotations.")
        elif ord('0') <= key <= ord('9'):
            idx = key - ord('0')
            if idx < len(classes):
                current_class_id = idx
                print(f"Selected Class: {idx} - {classes[idx]}")

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
