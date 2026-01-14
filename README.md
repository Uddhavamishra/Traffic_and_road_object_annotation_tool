# Traffic & Road Object Annotation Assistant

A professional-grade computer vision tool designed to curate high-quality datasets for Autonomous Driving models. This application facilitates the manual annotation of road objects (Cars, Pedestrians, Signs) and includes a robust Quality Assurance (QA) audit module to ensure label accuracy.

## Key Features

- **Efficient Data Annotation**: Rapidly draw bounding boxes around objects of interest using a streamlined OpenCV interface.
- **YOLO Format Support**: Automatically saves annotations in the industry-standard YOLO format (class, x_center, y_center, width, height) with normalized coordinates.
- **Quality Assurance Workflow**: Dedicated `quality_audit.py` script to visually verify and validate object labels, ensuring high dataset integrity.
- **Customizable Classes**: easily configured via `classes.txt` to adapt to different labeling tasks.

## Technical Skills Demonstrated

- **Computer Vision**: Image processing and coordinate normalization using `opencv-python`.
- **Data Pipeline Management**: File system handling for organizing large image datasets and corresponding text labels.
- **Quality Assurance**: Implementation of an audit loop to simulate real-world data validation processes required for production ML models.
- **Python Scripting**: lightweight, dependency-minimal tool creation.

## Installation

1. Clone the repository.
2. Install the required dependency:
   ```bash
   pip install opencv-python
   ```

## Usage

### 1. Setup
- Place your dataset images (.jpg, .png) in the `images/` directory.
- Verify or update `classes.txt` with your desired object classes.

### 2. Annotation Tool (`annotator.py`)
Run the main script:
```bash
python annotator.py
```
- **Draw**: Click and drag the left mouse button to create a bounding box.
- **Class Implementation**: Press keys `0`-`9` to switch active class (displayed on screen).
- **Navigation**: Press `n` or `d` for next image (auto-saves), `p` or `a` for previous.
- **Controls**: `c` to clear, `s` to save manually, `q` to quit.

### 3. Quality Audit (`quality_audit.py`)
Run the validation script to check your work:
```bash
python quality_audit.py
```
- Iterates through the images and overlays the saved labels in Green.
- Verify that boxes tightly fit the objects and classes are correct.

## Directory Structure
```
.
├── classes.txt          # Object class definitions
├── annotator.py         # Main labeling tool
├── quality_audit.py     # Label verification tool
├── images/              # Input images folder
└── labels/              # Output labels folder
```

## License
MIT
