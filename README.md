# Human Detection and Counting from Video

## 1. Project Objective

The objective of this project is to detect humans in video footage
and estimate how many people are present in each frame.

The project uses two videos:
- Clip1: Main video used for annotation, model training and testing.
- Clip2: Hard video used to evaluate the pipeline under different
  visual conditions.

The system detects people, tracks them across frames and generates
person-count statistics.

## 2. Technologies Used

- Python
- OpenCV
- YOLO11n (Ultralytics)
- ByteTrack
- CVAT
- NumPy
- Pandas
- Matplotlib
- Google Colab

## 3. Project Methodology

### Step 1: Classical Human Detection

Background subtraction using OpenCV MOG2 was implemented.
Contours were extracted to identify moving regions.

This provides a classical baseline for comparison.

### Step 2: Human Detection Using YOLO

YOLO11n was used to detect people in video frames.

Approximately 150 frames from Clip1 were extracted and
automatically pre-annotated. The annotations were imported
into CVAT for correction.

A fine-tuned YOLO11n model was trained using the prepared
training dataset.

### Step 3: Human Tracking

ByteTrack was used with YOLO to maintain tracking IDs
for detected people across video frames.

Only the person class was selected.

### Step 4: Human Counting

The system calculates the number of detected people
in every frame.

It also counts unique tracking IDs observed throughout
each video as an estimate of distinct people.

### Step 5: Comparison of Two Videos

The same fine-tuned YOLO and ByteTrack settings were
used on Clip1 and Clip2.

Person counts were saved in CSV files and visualized
using Matplotlib.

## 4. Experimental Results

### Human Detection and Counting

| Metric | Clip1 (Main) | Clip2 (Hard) |
|---|---:|---:|
| Frames analysed | 167 | 121 |
| Average detections per frame | 4.45 | 2.97 |
| Maximum detections per frame | 9 | 6 |
| Minimum detections per frame | 1 | 1 |
| Unique tracking IDs | 31 | 24 |

These are model-generated results, not manually verified
counts of all actual people in the videos.

### Output Files

- results/bytetrack_person_count.csv
- results/clip2_person_count.csv
- results/final_human_detection_comparison.csv
- results/final_person_count_comparison.png

## 5. Classical Baseline

MOG2 background subtraction and contour detection were
implemented as a classical baseline.

A preliminary manual check on Clip1 frame 83 recorded
5 actual people and 2 moving regions detected by MOG2,
giving an absolute difference of 3.

This is a single-frame result, not a complete evaluation.

## 6. Model Evaluation and Limitations

The preliminary YOLO validation metrics were calculated
using automatically generated labels. They should not be
treated as independent accuracy measurements.

The tracking reference was initially created from
ByteTrack predictions. Therefore, the preliminary 100%
tracking scores are not valid independent tracking results.

Independent ground-truth annotations are still needed
for reliable detection mAP, tracking IDF1 and MOTA.

Other limitations include:
- Missed detections and false detections.
- Occlusion between people.
- Tracking ID switches.
- Changes in lighting and video conditions.
- Person counts may fluctuate between consecutive frames.

Unique tracking IDs are estimates and may not represent
the exact number of real-world individuals.

## 7. Conclusion

The project implements a video-based human detection
and counting pipeline using YOLO11n and ByteTrack.

It detects people in each frame, tracks them across the
video and produces person-count statistics.

The comparison between Clip1 and Clip2 demonstrates
how the number of detected people changes under
different video conditions.

Further independent annotation and evaluation are
required before claiming verified detection and
tracking accuracy.

## 8. Use of AI

AI assistance was used to help with code development,
debugging, explanations and project documentation.
The implementation and generated results were tested
in Google Colab.

## 9. Project Structure

yolo_project/
    best_yolo11n.pt
    results/
    tracking/
    independent_test/
    README.md
    requirements.txt
