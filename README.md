# Notes

- can find another dataset ( indian )
- not indian dataset
- test dataest can also have missle launchers, trucks, etc. also


about train dataset:
- 6177 images, all exactly 472×303 px
- Every image has a paired JSON label
- 6026 images → 1 plate labeled
- 151 images → 2 plates labeled (two vehicles visible, or motorcycle + car)
- Only one class: class_id: 1 = license plate bounding box



# Train DATASET: https://drive.google.com/drive/folders/1WbPByyLoxGf27nT3MC4-Nytns5cKUQd-

# MISSION:

Detect vehicles in images or video frames
Identify and localize Indian vehicle license plates (ABC-1234 format)
Recognize license plate text (ANPR)
Generate structured, actionable outputs
Be deployed as a working application (local, cloud, or edge device)


# resources:


- https://www.youtube.com/watch?v=Fym4hoaoreE
- https://www.youtube.com/watch?v=_fJAzgP6n3E
- https://github.com/parvatijay2901/Automatic-Number-plate-detection-for-Indian-vehicles
- https://docs.opencv.org/master/
- https://github.com/anuj-badhwar/Indian-Number-Plate-Recognition-System
- https://viso.ai/computer-vision/automatic-number-plate-recognition-anpr/
- https://github.com/Tkvmaster/ANPR-System
- https://www.slideshare.net/slideshow/automatic-number-plate-recognition-58697516/58697516


- https://arxiv.org/abs/2509.25164
- https://docs.ultralytics.com/models/yolo26/
- https://github.com/lavanyashree2805/yolov8-license-plate-india
- https://www.researchgate.net/publication/385535133_License_Plate_Detection_using_YOLO_v8_and_Performance_Evaluation_of_EasyOCR_PaddleOCR_and_Tesseract 
- https://www.researchgate.net/publication/369309033_Edge-Computing-Facilitated_Nighttime_Vehicle_Detection_Investigations_With_CLAHE-Enhanced_Images 
– https://universe.roboflow.com/datacluster-labs-agryi/indian-number-plates-9oobq
- https://www.kaggle.com/datasets/deepakat002/indian-vehicle-number-plate-yolo-annotation
- https://www.ijcaonline.org/archives/volume187/number48/real-time-indian-number-plate-recognition-with-yolov11-and-easyocr-a-vision-based-pipeline/ (outdated)



### some very rough idea of the workflow - will definetly chamge

Core Components and Workflow
Image Acquisition: Capturing images using cameras (CCTV, webcams, or ESP32-CAM).
Preprocessing: Grayscale conversion, noise reduction (bilateral filtering), and edge detection (Sobel).
Plate Detection: Utilizing YOLO models to locate the bounding box of the license plate.
Character Recognition (OCR): Using Tesseract or EasyOCR to read text from the cropped plate image.
Database Management: Storing recognized text with timestamps in CSV files or databases for security or parking applications.