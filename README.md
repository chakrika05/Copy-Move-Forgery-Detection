# Copy-Move Forgery Detection

## Overview
Copy-Move Forgery Detection is a digital image forensics project that identifies duplicated regions within an image. It helps detect image tampering by analyzing copied and pasted areas, ensuring image authenticity and supporting forensic investigations.

## Features
- Detects copy-move forgery in digital images
- Highlights duplicated/tampered regions
- User-friendly web interface using Flask
- Supports image upload and processing
- Fast and efficient image analysis using OpenCV

## Technologies Used
- Python
- Flask
- OpenCV
- NumPy
- HTML
- CSS

## Project Structure

```
Copy-Move-Forgery-Detection/
│
├── static/
│   ├── css/
│   ├── uploads/
│   └── output/
│
├── templates/
│   └── index.html
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository

```bash
git clone https://github.com/chakrika05/Copy-Move-Forgery-Detection.git
```

2. Navigate to the project directory

```bash
cd Copy-Move-Forgery-Detection
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Run the application

```bash
python app.py
```

5. Open your browser and visit

```
http://127.0.0.1:5000
```

## How It Works

1. Upload an image through the web interface.
2. The system extracts image features using computer vision techniques.
3. Similar regions within the image are identified and matched.
4. Potential forged areas are highlighted in the output image.
5. The processed image is displayed to the user.

## Applications

- Digital Image Forensics
- Fake Image Detection
- Media Verification
- Cyber Security
- Criminal Investigations
- News and Content Authentication

## Future Enhancements

- Deep Learning-based forgery detection
- Support for multiple forgery types
- Improved detection accuracy
- Real-time image analysis
- Batch image processing

## Author

Ambala Chakrika

GitHub: https://github.com/chakrika05

## Repository

https://github.com/chakrika05/Copy-Move-Forgery-Detection
