import os
from flask import Flask, render_template, request, send_from_directory
from PIL import Image
from realesrgan import RealESRGAN
from gfpgan import GFPGANer
import torch

# Setup Flask
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Setup device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load models
sr_model = RealESRGAN(device, scale=4)
sr_model.load_weights('weights/RealESRGAN_x4.pth')

gfpgan = GFPGANer(
    model_path='weights/GFPGANv1.4.pth',
    upscale=2,
    arch='clean',
    channel_multiplier=2
)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            # Open image
            img = Image.open(filepath).convert("RGB")

            # Step 1: Super-resolution
            sr_img = sr_model.predict(img)

            # Step 2: Face restoration
            _, _, face_enhanced_img = gfpgan.enhance(
                sr_img, has_aligned=False, only_center_face=False, paste_back=True
            )

            # Save result
            result_path = os.path.join(RESULT_FOLDER, "enhanced_" + file.filename)
            face_enhanced_img.save(result_path)

            return render_template("index.html", 
                                   input_img=filepath, 
                                   output_img=result_path)

    return render_template("index.html")

@app.route('/static/<path:filename>')
def staticfiles(filename):
    return send_from_directory("static", filename)

if __name__ == "__main__":
    # Run on port 19299 instead of default 5000
    app.run(host="0.0.0.0", port=19139, debug=True)
