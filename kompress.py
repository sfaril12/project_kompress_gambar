import numpy as np
from PIL import Image
from flask import Flask, render_template, request, send_from_directory
import os
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['COMPRESSED_FOLDER'] = 'static/compressed'
app.config['MATRICES_FOLDER'] = 'static/matrices'

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def plot_matrix(matrix, title):
    plt.figure(figsize=(4, 4))
    plt.imshow(matrix, cmap='viridis')
    plt.title(title)
    plt.colorbar()
    img_buf = BytesIO()
    plt.savefig(img_buf, format='png', bbox_inches='tight')
    plt.close()
    img_buf.seek(0)
    return base64.b64encode(img_buf.read()).decode('ascii')

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('unggah.html', error='No file selected')
            
        file = request.files['file']
        k = int(request.form.get('k', 100))
        
        if file and allowed_file(file.filename):
            timestamp = str(int(time.time()))
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            os.makedirs(app.config['COMPRESSED_FOLDER'], exist_ok=True)
            os.makedirs(app.config['MATRICES_FOLDER'], exist_ok=True)

            # Save original image
            original_path = os.path.join(app.config['UPLOAD_FOLDER'], f'original_{timestamp}.jpg')
            file.save(original_path)
            
            # Process image
            img = Image.open(file.stream)
            img_array = np.array(img)
            compressed = np.zeros_like(img_array)
            matrix_images = []

            for channel in range(3):
                U, S, Vt = np.linalg.svd(img_array[:, :, channel], full_matrices=False)
                
                # Plot original matrices
                matrix_images.append(plot_matrix(U[:, :10], f'U Matrix (Channel {channel+1})'))
                matrix_images.append(plot_matrix(np.diag(S[:10]), f'S Matrix (Channel {channel+1})'))
                matrix_images.append(plot_matrix(Vt[:10, :], f'Vt Matrix (Channel {channel+1})'))
                
                # Truncate SVD
                Uk = U[:, :k]
                Sk = np.diag(S[:k])
                Vtk = Vt[:k, :]
                
                compressed[:, :, channel] = Uk @ Sk @ Vtk

            # Save compressed image
            compressed_img = Image.fromarray(compressed.astype(np.uint8))
            compressed_path = os.path.join(app.config['COMPRESSED_FOLDER'], f'compressed_{timestamp}.jpg')
            compressed_img.save(compressed_path)

            return render_template('hasil.html', 
                                 original_image=original_path,
                                 compressed_image=compressed_path,
                                 matrix_images=matrix_images,
                                 k=k,
                                 timestamp=timestamp)
    
    return render_template('unggah.html')

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['COMPRESSED_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)