import os
import io
import base64
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from PIL import Image
import joblib
import traceback

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Load the model
try:
    model = joblib.load('handwriting_model.pkl')
    print("✅ Model loaded successfully")
    print("📊 Model keys:", list(model.keys()))
    
    # Extract parameters
    w1 = model['w1']
    b1 = model['b1']
    w2 = model['w2']
    b2 = model['b2']
    classes = model.get('classes', "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    
    print(f"✅ Number of classes: {len(classes)}")
    print(f"✅ Model shapes - w1: {w1.shape}, b1: {b1.shape}, w2: {w2.shape}, b2: {b2.shape}")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print(traceback.format_exc())
    model = None
    w1 = b1 = w2 = b2 = None
    classes = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Neural network functions
def softmax(Z):
    expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return expZ / np.sum(expZ, axis=0, keepdims=True)

def forwardPropagation(X, params):
    """Forward propagation"""
    w1, b1, w2, b2 = params
    
    Z1 = np.dot(w1, X) + b1
    A1 = np.tanh(Z1)
    Z2 = np.dot(w2, A1) + b2
    A2 = softmax(Z2)
    
    return Z1, A1, Z2, A2

def preprocess_image(image):
    """Preprocess image for prediction"""
    try:
        # 1. Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')
        
        # 2. Resize to 28x28
        image = image.resize((28, 28))
        
        # 3. Convert to numpy array
        img_array = np.array(image, dtype=np.float32)
        
        # 4. Normalize to [0, 1]
        img_array = img_array / 255.0
        
        # 5. Flatten to (784, 1)
        img_array = img_array.flatten().reshape(-1, 1)
        
        print(f"✅ Preprocessed image - Shape: {img_array.shape}, Min: {img_array.min():.4f}, Max: {img_array.max():.4f}, Mean: {img_array.mean():.4f}")
        
        return img_array
    except Exception as e:
        print(f"❌ Error in image preprocessing: {e}")
        raise

# ============================================================
# ROUTES
# ============================================================

@app.route("/")
def index():
    """Serve the HTML file"""
    print("📄 Serving index.html")
    return send_from_directory('.', 'index.html')

@app.route('/status', methods=['GET'])
def status():
    """Health check endpoint - CRITICAL FOR HTML TO WORK"""
    print("🔍 Status check requested")
    model_status = "Loaded" if model is not None else "Not Loaded"
    return jsonify({
        'message': 'Prediction API is running.',
        'status': 'ok',
        'model_status': model_status,
        'classes': classes
    }), 200

@app.route('/api/health', methods=['GET'])
def health_check():
    """Detailed health check"""
    print("🏥 Health check requested")
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'classes': classes,
        'w1_shape': str(w1.shape) if w1 is not None else None,
        'w2_shape': str(w2.shape) if w2 is not None else None
    })

@app.route('/test_predict', methods=['POST', 'OPTIONS'])
def test_predict():
    """Test prediction endpoint - accepts base64 image from canvas"""
    if request.method == 'OPTIONS':
        # Handle preflight request
        return '', 204
    
    print("🎨 Canvas prediction requested")
    
    if model is None or w1 is None:
        print("❌ Model not loaded")
        return jsonify({'error': 'Model not loaded', 'success': False}), 500
    
    try:
        data = request.get_json()
        
        if 'image' not in data:
            print("❌ No image data in request")
            return jsonify({'error': 'No image data provided', 'success': False}), 400
        
        # Decode base64 image
        image_data = data['image']
        if ";base64," in image_data:
            _, base64_data = image_data.split(";base64,")
        else:
            base64_data = image_data
        
        print(f"📥 Received base64 data, length: {len(base64_data)}")
        
        image_bytes = base64.b64decode(base64_data)
        img = Image.open(io.BytesIO(image_bytes))
        
        # Preprocess and predict
        img_processed = preprocess_image(img)
        params = [w1, b1, w2, b2]
        _, _, _, A2 = forwardPropagation(img_processed, params)
        prediction_idx = np.argmax(A2, 0)[0]
        prediction = classes[prediction_idx]
        confidence = float(np.max(A2) * 100)
        
        print(f"✅ Prediction: {prediction}, Confidence: {confidence:.2f}%")
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'confidence': round(confidence, 2),
            'cached': False
        })
        
    except Exception as e:
        error_msg = f"Error making prediction: {str(e)}"
        print(f"❌ {error_msg}")
        print(traceback.format_exc())
        return jsonify({
            'error': error_msg,
            'success': False
        }), 500

@app.route('/api/predict', methods=['POST', 'OPTIONS'])
def predict_file():
    """Prediction endpoint - accepts file upload"""
    if request.method == 'OPTIONS':
        # Handle preflight request
        return '', 204
    
    print("📁 File upload prediction requested")
    
    if 'image' not in request.files:
        print("❌ No image file in request")
        return jsonify({'error': 'No image provided', 'success': False}), 400
    
    file = request.files['image']
    if file.filename == '':
        print("❌ Empty filename")
        return jsonify({'error': 'No selected file', 'success': False}), 400
    
    if not file or not allowed_file(file.filename):
        print(f"❌ File type not allowed: {file.filename}")
        return jsonify({'error': 'File type not allowed', 'success': False}), 400
    
    try:
        if model is None or w1 is None:
            print("❌ Model not loaded")
            return jsonify({'error': 'Model not loaded', 'success': False}), 500
        
        print(f"📥 Processing file: {file.filename}")
        
        # Read and preprocess the image
        img = Image.open(io.BytesIO(file.read()))
        img_processed = preprocess_image(img)
        
        # Make prediction
        params = [w1, b1, w2, b2]
        _, _, _, A2 = forwardPropagation(img_processed, params)
        prediction_idx = np.argmax(A2, 0)[0]
        prediction = classes[prediction_idx]
        confidence = float(np.max(A2) * 100)
        
        print(f"✅ Prediction: {prediction}, Confidence: {confidence:.2f}%")
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'confidence': round(confidence, 2),
            'cached': False
        })
        
    except Exception as e:
        error_msg = f"Error making prediction: {str(e)}"
        print(f"❌ {error_msg}")
        print(traceback.format_exc())
        return jsonify({
            'error': error_msg,
            'success': False
        }), 500

# Dummy auth endpoints (HTML expects these but doesn't require them)
@app.route('/api/register', methods=['POST'])
def register():
    print("ℹ️ Register endpoint called (dummy)")
    return jsonify({'success': True, 'message': 'Registration disabled'})

@app.route('/api/login', methods=['POST'])
def login():
    print("ℹ️ Login endpoint called (dummy)")
    return jsonify({'success': True, 'message': 'Login disabled'})

@app.route('/api/logout', methods=['POST'])
def logout():
    print("ℹ️ Logout endpoint called (dummy)")
    return jsonify({'success': True, 'message': 'Logged out'})

@app.route('/api/check_auth', methods=['GET'])
def check_auth():
    print("ℹ️ Auth check endpoint called (dummy)")
    return jsonify({'authenticated': False})

# ============================================================
# START SERVER
# ============================================================

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 HANDWRITING RECOGNITION SERVER")
    print("="*60)
    print(f"📦 Model Status: {'✅ Loaded' if model is not None else '❌ NOT LOADED'}")
    print(f"🌐 Server URL: http://localhost:5000")
    print(f"📊 Classes: {len(classes)} ({classes[:10]}...)")
    print("="*60)
    print("\n💡 Open your browser and go to: http://localhost:5000")
    print("🛑 Press CTRL+C to stop the server\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)