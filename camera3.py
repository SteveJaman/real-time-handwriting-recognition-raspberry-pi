import cv2
from sense_hat import SenseHat
import time
import numpy as np
import tensorflow as tf

sense = SenseHat()
# Ensure the correct camera index for your setup (usually 0)
cam = cv2.VideoCapture(0)

sense.clear()

if not cam.isOpened():
    print("❌ Failed to open camera.")
    exit()

# Load the model once at the start
try:
    model = tf.keras.models.load_model('final_project.h5')
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

print("Press ESC or middle joystick button to exit.")

exit_requested = False

# Function to handle joystick exit, keeping this for a clean exit
def handle_joystick(event):
    global exit_requested
    if event.action == "pressed" and event.direction == "middle":
        exit_requested = True

sense.stick.direction_middle = handle_joystick

# Main loop for continuous operation
while not exit_requested:
    ret, frame = cam.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    # 1. Display the camera stream
    cv2.imshow("USB Camera Stream", frame)

    # 2. **Process the frame and run prediction**
    # --- Start of Continuous Processing ---
    # Convert to grayscale, resize, and normalize for the model
    gray_img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    X_img = cv2.resize(gray_img, (28, 28))
    Y_img = X_img / 255.0  # Use 255.0 for float division
    
    # Reshape for the model (batch_size, height, width, channels)
    Z_img = np.reshape(Y_img, (1, 28, 28, 1))
	
    # Run the prediction
    A = model.predict(Z_img, verbose=0) # verbose=0 silences output for each prediction
    B = np.argmax(A, axis=1)[0]
    C = np.max(A) * 100
    
    # 3. Output the results
    # print(f"Predicted Digit: {B}, Confidence: {C:.2f}%") # Uncomment to print every frame
   
    # Display the predicted digit on the Sense HAT
    sense.show_letter(str(B))
	
    # --- End of Continuous Processing ---
    # 4. Check for 'ESC' key press (ASCII 27)
    key = cv2.waitKey(1)
    if key == 27:
        exit_requested = True
		
    # 5. Small delay to prevent the loop from overwhelming the CPU
    time.sleep(0.01)
# Cleanup resources
print("\nShutting down...")
sense.clear()
cam.release()
cv2.destroyAllWindows()