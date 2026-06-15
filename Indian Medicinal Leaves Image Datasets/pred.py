import tkinter as tk
from tkinter import filedialog, Label, Button, Text
from PIL import Image, ImageTk
import numpy as np
from keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import json
import os


# Load the trained model and class mappingP
model = load_model('best_model2.h5')
with open('class_mapping.json', 'r') as f:
    class_mapping = json.load(f)
reverse_class_mapping = {v: k for k, v in class_mapping.items()}

# Load leaf uses from text file
def leafuses(file_path):
    try:
        with open("description/"+file_path+"/"+file_path+".txt", 'r') as f:
            return f.read()
    except FileNotFoundError:
        print(f"File {file_path} not found. Please ensure the file exists.")
    return "Description not available"

# Function to predict the leaf class and display its use
def predict_leaf():
    if not image_path:
        result_label.config(text="Please select an image first!")
        return

    # Load and preprocess the image
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Get predictions
    predictions = model.predict(img_array)
    predicted_class_index = np.argmax(predictions)
    predicted_class = reverse_class_mapping[predicted_class_index]
    probability = predictions[0][predicted_class_index]
    if probability < 0.95:
        result_label.config(text="Image Not Found")
        text_area.delete("1.0", tk.END)  # Clear previous description
        return


    # Display results
    result_label.config(
        text=f"Prediction: {predicted_class}\nProbability: {probability:.2f}"
    )

    # Display leaf use (update the text area with leaf-specific information)
    use_text = leafuses(predicted_class)
    text_area.delete("1.0", tk.END)
    text_area.insert(tk.END, use_text)

    display_class_image(predicted_class)

# Function to display the predicted class image
def display_class_image(predicted_class):
    class_image_path = f'class_images/{predicted_class}/{predicted_class}.jpg'  # Image path for the predicted class
    
    if os.path.exists(class_image_path):
        class_img = Image.open(class_image_path)
        class_img = class_img.resize((400, 300))  # Resize to fit the display area
        class_img_tk = ImageTk.PhotoImage(class_img)
        class_image_label.config(image=class_img_tk, width=400, height=300)
        class_image_label.image = class_img_tk  # Keep reference to avoid garbage collection
    else:
        class_image_label.config(text="No image available for this class")

def browse_image():
    global image_path
    image_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg;*.jpeg;*.png")])
    if image_path:
        img = Image.open(image_path)
        img = img.resize((400, 300))  # Resize to a larger size
        img_tk = ImageTk.PhotoImage(img)
        image_label.config(image=img_tk, width=400, height=300)  # Update label size
        image_label.image = img_tk  # Keep reference to avoid garbage collection
        result_label.config(text="")  # Clear previous result
        text_area.delete("1.0", tk.END)  # Clear text area
    

# Initialize the Tkinter window
root = tk.Tk()
root.title("Herbal Leaf Identification Using Machine Learning")
root.geometry("800x600")

# Add title header
title_label = Label(root, text="Herbal Leaf Identification Using Machine Learning", font=("Times New roman", 22),bg="darkolivegreen")
title_label.grid(row=0, column=0, columnspan=2,pady=10)

# Add image display area
image_label = Label(root, text="No image selected", width=30, height=6, font=("Times New roman", 16),bg="khaki")
image_label.grid(row=1, column=0, padx=10, pady=10)

# Add Browse button
browse_button = Button(root, text="Browse", command=browse_image,font=("Times New roman", 12),bg="yellowgreen")
browse_button.grid(row=2, column=0,pady=5)

# Add Predict button
predict_button = Button(root, text="Predict", command=predict_leaf,font=("Times New roman", 12),bg="darkseagreen")
predict_button.grid(row=3, column=0,pady=5)

# Add label to display prediction results
result_label = Label(root, text="", font=("Times New Roman", 18), fg="darkslategrey")
result_label.grid(row=4, column=0,pady=10)

# Add text area for displaying leaf uses
text_area = Text(root, height=6, width=60,bg="lightblue")
text_area.grid(row=1, column=1, rowspan=4, padx=10,pady=10)


class_image_label = Label(root, text="Class Image will appear here", width=30, height=10, font=("Times New Roman", 16), bg="lightgray")
class_image_label.grid(pady=10)

# Start the Tkinter event loop
image_path = None
root.mainloop()
