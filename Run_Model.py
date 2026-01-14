import tensorflow as tf
import os
import cv2
import numpy as np

model = tf.keras.models.load_model('Handwritten_digits_model')

Results = [0 for i in range(10)]
dir_list = os.listdir('digits')

for file in [image for image in dir_list if image[-4:]=='.jpg']:
    img = cv2.imread('digits/'+file)[:,:,0]
    img = cv2.resize(img,[28,28],interpolation=cv2.INTER_AREA)
    img = np.array([img])
    prediction = model.predict(img, verbose=0)
    Results[np.argmax(prediction)]+=1
print(Results)
