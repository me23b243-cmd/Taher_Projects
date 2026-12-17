rotor-orbit-net

Turbine rotor fault diagnosis by classifying shaft-orbit images with a CNN + XGBoost hybrid.

A rotor's X–Y vibration signals trace an orbit whose shape reflects its condition. This project classifies orbits into 5 fault classes (circle, ellipse, outer-8, inner-8, banana). It combines a CNN on orbit images with handcrafted signal features, and an XGBoost model tuned with Grid Search CV reaches 90.8% test accuracy.

📓 Full walkthrough (data, preprocessing, models, results): Rotor_Orbit_Fault_Classification_CNN_XGBoost.ipynb

Stack: Python, TensorFlow/Keras, OpenCV, scikit-learn, XGBoost

Publication: This work was a major part of the paper addressing fault diagonosis of Turbine Rotor, published at NODYCON 
(interdisciplinary mechanical + ML study).

Data: The vibration data was obtained from an industry contact at IIT Madras and cannot be shared, so it is not included in this repo.
