# Crack Detection from Images Using Deep Learning

A CNN that classifies concrete images as **Crack Detected** or **No Crack Detected**, with a Streamlit website.

**Tools:** Python, TensorFlow/Keras, OpenCV, Streamlit, Google Colab

## Files
- `train_model.ipynb` - training code (run in Google Colab)
- `app.py` - website
- `requirements.txt` - libraries
- `model/` - trained model
- `results/` - graphs and test scores

## Dataset
Özgenel, Ç. F. *Concrete Crack Images for Classification*, Mendeley Data, V2.
https://data.mendeley.com/datasets/5y9wdsg2zt/2

## Note
The images are small patches cut from a limited number of large photos. Similar patches can
appear in both training and testing, so accuracy on new real-world photos may be lower.

This is a student project, not a professional structural inspection tool.
