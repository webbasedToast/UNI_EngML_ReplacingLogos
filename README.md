# ReplacingLogos_Marvin_Prochazka_Johannes_Waltmann
## Requirements
- Pipfile included
- For training: OpenLogo Dataset in Datasets/openlogo folder (Parallel to Python Folder)
## Launch
- training.ipynb is used for training. Change Batch Sizes and epochs according to machine specs.
- user_interface/user_interface.py can be launched to show the UI.
    - Change the loaded model in usage.py if desired.
## Usage
- Press Import Image to load an image.
- Press Mark Logo to show the detected logos and confidences.
- Adjust the Threshold slider to your liking. If the image has previously been marked, the slider will update the image on change.
- Enter the desired replacement text in the "ReBrand" text field.
- Press Select Logo-Color to select a text color you desire.
- Press Replace Logo to blur the detected area and insert the scaled text (text scaling unfortunately buggy)
- Press Save Image to locally save the image currently loaded in the viewport.

Enjoy!
