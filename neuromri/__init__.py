"""Research-oriented NeuroMRI image classification toolkit."""
__version__ = "2.0.0"
CLASSES = (
    "AD Mild", "AD Moderate", "AD Very Mild", "BT Glioma",
    "BT Meningioma", "BT Pituitary", "Brain Stroke",
    "Multiple Sclerosis", "Normal", "Parkinson Disease",
)
EXPECTED_COUNTS = dict(zip(CLASSES, (896, 489, 2240, 2999, 3024, 3472, 1278, 3190, 7475, 900)))
