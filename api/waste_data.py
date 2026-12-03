"""Static metadata shared by the API and the web app.

The class order is significant: it must match the order of the output layer
used while training ``final_model.h5``.
"""

CLASS_NAMES = [
    "Cardboard",
    "Food Organics",
    "Glass",
    "Metal",
    "Miscellaneous Trash",
    "Paper",
    "Plastic",
    "Textile Trash",
    "Vegetation",
]

DATASET = {
    "name": "RealWaste",
    "source": "https://github.com/OmkarS25/realwaste",
    "totalImages": 4752,
    "classes": 9,
    "inputSize": "299x299x3",
    "counts": {
        "Cardboard": 461,
        "Food Organics": 411,
        "Glass": 420,
        "Metal": 790,
        "Miscellaneous Trash": 495,
        "Paper": 500,
        "Plastic": 921,
        "Textile Trash": 318,
        "Vegetation": 436,
    },
    "split": {
        "train": 3800,
        "validation": 476,
        "test": 476,
        "ratios": "80 / 10 / 10, stratified, random_state=42",
    },
}

MODEL = {
    "name": "InceptionV3 transfer-learning classifier",
    "backbone": "InceptionV3 (ImageNet weights, last 5 layers fine-tuned)",
    "head": "GlobalAveragePooling2D > Dense(256, relu) > Dropout(0.5) > Dense(9, softmax)",
    "parameters": 22_329_641,
    "sizeMb": 89.7,
    "framework": "Keras 3 (Torch backend)",
    "augmentation": "90 degree rotation, 45 degree shear, horizontal flip",
    "optimizer": "Adam, categorical cross-entropy, early stopping, class weights",
}

METRICS = {
    "test": {
        "accuracy": 0.82,
        "macroF1": 0.82,
        "weightedF1": 0.82,
        "support": 476,
        "perClass": {
            "Cardboard": {"precision": 0.75, "recall": 0.87, "f1": 0.81, "support": 46},
            "Food Organics": {"precision": 0.88, "recall": 0.68, "f1": 0.77, "support": 41},
            "Glass": {"precision": 0.75, "recall": 0.95, "f1": 0.84, "support": 42},
            "Metal": {"precision": 0.85, "recall": 0.86, "f1": 0.86, "support": 79},
            "Miscellaneous Trash": {"precision": 0.67, "recall": 0.74, "f1": 0.70, "support": 50},
            "Paper": {"precision": 0.88, "recall": 0.84, "f1": 0.86, "support": 50},
            "Plastic": {"precision": 0.93, "recall": 0.67, "f1": 0.78, "support": 92},
            "Textile Trash": {"precision": 0.77, "recall": 0.94, "f1": 0.85, "support": 32},
            "Vegetation": {"precision": 0.86, "recall": 0.95, "f1": 0.90, "support": 44},
        },
    },
    "train": {"accuracy": 0.87, "macroF1": 0.88, "support": 3800},
}
