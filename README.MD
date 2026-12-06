# RetailMind AI

## Product Vision
RetailMind AI is an incremental machine learning project focused on building intelligent solutions for retail businesses.

## Day 1 — Customer Churn Prediction

### Objective
Build an end-to-end machine learning pipeline to predict whether a telecom customer is likely to leave the service.

### Dataset
Telco Customer Churn Dataset — Kaggle  
Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Technologies
- Python
- Pandas
- Scikit-learn
- Joblib

### ML Pipeline
1. Data ingestion and inspection.
2. Data cleaning and handling missing values.
3. Train-test split with stratification.
4. Categorical encoding using OneHotEncoder.
5. Numerical scaling using StandardScaler.
6. Classification using Logistic Regression.
7. Model evaluation.
8. Model persistence using Joblib.
9. Customer churn prediction using a reusable `predict()` function.

### Baseline Evaluation

| Metric | Score |
|---|---:|
| Accuracy | 80.55% |
| Precision | 65.72% |
| Recall | 55.88% |
| ROC-AUC | 84.21% |

### Model Artifact
`models/churn_pipeline.joblib`

### Prediction Service
A reusable `predict()` helper accepts customer information and returns:
- Predicted churn status (`Yes` or `No`).
- Estimated churn probability.

### Future Development
This baseline serves as the starting point for future improvements to RetailMind AI.


## Day 2 — Model Comparison

### Objective
Compare Decision Tree, Random Forest and Support Vector Machine (SVM) models for customer churn prediction.

### Model Comparison

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Decision Tree | 72.11% | 47.55% | 49.20% | 64.77% |
| Random Forest | 78.64% | 62.54% | 48.66% | 81.85% |
| SVM | 79.13% | 64.18% | 48.40% | 79.02% |

### Champion Model: Decision Tree

Decision Tree was selected as the Day 2 champion because it achieved the highest recall (49.20%) among the three models.

Although Random Forest and SVM achieved better accuracy, precision and ROC-AUC, the selection prioritised recall to identify as many potential churners as possible.

### Model Artifact
`models/churn_champion.joblib`

### Observation
The Day 1 Logistic Regression baseline outperformed all three Day 2 models on the evaluated metrics. This demonstrates that more complex algorithms do not necessarily guarantee better performance.

## Day 3 — Hyperparameter Tuning and Bias-Variance Analysis

### Objective
Tune Decision Tree, Random Forest and Support Vector Machine (SVM) models using GridSearchCV and evaluate them using 5-fold stratified cross-validation.

### Model Comparison

| Model | Training Recall | Cross-Validation Recall |
|---|---:|---:|
| Decision Tree | 55.17% | 51.37% |
| Random Forest | 60.84% | 51.77% |
| SVM | 53.34% | 53.38% |

### Champion Model: SVM

SVM was selected as the Day 3 champion because it achieved the highest cross-validation recall of 53.38%.

### Final Test Set Evaluation

| Metric | Score |
|---|---:|
| Accuracy | 78.78% |
| Precision | 61.76% |
| Recall | 52.67% |
| ROC-AUC | 82.46% |

### Bias-Variance Analysis

The learning curve shows that training and validation recall gradually converge as the training dataset increases.

The small difference between the final training and validation scores suggests limited overfitting. However, the relatively modest recall indicates potential underfitting or limitations in the current feature set.

Further feature engineering and model tuning may improve performance.

### Hyperparameter Tuning

GridSearchCV was used with 5-fold StratifiedKFold cross-validation. The models were tuned using recall as the scoring metric, with `"Yes"` designated as the positive class.

The best hyperparameters for each model were identified and printed during execution.

### Model Artifact

`models/churn_v3.joblib`

### Learning Curve

`models/churn_v3_learning_curve.png`


## Day 4 — Feature Engineering and Ensemble Learning

### Objective
Improve customer churn prediction through domain-specific feature engineering, PCA dimensionality reduction, and ensemble learning.

### Feature Engineering
The following features were added:
- Tenure groups: categorised customers based on subscription duration.
- Average monthly charge: calculated using total charges and tenure.
- Service count: calculated the number of subscribed services.
- Contract flags: identified month-to-month, one-year and two-year contracts.
- Customer flags: identified online security, technical support and dependents.

Total features after engineering: 28.

### Dimensionality Reduction
Applied Principal Component Analysis (PCA) to numerical features, retaining 95.45% of their explained variance.

### Ensemble Models
- Random Forest: Bagging ensemble.
- XGBoost: Boosting ensemble.

Both models were compared against the Day 3 SVM champion using the same train-test split.

### Day 4 Model Comparison

| Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Day 3 SVM | 78.78% | 61.76% | 52.67% | 82.46% |
| Random Forest | 76.79% | 54.87% | 70.86% | 83.60% |
| XGBoost | 75.16% | 52.20% | 76.20% | 83.75% |

### Final Champion: XGBoost

XGBoost was selected as the final champion because it achieved the highest recall (76.20%) and ROC-AUC (83.75%) among the evaluated models.

Compared with the Day 3 SVM, recall improved by 23.53 percentage points.

The lower precision and accuracy represent a trade-off: the model identifies more potential churners but also produces more false-positive predictions.

### Cumulative Model Baseline

| Day | Model | Accuracy | Precision | Recall | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Day 1 | Logistic Regression | 80.55% | 65.72% | 55.88% | 84.21% |
| Day 2 | Decision Tree | 72.11% | 47.55% | 49.20% | 64.77% |
| Day 3 | SVM | 78.78% | 61.76% | 52.67% | 82.46% |
| Day 4 | XGBoost | 75.16% | 52.20% | 76.20% | 83.75% |

### Production Model Artifact

`models/churn_production.joblib`

The saved pipeline includes the fitted preprocessing steps and XGBoost classifier, allowing predictions on raw customer features without manually repeating preprocessing.

### Phase 1 Milestone
Completed the initial churn prediction pipeline, model comparison, hyperparameter tuning, feature engineering, dimensionality reduction and ensemble learning.



## Day 5 — Neural Networks and Artificial Neural Networks

### Objective
Build an Artificial Neural Network (ANN) using TensorFlow/Keras to predict customer churn and compare its performance against the Day 4 XGBoost champion.

### ANN Architecture
- Input layer: Preprocessed customer features.
- Hidden layer 1: 64 neurons, ReLU activation.
- Dropout: 30%.
- Hidden layer 2: 32 neurons, ReLU activation.
- Dropout: 20%.
- Output layer: 1 neuron, sigmoid activation.

### Training Configuration
- Optimizer: Adam
- Loss function: Binary Crossentropy
- Batch size: 32
- Maximum epochs: 100
- Early stopping: Enabled, patience of 10 epochs.
- Actual training duration: 40 epochs.
- Class weights: Balanced to account for churn class imbalance.

### Model Comparison

| Metric | Day 4 XGBoost | Day 5 ANN |
|---|---:|---:|
| Accuracy | 75.16% | 75.73% |
| Precision | 52.20% | 53.01% |
| Recall | 76.20% | 75.40% |
| ROC-AUC | 83.75% | 83.57% |

### Observations

The ANN achieved slightly higher accuracy and precision, while XGBoost achieved slightly higher recall and ROC-AUC.

The performance difference was small, indicating that the ANN learned useful patterns but did not outperform the classical ensemble model.

### Production Decision

XGBoost remains the RetailMind production champion because it achieved higher recall and ROC-AUC in this comparison.

The ANN is retained as an alternative model for future experimentation.

### When to Use Which

- **XGBoost:** Preferred for structured tabular data, strong predictive performance and relatively efficient training.
- **ANN:** Useful when relationships are complex and sufficient data is available, particularly when working with unstructured data or combining multiple data types.

### Model Artifacts
- `models/churn_ann.keras`
- `models/churn_ann_preprocessor.joblib`
- `models/day5_model_comparison.csv`
- `models/churn_ann_learning_curve.png`


## Day 6 — CNN Image Classification

### Objective
Developed a Convolutional Neural Network (CNN) to automatically classify retail product images for the RetailMind AI catalog.

### Datasets
- Fashion-MNIST for CNN prototyping.
- Fashion Product Images (Small) for the product classification module.
- Target variable: `articleType`.

### CNN Architecture
- Input: 128 × 128 RGB images
- Conv2D: 32 filters + MaxPooling
- Conv2D: 64 filters + MaxPooling
- Conv2D: 128 filters + MaxPooling
- Flatten
- Dropout (0.4)
- Dense: 128 neurons
- Dropout (0.3)
- Softmax output layer

### Training Configuration
- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- Batch size: 32
- Maximum epochs: 20
- Early stopping based on validation loss
- Data augmentation: Random Flip, Rotation and Zoom

### Evaluation Results

| Metric | Result |
|---|---:|
| Test Loss | 0.6173 |
| Test Accuracy | 82.53% |

### Generated Artifacts
- `models/retailmind_cnn.keras`
- `models/retailmind_cnn_best.keras`
- `models/retailmind_cnn_classes.txt`
- `models/day6_confusion_matrix.csv`
- `models/day6_cnn_accuracy.png`

### Outcome
Successfully developed and saved the first computer vision module of RetailMind AI. The CNN achieved 82.53% test accuracy on the product image classification task.


## Day 7 — Transfer Learning & Object Detection

### Objective
Improve fashion product classification using transfer learning with a pretrained convolutional neural network.

### Features

1. **Transfer Learning with VGG16**
   - Uses VGG16 pretrained on ImageNet.
   - Removes the original classification head.
   - Adds a custom classification head for fashion product categories.

2. **Feature Extraction**
   - Freezes the pretrained VGG16 layers.
   - Trains the newly added classification layers.

3. **Fine-Tuning**
   - Unfreezes the final VGG16 convolutional block.
   - Uses a lower learning rate to fine-tune pretrained features.

4. **Model Evaluation**
   - Evaluates the model on the held-out test dataset.
   - Compares transfer-learning performance with the Day 6 CNN.

### Technologies
- TensorFlow / Keras
- VGG16
- ImageNet pretrained weights

### Main File
`src/day7_transfer_learning.py`

### Model Architecture

- Pretrained VGG16 (without original classification head)
- Global Average Pooling
- Dense layer (256 units, ReLU)
- Dropout (0.4)
- Softmax classification output

### Training Strategy

**Phase 1 — Feature Extraction**
- Freeze pretrained VGG16 layers.
- Train the custom classification head.

**Phase 2 — Fine-Tuning**
- Unfreeze the final convolutional block.
- Continue training with a smaller learning rate.

### YOLO Object Detection

YOLO-based object detection was postponed following the training instructions because of the additional bounding-box annotation requirements.

### Day 7 Deliverable
A transfer-learning-based fashion product classification pipeline using pretrained VGG16, with feature extraction and fine-tuning stages.

### Status
Implementation created. Full training and final performance evaluation remain pending.


## Day 8 — Segmentation & End-to-End Computer Vision

### Objective
Build an explainable computer-vision module for fashion product catalog images.

### Features

1. **Product Classification**
   - Reuses the trained Day 6 CNN model.
   - Predicts the product category and confidence score.

2. **Image Segmentation**
   - Uses OpenCV GrabCut to separate the product from its background.
   - Generates a binary foreground mask.

3. **Background Removal**
   - Removes the original background.
   - Composites the extracted product onto a uniform white background.

4. **Product Detection**
   - Extracts the product's bounding box from the segmentation mask.
   - YOLO-based detection remains postponed.

5. **Grad-CAM Explainability**
   - Generates activation heatmaps from the CNN's final convolutional layer.
   - Highlights image regions influencing classification predictions.

### Technologies
- TensorFlow / Keras
- OpenCV
- NumPy

### Main File
`src/day8_cv_module.py`

### Model Dependency
`models/retailmind_cnn.keras`

### Output Structure

```text
outputs/
└── day8/
    ├── segmented/
    │   ├── *_clean.jpg
    │   └── *_mask.png
    └── gradcam/
        └── *_gradcam.jpg
```

### Methodology
The segmentation pipeline uses OpenCV GrabCut rather than a supervised U-Net because the Fashion Product Images dataset does not include pixel-level segmentation masks.

Grad-CAM provides visual explanations of classification predictions.

### Limitations
- GrabCut may not perfectly separate products with complex backgrounds.
- Bounding boxes are derived from segmentation masks rather than an independent object detector.
- Grad-CAM explains classification decisions and does not validate segmentation accuracy.

### Day 8 Deliverable
An integrated computer-vision module combining product classification, segmentation, background removal, bounding-box extraction, and explainability.



## Day 9 — RNN / LSTM Demand Forecasting

### Objective
Build an LSTM-based demand forecasting module to predict
daily product demand and support retail inventory planning.

### Dataset
Store Item Demand Forecasting Challenge (Kaggle).

Selected the 20 highest-selling store-item combinations
for forecasting.

### Data Preparation
- Aggregated sales into daily time series using pandas.
- Filled missing dates with zero sales.
- Normalized each store-item series using its training-period maximum.
- Used a 30-day look-back window to predict next-day sales.
- Reserved the most recent 28 days for testing.

### Model Architecture
- Input: 30 daily observations
- LSTM: 64 units, return_sequences=True
- Dropout: 20%
- LSTM: 32 units
- Dense: 16 units, ReLU
- Output: 1 unit

### Training Configuration
- Optimizer: Adam
- Loss: Mean Absolute Error (MAE)
- Batch size: 64
- Maximum epochs: 30
- Early stopping: validation loss, patience 5

### Evaluation

| Metric | Result |
|---|---|
| MAE | Add actual result |
| RMSE | Add actual result |

### Outputs
- `models/demand_forecaster.keras`
- `outputs/day9/test_predictions.csv`
- `outputs/day9/evaluation_metrics.csv`
- `outputs/day9/next_day_forecast.csv`
- `outputs/day9/series_metadata.csv`
- `outputs/day9/actual_vs_predicted.svg`

### Key Learning
- Time-series forecasting
- Sliding-window supervised learning
- LSTM sequence modelling
- Time-based train/test splitting
- MAE and RMSE evaluation
- Demand forecasting for inventory planning

### Next Step
Extend the forecasting module to multi-horizon prediction
using Seq2Seq architecture and attention.



## Day 10 — Seq2Seq & Attention Demand Forecasting

### Objective
Extend the Day 9 demand forecasting module from single-step
prediction to multi-horizon forecasting using Seq2Seq and attention.

### Dataset
Store Item Demand Forecasting Challenge (Kaggle).

Selected the 20 highest-selling store-item combinations.

### Data Preparation
- Aggregated sales into daily time series.
- Filled missing dates with zero sales.
- Normalized each series using its training-period maximum.
- Historical input window: 30 days.
- Forecast horizon: 7 days.
- Reserved the most recent 28 days for testing.

### Model Architecture

**Encoder**
- LSTM with 64 units.
- Returns historical sequence outputs and hidden states.

**Attention**
- Keras Attention layer.
- Decoder outputs attend to encoder outputs.
- Context vectors combined with decoder representations.

**Decoder**
- RepeatVector for seven forecast steps.
- LSTM with 64 units.
- Dense layer with 32 ReLU units.
- Dense output layer for daily demand.

### Baseline Comparison
Compared:
- Single-step LSTM with recursive seven-day predictions.
- Seq2Seq LSTM with attention and seven-day output.

### Evaluation

| Model | MAE | RMSE |
|---|---|---|
| Single-step LSTM | Add result | Add result |
| Seq2Seq Attention | Add result | Add result |

### Outputs
- `models/day10_single_step_baseline.keras`
- `models/demand_seq2seq_attention.keras`
- `outputs/day10/multi_horizon_predictions.csv`
- `outputs/day10/model_comparison.csv`
- `outputs/day10/attention_weights.svg`

### Key Learning
- Sequence-to-sequence learning.
- Encoder-decoder architecture.
- Multi-horizon forecasting.
- Attention mechanisms.
- Attention weight visualization.
- Recursive forecasting vs direct multi-step forecasting.

### Next Step
Explore GAN/VAE-based synthetic product image generation
to balance rare catalog categories.


## Day 11 — GANs & VAEs: Synthetic Fashion Image Augmentation

### Objective
Generate synthetic product images using a Generative Adversarial Network (GAN) to augment under-represented fashion categories and improve the balance of the RetailMind computer vision dataset.

### Dataset
**Fashion Product Images (Kaggle)**

Dataset location:
- `data/fashion-product-images-small/styles.csv`
- `data/fashion-product-images-small/images/`

Category information is extracted from `articleType` (or `masterCategory` if unavailable) in `styles.csv`.

### Approach
Implemented a DCGAN-style architecture consisting of two neural networks:

**1. Generator**
- Takes random noise as input.
- Latent dimension: 100.
- Uses Dense and Conv2DTranspose layers.
- Batch Normalization and LeakyReLU activation.
- Generates 64 × 64 RGB product images.
- Uses Tanh activation in the output layer.

**2. Discriminator**
- Receives real and generated images.
- Uses Conv2D layers with LeakyReLU activation.
- Dropout: 0.3.
- Final Dense layer produces a real/fake score.

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | TensorFlow / Keras |
| Image size | 64 × 64 |
| Channels | 3 (RGB) |
| Latent dimension | 100 |
| Batch size | 32 |
| Epochs | 100 |
| Optimizer | Adam |
| Learning rate | 0.0002 |
| Beta 1 | 0.5 |
| Loss | Binary Crossentropy |
| Default synthetic images | 500 |

### Data Preprocessing
- Loaded category metadata from `styles.csv`.
- Matched product IDs with their corresponding image files.
- Identified category distribution to locate under-represented categories.
- Resized images to 64 × 64 pixels.
- Normalized pixel values from [0, 255] to [-1, 1].
- Created a shuffled TensorFlow dataset.

### GAN Training
Implemented a custom Keras training loop using `GradientTape`.

Each training step:
1. Generates fake images from random noise.
2. Trains the discriminator using real and generated images.
3. Trains the generator to produce images that fool the discriminator.
4. Tracks generator and discriminator losses.

### Synthetic Image Generation
- Automatically selects the smallest category by default.
- Supports manually selecting a category through command-line arguments.
- Generates synthetic product images using the trained generator.
- Saves generated images in PNG format.

### Model and Output Files

**Saved model:**
- `models/day11_generator.keras`

**Generated images:**
- `data/fashion-product-images-small/synthetic_images/<category>/`

**Run metadata:**
- `data/fashion-product-images-small/synthetic_images/day11_run_metadata.csv`

### Key Learning
- Generative Adversarial Networks (GANs).
- Generator and discriminator architecture.
- Transposed convolution for image generation.
- Latent space representation.
- Adversarial training using GradientTape.
- Synthetic image generation and dataset augmentation.

### Important Observation
Generated images must be visually inspected for realism and mode collapse before being added to the original training dataset.

The generated images have not yet been integrated into the Day 6/7 classifier, and the impact on per-class accuracy remains to be evaluated.

### Next Step
Begin text intelligence by cleaning product reviews and developing a classical sentiment analysis baseline.

## Day 12 — Classical NLP & Sentiment Analysis

### Objective
Build a classical NLP sentiment analysis module using NLTK, TF-IDF and Logistic Regression. The module classifies Amazon product reviews as positive or negative.

### Dataset

**Amazon Polarity**

The original dataset contains approximately 3.6 million training reviews and 400,000 test reviews.

For this increment, a smaller balanced sample was used to reduce training time and computational requirements.

| Split | Negative | Positive | Total |
|---|---:|---:|---:|
| Training | 2,500 | 2,500 | 5,000 |
| Testing | 500 | 500 | 1,000 |
| **Total** | **3,000** | **3,000** | **6,000** |

**Dataset note:** These results are based on the sampled dataset, not the complete Amazon Polarity dataset. The model can be retrained on a larger sample in the future if required.

### Techniques Implemented

- Text cleaning and normalization
- HTML tag and URL removal
- NLTK tokenization
- English stopword removal, preserving important negation words
- TF-IDF feature extraction with unigrams and bigrams
- Logistic Regression classification
- Positive and negative sentiment prediction
- Classification report and confusion matrix
- Extraction of the most informative positive and negative terms
- Model persistence using Pickle

### Model Performance

**TF-IDF + Logistic Regression**

| Metric | Result |
|---|---:|
| Accuracy | 84.20% |
| Precision (Positive) | 84.06% |
| Recall (Positive) | 84.40% |
| F1-score (Positive) | 84.23% |
| Macro F1-score | 84.00% |

### Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.84 | 0.84 | 0.84 | 500 |
| Positive | 0.84 | 0.84 | 0.84 | 500 |

### Confusion Matrix

Rows represent actual labels; columns represent predicted labels.

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 420 | 80 |
| Actual Positive | 78 | 422 |

### Informative Terms

**Positive sentiment:**  
great, love, best, excellent, easy, well, awesome, good, fun, perfect

**Negative sentiment:**  
not, n't, money, disappointed, worst, boring, bad, poor, waste, terrible

### Saved Artifacts

- `models/day12_classical_sentiment.pkl`
- `outputs/day12/evaluation_metrics.txt`
- `outputs/day12/informative_terms.txt`

### Example Prediction

The model successfully predicted a sample review as positive:

- Predicted sentiment: Positive
- Negative probability: 19.04%
- Positive probability: 80.96%

### Day 12 Conclusion

The classical NLP sentiment analysis module was successfully implemented using TF-IDF and Logistic Regression, achieving **84.20% accuracy** on a balanced test sample of 1,000 reviews.

This model serves as the classical NLP baseline for Day 13, where a BERT-based sentiment classifier will be evaluated against it using comparable training and testing data.

The current model is retained as the Day 12 baseline rather than being replaced by the upcoming transformer model.


Day 13 — Transformers & BERT: Text Intelligence
Objective
Upgrade RetailMind's text understanding by fine-tuning a pretrained BERT model for review sentiment and support-ticket routing. Compare the BERT sentiment model against the Day 12 TF-IDF + Logistic Regression baseline.
Dataset
Uses the existing Amazon Polarity CSV files:
- data/amazon_polarity/train.csv
- data/amazon_polarity/test.csv
Required columns: label, title, content.

Labels: 0 = negative, 1 = positive.

The current local dataset contains 5,000 training reviews and 1,000 test reviews. Day 13 defaults to loading all available rows, so it uses the same dataset split as the completed Day 12 run. The sentiment comparison evaluates both models on the same test review texts.
Libraries
- Hugging Face Transformers
- PyTorch (backend for model training and inference)
- Python standard library for CSV handling, metrics, timing, and JSON output
- Existing Day 12 dependencies (scikit-learn and NLTK) are needed only to unpickle and run the saved Day 12 baseline during comparison; they are not used to train the Day 13 BERT models.
Implementation
1. BERT sentiment classification
- Loads bert-base-uncased and its pretrained tokenizer.
- Tokenizes review title + content with truncation and a maximum sequence length of 128.
- Fine-tunes a two-class sequence-classification head for negative/positive sentiment.
- Reports accuracy, macro precision, macro recall, macro F1, per-class metrics, training time, and inference time.
2. Day 12 baseline comparison
- Loads models/day12_classical_sentiment.pkl.
- Evaluates the saved TF-IDF + Logistic Regression pipeline on the exact same held-out test reviews used for BERT.
- Reports metric differences as BERT - Day 12.
- Does not assume BERT is better: the results determine whether the accuracy/F1 lift justifies its additional computational cost.
3. Support-ticket routing
Reviews are reframed as support requests and assigned one of five weak labels using transparent keyword rules:
ID	Category
0	delivery
1	refund_return
2	product_quality
3	account_payment
4	general_support


A separate BERT sequence-classification model is fine-tuned for these five categories. The original Amazon train/test split is preserved when deriving ticket examples.

Important limitation: ticket categories are inferred from keywords, not human-annotated support tickets. The reported scores measure how well the model learns to reproduce these weak labels; they are not a reliable estimate of performance on real customer-support tickets. A future increment should use human-labelled ticket data.
Files
File	Purpose
src/day13_bert_text_intelligence.py	Day 13 training, evaluation, comparison, and prediction helper
models/day13_bert_sentiment/	Fine-tuned BERT sentiment model and tokenizer
models/day13_bert_ticket_router/	Fine-tuned BERT ticket-routing model and tokenizer
outputs/day13/evaluation_results.json	Sentiment and ticket-routing evaluation
outputs/day13/model_comparison.json	Day 12 vs Day 13 sentiment comparison
outputs/day13/label_definitions.json	Sentiment and ticket label mappings


Day 12 model and output files remain unchanged.
Installation
From the repository root:
pip install torch transformers
Your Day 12 environment should already have scikit-learn and nltk. They must remain installed for the baseline comparison because the saved Day 12 pipeline contains an NLTK preprocessing function. If setting up a fresh environment, also install them with pip install scikit-learn nltk.

Install a PyTorch build appropriate for your machine from the official PyTorch installation selector if the normal command does not work with your Python version or hardware. The first run also needs internet access to download bert-base-uncased from Hugging Face.
Run
Run both BERT tasks:
python src/day13_bert_text_intelligence.py
Run sentiment only (recommended first run):
python src/day13_bert_text_intelligence.py --task sentiment
Run ticket routing only:
python src/day13_bert_text_intelligence.py --task tickets
A smaller, faster test run:
python src/day13_bert_text_intelligence.py --epochs 1 --batch-size 8 --max-train 1000 --max-test 300
Use all CSV rows explicitly:
python src/day13_bert_text_intelligence.py --max-train 0 --max-test 0
The default uses all rows. On CPU, BERT fine-tuning can take a long time. Start with the sentiment-only run if you want to verify the environment before training both models.
Prediction helper
After training, predict_sentiment() can be imported from the script:
from src.day13_bert_text_intelligence import predict_sentiment

result = predict_sentiment("The product arrived quickly and works really well.")
print(result)
Results
Fill in this section after the actual Day 13 run. Do not invent metrics or claim BERT lift before reading outputs/day13/model_comparison.json.
Metric	Day 12 TF-IDF + Logistic Regression	Day 13 BERT
Accuracy	0.8420 (existing Day 12 run)	Pending run
Macro precision	Pending exact recomputation	Pending run
Macro recall	Pending exact recomputation	Pending run
Macro F1	Pending exact recomputation	Pending run
Training time	Existing run not recorded	Pending run
Test inference time	Pending recomputation	Pending run


The existing Day 12 accuracy is 84.20% on the current 1,000-review test sample. Day 13 recomputes the Day 12 baseline metrics from the saved model on the exact test rows, so use the generated comparison JSON as the definitive apples-to-apples table. Do not treat the existing rounded README figure as a substitute for that recomputation.


# Day 13 — Transformers & BERT: Text Intelligence

## Objective

Upgrade RetailMind's text understanding by fine-tuning a pretrained BERT model for review sentiment and support-ticket routing. Compare the BERT sentiment model against the Day 12 TF-IDF + Logistic Regression baseline.

## Dataset

Uses the existing Amazon Polarity CSV files:

- `data/amazon_polarity/train.csv`
- `data/amazon_polarity/test.csv`

Required columns: `label`, `title`, `content`.

Labels: `0 = negative`, `1 = positive`.

The current local dataset contains 5,000 training reviews and 1,000 test reviews. Day 13 defaults to loading all available rows, so it uses the same dataset split as the completed Day 12 run. The sentiment comparison evaluates both models on the same test review texts.

## Libraries

- Hugging Face Transformers
- PyTorch (backend for model training and inference)
- Python standard library for CSV handling, metrics, timing, and JSON output
- Existing Day 12 dependencies (scikit-learn and NLTK) are needed only to unpickle and run the saved Day 12 baseline during comparison; they are not used to train the Day 13 BERT models.

## Implementation

### 1. BERT sentiment classification

- Loads `bert-base-uncased` and its pretrained tokenizer.
- Tokenizes review title + content with truncation and a maximum sequence length of 128.
- Fine-tunes a two-class sequence-classification head for negative/positive sentiment.
- Reports accuracy, macro precision, macro recall, macro F1, per-class metrics, training time, and inference time.

### 2. Day 12 baseline comparison

- Loads `models/day12_classical_sentiment.pkl`.
- Evaluates the saved TF-IDF + Logistic Regression pipeline on the exact same held-out test reviews used for BERT.
- Reports metric differences as `BERT - Day 12`.
- Does not assume BERT is better: the results determine whether the accuracy/F1 lift justifies its additional computational cost.

### 3. Support-ticket routing

Reviews are reframed as support requests and assigned one of five weak labels using transparent keyword rules:

| ID | Category |
|---:|---|
| 0 | delivery |
| 1 | refund_return |
| 2 | product_quality |
| 3 | account_payment |
| 4 | general_support |

A separate BERT sequence-classification model is fine-tuned for these five categories. The original Amazon train/test split is preserved when deriving ticket examples.

**Important limitation:** Ticket categories are inferred from keywords, not human-annotated support tickets. The reported scores measure how well the model learns to reproduce these weak labels; they are not a reliable estimate of performance on real customer-support tickets. A future increment should use human-labelled ticket data.

## Files

| File | Purpose |
|---|---|
| `src/day13_bert_text_intelligence.py` | Day 13 training, evaluation, comparison, and prediction helper |
| `models/day13_bert_sentiment/` | Fine-tuned BERT sentiment model and tokenizer |
| `models/day13_bert_ticket_router/` | Fine-tuned BERT ticket-routing model and tokenizer |
| `outputs/day13/evaluation_results.json` | Sentiment and ticket-routing evaluation |
| `outputs/day13/model_comparison.json` | Day 12 vs Day 13 sentiment comparison |
| `outputs/day13/label_definitions.json` | Sentiment and ticket label mappings |

Day 12 model and output files remain unchanged.

## Installation

From the repository root:

```bash
pip install torch transformers
```

Your Day 12 environment should already have `scikit-learn` and `nltk`. They must remain installed for the baseline comparison because the saved Day 12 pipeline contains an NLTK preprocessing function. If setting up a fresh environment, also install them with:

```bash
pip install scikit-learn nltk
```

Install a PyTorch build appropriate for your machine from the official PyTorch installation selector if the normal command does not work with your Python version or hardware. The first run also needs internet access to download `bert-base-uncased` from Hugging Face.

## Run

Run both BERT tasks:

```bash
python src/day13_bert_text_intelligence.py
```

Run sentiment only:

```bash
python src/day13_bert_text_intelligence.py --task sentiment
```

Run ticket routing only:

```bash
python src/day13_bert_text_intelligence.py --task tickets
```

A smaller, faster test run:

```bash
python src/day13_bert_text_intelligence.py --epochs 1 --batch-size 8 --max-train 1000 --max-test 300
```

Use all CSV rows explicitly:

```bash
python src/day13_bert_text_intelligence.py --max-train 0 --max-test 0
```

The default uses all rows. On CPU, BERT fine-tuning can take a long time. Start with the sentiment-only run if you want to verify the environment before training both models.

## Prediction helper

After training, `predict_sentiment()` can be imported from the script:

```python
from src.day13_bert_text_intelligence import predict_sentiment

result = predict_sentiment("The product arrived quickly and works really well.")
print(result)
```

## Results

### 1. Sentiment classification — Day 12 vs Day 13

Both models were evaluated on the same 1,000 Amazon review test examples, with 500 negative and 500 positive reviews.

**Overall comparison**

| Metric | Day 12 TF-IDF + Logistic Regression | Day 13 BERT | Improvement |
|---|---:|---:|---:|
| Accuracy | 0.8420 | 0.9360 | +0.0940 |
| Macro precision | 0.8420 | 0.9363 | +0.0943 |
| Macro recall | 0.8420 | 0.9360 | +0.0940 |
| Macro F1 | 0.8420 | 0.9360 | +0.0940 |
| Test inference time | 0.193 seconds | 57.256 seconds | BERT is slower |

**BERT per-class performance**

| Sentiment | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.9467 | 0.9240 | 0.9352 | 500 |
| Positive | 0.9258 | 0.9480 | 0.9368 | 500 |

**Key observations**

- BERT achieved 93.60% accuracy compared with 84.20% for the Day 12 classical baseline.
- Accuracy improved by 9.40 percentage points.
- Macro F1 improved from 0.8420 to 0.9360, showing a substantial improvement across both sentiment classes.
- BERT achieved strong performance for both negative and positive reviews.
- The error rate decreased from 15.8% to 6.4%, representing approximately 59.49% relative error reduction.
- BERT required 57.256 seconds to run inference on the 1,000 test reviews, compared with 0.193 seconds for the classical model.
- On this CPU evaluation, BERT inference was approximately 297 times slower than the TF-IDF baseline.

**Conclusion:** BERT delivered a substantial sentiment-classification improvement on this dataset. However, its significantly higher inference cost is an important trade-off. The classical model remains attractive for lightweight, low-latency applications, while BERT is useful when improved classification quality justifies additional computational resources.

Training time was not recorded in the supplied comparison results.

### 2. Support-ticket routing — BERT

The BERT-based support-ticket classifier was fine-tuned on Amazon review text using five ticket categories.

**Evaluation results**

| Metric | Score |
|---|---:|
| Accuracy | 89.20% |
| Macro precision | 87.54% |
| Macro recall | 63.11% |
| Macro F1-score | 69.09% |
| Test examples | 1,000 |
| Inference time | 464.393 seconds |

**Per-class performance**

| Ticket category | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Delivery | 0.9130 | 0.3853 | 0.5419 | 109 |
| Refund/Return | 0.9778 | 0.7458 | 0.8462 | 59 |
| Product Quality | 0.8462 | 0.8627 | 0.8544 | 51 |
| Account/Payment | 0.7500 | 0.1667 | 0.2727 | 18 |
| General Support | 0.8898 | 0.9948 | 0.9394 | 763 |

**Observations**

- The model achieved 89.20% overall accuracy.
- General support achieved the highest F1-score (0.9394).
- Product quality and refund/return achieved relatively strong classification performance.
- Delivery and account/payment had comparatively low recall, meaning many examples from these categories were missed.
- The dataset is heavily imbalanced, with general support representing 76.3% of test examples. This explains why accuracy is considerably higher than macro F1.
- Inference on the 1,000 test examples took approximately 464.393 seconds.

**Important limitation:** Ticket categories were generated using keyword-based weak labeling rather than manually verified human annotations. Therefore, these metrics measure agreement with the automatically generated labels, not verified real-world support-ticket classification accuracy.

## Conclusion

Day 13 successfully introduced transformer-based NLP into RetailMind using pretrained BERT.

The increment includes:

- Fine-tuned BERT sentiment classification.
- Comparison against the existing Day 12 TF-IDF + Logistic Regression baseline.
- A separate five-class BERT support-ticket routing model.
- Evaluation metrics, per-class performance analysis, and inference timing.
- Saved models and reusable prediction functionality.

The sentiment experiment showed that BERT improved accuracy from 84.20% to 93.60%, with a 9.40 percentage-point improvement and a 59.49% relative reduction in classification errors.

However, BERT inference was approximately 297 times slower than the classical baseline on the tested CPU. This demonstrates the trade-off between classification quality and computational efficiency.

The ticket-routing experiment achieved 89.20% accuracy, but class imbalance and automatically generated labels limit how confidently these results can be applied to real customer-support systems.

## Git

```bash
git add src/day13_bert_text_intelligence.py README.md

# If keeping the standalone notes file:
git add README_Day13_BERT.md

git commit -m "Add Day 13 BERT text intelligence"
git push
```

Do not commit downloaded dataset files or large model-weight folders unless the project instructions explicitly require them. Keep the existing `.gitignore` exclusions for data and generated model artifacts.


## Day 14 — LLM Review Summarization and Store Assistant

### Objective
Use a large language model (Gemini) to summarize product reviews and answer store policy questions from grounded store information.

### Main File
`src/day14_llm_assistant.py`

### Features
1. Reads the first 80 reviews from the Amazon Polarity dataset (`data/amazon-reviews/train.csv`).
2. Asks Gemini to summarize main review themes without inventing details.
3. Saves the summary to `reports/day14_review_summaries.json`.
4. Loads optional store information from `data/product_policy.txt`, otherwise uses a built-in example.
5. Answers two store questions using only the provided store information, suggesting support contact when information is missing.

### Technologies
- Python
- Gemini API (OpenAI-compatible chat completions endpoint)
- `python-dotenv`

### Configuration
Create a `.env` file at the project root:
```
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-2.5-flash
```

### Run
```
python src/day14_llm_assistant.py
```

### Outputs
- `reports/day14_review_summaries.json`

### Key Learning
- LLM-based review summarization
- Grounded question answering with store information
- Environment-based API key management

### Status
Implementation created. Requires a valid Gemini API key and network access.

---

## Day 15 — Generative AI Marketing Imagery

### Objective
Generate a product marketing image using Stable Diffusion.

### Main File
`src/day15_marketing_imagery.py`

### Features
1. Defines a marketing prompt for a cotton canvas tote bag at a sunlit city market.
2. Loads Stable Diffusion v1.5 (first run downloads from Hugging Face).
3. Uses GPU when available, otherwise CPU.
4. Generates an image with a fixed seed (42) for reproducibility.
5. Saves the image to `reports/day15_marketing/tote.png`.

### Technologies
- Python
- PyTorch
- Hugging Face Diffusers (Stable Diffusion v1.5)
- PIL

### Run
```
python src/day15_marketing_imagery.py
```

### Outputs
- `reports/day15_marketing/tote.png`

### Key Learning
- Text-to-image generation with diffusion models
- Device-aware model loading
- Reproducible image generation via seeding

### Status
Implementation created. First run requires internet access to download the model.

---

## Day 16 — Product Image Variations and Promotional Video

### Objective
Create product image variations and a short promotional video using Stable Diffusion img2img.

### Main File
`src/day16_image_variations_video.py`

### Features
1. Loads a source fashion product image (`data/fashion-product-images-small/images/15970.jpg`).
2. Resizes it to 512×512.
3. Loads Stable Diffusion v1.5 img2img pipeline.
4. Generates two variations at strengths 0.3 and 0.5.
5. Saves each variation as `variation_1.png` and `variation_2.png`.
6. Fades between images to produce a short MP4 (`promo_clip.mp4`) at 12 fps.

### Technologies
- Python
- PyTorch
- Hugging Face Diffusers (StableDiffusionImg2ImgPipeline)
- PIL
- imageio
- NumPy

### Run
```
python src/day16_image_variations_video.py
```

### Outputs
- `reports/day16_variations/variation_1.png`
- `reports/day16_variations/variation_2.png`
- `reports/day16_variations/promo_clip.mp4`

### Key Learning
- Image-to-image generation with diffusion models
- Variation strength control
- Programmatic video creation via frame blending

### Status
Implementation created. First run requires internet access to download the model.

---

## Day 17 — Multimodal Product Search and Voice Response

### Objective
Perform multimodal product search using Gemini (text and image inputs) and generate a spoken reply.

### Main File
`src/day17_voice_multimodal_search.py`

### Features
1. Loads up to 10 fashion products with available images from `styles.csv`.
2. Sends product names and images to Gemini for text-based search ranking.
3. Performs image-based similarity search comparing the first product to others.
4. Generates a spoken reply using a Gemini text-to-speech model.
5. Saves the audio as `reports/day17_voice_reply.wav`.

### Technologies
- Python
- Gemini API (generateContent with multimodal inputs)
- Base64 encoding
- Python `wave` module

### Configuration
`.env` file:
```
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_TTS_MODEL=gemini-3.5-flash-preview-tts
```

### Run
```
python src/day17_voice_multimodal_search.py
```

### Outputs
- `reports/day17_voice_reply.wav`

### Key Learning
- Multimodal (text + image) LLM prompting
- Product search and ranking with vision models
- Text-to-speech generation via LLM APIs

### Status
Implementation created. Requires a valid Gemini API key and network access.

---

## Project Structure

```
RetailMind/
├── data/
│   ├── amazon_polarity/
│   ├── fashion-product-images-small/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
├── notebooks/
├── outputs/
├── reports/
├── src/
│   ├── day4_ensembles.py ... day17_voice_multimodal_search.py
│   ├── train.py, predict.py, explore.py
│   └── ...
├── daywise_topics.txt
├── README.MD
└── requirements.txt
```

## Setup

```
pip install -r requirements.txt
```

For later days, install additional dependencies as needed:
```
pip install torch transformers diffusers imageio python-dotenv
```

## Day 18 — RAG Foundations: Vector DB

### Objective
Build a searchable knowledge base of products and store policies using embeddings and a vector database. Semantic search is the foundation for grounded assistant answers in later RAG days.

### Main File
`src/day18_rag_foundations.py`

### Dataset
- `data/fashion-product-images-small/styles.csv` (product metadata)
- `data/policies/*.txt` (store policy/FAQ docs)

### Libraries
- sentence-transformers
- FAISS
- LangChain (RecursiveCharacterTextSplitter)

### Features
1. Collects product metadata from the fashion catalog into text chunks (one per product).
2. Loads policy/FAQ docs from `data/policies/` and chunks them with LangChain's `RecursiveCharacterTextSplitter` (chunk_size=300, overlap=50).
3. Embeds all chunks with `all-MiniLM-L6-v2`.
4. Stores vectors in a FAISS `IndexFlatL2` index with metadata.
5. Persists the index to `models/day18_vector_store/` (index.faiss + metadata.json).
6. Tests semantic search with sample queries and prints top-3 results.

### Run
```
python src/day18_rag_foundations.py
```

### Outputs
- `models/day18_vector_store/index.faiss`
- `models/day18_vector_store/metadata.json`

### Key Learning
- Document chunking with size and overlap
- Embedding generation with sentence-transformers
- Vector storage and similarity search with FAISS
- Persisting a vector store for downstream RAG days

### Status
Implementation created and run successfully.

## Day 19 — RAG Pipeline: Grounded Q&A

### Objective
Answer customer and staff questions with retrieval-grounded LLM responses. Grounding reduces hallucination and provides source-backed answers.

### Main File
`src/day19_rag_grounded_qa.py`

### Libraries
- LangChain
- LLM API (Gemini via langchain-google-genai)
- FAISS

### Features
1. Loads the Day-18 FAISS vector store and wraps it as a LangChain retriever (top-3).
2. Builds a RAG chain: retrieve -> format context -> prompt -> Gemini LLM -> answer.
3. Prompt instructs the LLM to answer only from retrieved context and cite sources.
4. Returns answers with supporting passages for verification.
5. Tests on real customer/staff questions; reports "don't know" when context is missing.

### Run
```
python src/day19_rag_grounded_qa.py
```

### Outputs
- `outputs/day19/rag_answers.json`

### Key Learning
- Retrieval-augmented generation (RAG)
- Grounded prompting to reduce hallucination
- Source citation for verifiable answers
- Replacing ungrounded chatbots with RAG assistants

### Status
Implementation created. Requires Gemini API key and Day-18 vector store.

## Day 20 — Advanced RAG: Re-rank & Evaluate

### Objective
Raise answer quality with hybrid retrieval, cross-encoder re-ranking, and measured evaluation.

### Main File
`src/day20_advanced_rag.py`

### Libraries
- LangChain
- rank-bm25 (hybrid keyword search)
- sentence-transformers (cross-encoder re-ranker)

### Features
1. Hybrid retrieval: merges BM25 keyword results with FAISS vector results.
2. Re-ranks merged candidates with a cross-encoder (`ms-marco-MiniLM-L-6-v2`).
3. Curates a small Q&A evaluation set grounded in the knowledge base.
4. Measures retrieval hit rate and saves results to `outputs/day20/eval_results.json`.

### Run
```
python src/day20_advanced_rag.py
```

### Outputs
- `outputs/day20/eval_results.json`

### Key Learning
- Hybrid search (keyword + vector)
- Cross-encoder re-ranking
- Simple RAG evaluation metrics

### Status
Implementation created. Requires Day-18 vector store.

## Notes
- Do not commit datasets, large model weights, or generated files.
- Keep `.gitignore` exclusions for data and model artifacts.
- Work incrementally; preserve existing day implementations.

