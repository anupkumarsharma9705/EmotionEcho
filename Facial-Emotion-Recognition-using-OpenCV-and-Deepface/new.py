# Import necessary libraries
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score
from imblearn.over_sampling import SMOTE
from nltk.stem import WordNetLemmatizer
from django.contrib import messages
from .models import Upload_dataset_model, Logistic

# Function to preprocess text data
def preprocess_text(text):
    wo = WordNetLemmatizer()
    text = re.sub('[^a-zA-Z]', ' ', text)  # Remove non-alphabetic characters
    text = text.lower()  # Convert text to lowercase
    text = text.split()  # Tokenize text into words
    text = [wo.lemmatize(word) for word in text]  # Lemmatize words
    text = ' '.join(text)  # Join processed words back into a string
    return text

# Function to train Logistic Regression model
def train_logistic_regression(req):
    # Assuming you have a Django model Upload_dataset_model with 'Dataset' and 'label' fields
    latest_dataset = Upload_dataset_model.objects.last()
    df = pd.read_csv(latest_dataset.Dataset)  # Read dataset from uploaded file
    
    # Preprocess messages in the dataset
    df['message'] = df['message'].apply(preprocess_text)
    
    # Split dataset into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.25, random_state=42)
    
    # Vectorize text data using TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(ngram_range=(1, 3), stop_words='english', max_features=15000)
    X_train_vect = vectorizer.fit_transform(X_train)
    X_test_vect = vectorizer.transform(X_test)
    
    # Apply SMOTE for oversampling to handle class imbalance
    smote = SMOTE()
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_vect, y_train)
    
    # Train Logistic Regression model
    clf = LogisticRegression(solver='lbfgs')
    clf.fit(X_train_resampled, y_train_resampled)
    
    # Predict on test data
    y_pred = clf.predict(X_test_vect)
    
    # Calculate performance metrics
    accuracy = round(accuracy_score(y_test, y_pred) * 100, 3)
    precision = round(precision_score(y_test, y_pred, average='macro') * 100, 3)
    f1 = round(f1_score(y_test, y_pred, average='macro') * 100, 3)
    recall = round(recall_score(y_test, y_pred, average='macro') * 100, 3)
    
    # Save results to Django model (assuming you have a model 'Logistic' to store results)
    Logistic.objects.create(Accuracy=accuracy, Precision=precision, F1_Score=f1, Recall=recall, Name='Logistic Regression')
    
    # Fetch latest saved results
    latest_results = Logistic.objects.last()
    
    # Display success message
    messages.success(req, 'Algorithm executed successfully')
    
    # Render template with latest results
    return render(req, 'admin/admin-anm-algorithm.html', {'i': latest_results})
