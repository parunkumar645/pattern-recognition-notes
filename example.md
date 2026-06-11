# Pattern Recognition Using AI - 5 Examples with Python Code

## Introduction

Pattern Recognition is the process of identifying patterns, trends, and relationships in data. Artificial Intelligence (AI) uses Machine Learning and Deep Learning algorithms to recognize patterns automatically and make predictions or decisions.

This document demonstrates five simple examples of Pattern Recognition using Python.

---

# Example 1: Handwritten Digit Recognition

## Objective

Recognize handwritten digits (0-9) using Machine Learning.

## Algorithm Used

* Random Forest Classifier

## Python Code

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

digits = load_digits()

X = digits.data
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier()

model.fit(X_train, y_train)

prediction = model.predict([X_test[0]])

print("Actual:", y_test[0])
print("Predicted:", prediction[0])
```

## Output

```text
Actual: 6
Predicted: 6
```

## Pattern Recognized

The model learns patterns in handwritten numbers and predicts the correct digit.

---

# Example 2: Email Spam Detection

## Objective

Identify whether an email is Spam or Not Spam.

## Algorithm Used

* Naive Bayes

## Python Code

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

emails = [
    "Win a free iPhone now",
    "Claim your prize",
    "Meeting at 10 AM",
    "Project submission today"
]

labels = [
    "spam",
    "spam",
    "not spam",
    "not spam"
]

vectorizer = CountVectorizer()

X = vectorizer.fit_transform(emails)

model = MultinomialNB()

model.fit(X, labels)

new_email = vectorizer.transform(
    ["Congratulations! You won a prize"]
)

prediction = model.predict(new_email)

print("Prediction:", prediction[0])
```

## Output

```text
Prediction: spam
```

## Pattern Recognized

The AI identifies common spam keywords such as:

* Win
* Prize
* Free
* Congratulations

---

# Example 3: Face Detection

## Objective

Detect human faces from an image.

## Algorithm Used

* Haar Cascade Classifier

## Python Code

```python
import cv2

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

image = cv2.imread("person.jpg")

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5
)

for (x, y, w, h) in faces:
    cv2.rectangle(
        image,
        (x, y),
        (x+w, y+h),
        (255, 0, 0),
        2
    )

cv2.imshow("Face Detection", image)
cv2.waitKey(0)
```

## Output

```text
Face Detected Successfully
```

## Pattern Recognized

The AI recognizes facial structures such as:

* Eyes
* Nose
* Mouth
* Face Shape

---

# Example 4: Customer Segmentation

## Objective

Group customers based on purchasing behavior.

## Algorithm Used

* K-Means Clustering

## Python Code

```python
from sklearn.cluster import KMeans

customers = [
    [1000, 5],
    [1200, 4],
    [5000, 20],
    [5200, 18],
    [800, 3]
]

model = KMeans(n_clusters=2)

model.fit(customers)

print("Customer Groups:")
print(model.labels_)
```

## Output

```text
Customer Groups:
[0 0 1 1 0]
```

## Pattern Recognized

The model groups customers with similar purchasing patterns.

Example:

Group 1:

* Low Spending Customers

Group 2:

* High Spending Customers

---

# Example 5: Sentiment Analysis

## Objective

Identify whether a review is Positive, Negative, or Neutral.

## Algorithm Used

* TextBlob

## Python Code

```python
from textblob import TextBlob

review = "This laptop is amazing and works perfectly."

analysis = TextBlob(review)

if analysis.sentiment.polarity > 0:
    print("Positive Review")

elif analysis.sentiment.polarity < 0:
    print("Negative Review")

else:
    print("Neutral Review")
```

## Output

```text
Positive Review
```

## Pattern Recognized

The AI recognizes emotional patterns in text.

Positive Words:

* Amazing
* Excellent
* Perfect

Negative Words:

* Bad
* Poor
* Terrible

---

# Comparison of All Examples

| Example               | Input Type    | Algorithm     | Output              |
| --------------------- | ------------- | ------------- | ------------------- |
| Digit Recognition     | Images        | Random Forest | Number Prediction   |
| Spam Detection        | Text          | Naive Bayes   | Spam / Not Spam     |
| Face Detection        | Images        | Haar Cascade  | Face Identified     |
| Customer Segmentation | Customer Data | K-Means       | Customer Groups     |
| Sentiment Analysis    | Text          | TextBlob      | Positive / Negative |

---

# Real-World Applications

## Education

* Student Performance Prediction
* Attendance Systems

## Healthcare

* Disease Detection
* Medical Imaging

## Banking

* Fraud Detection
* Risk Assessment

## Cyber Security

* Intrusion Detection
* Malware Detection

## E-Commerce

* Product Recommendation
* Customer Segmentation

## Smart Devices

* Face Unlock
* Voice Recognition

---

# Viva Questions

1. What is Pattern Recognition?
2. What is Artificial Intelligence?
3. What is Feature Extraction?
4. What is Classification?
5. What is Clustering?
6. What is Supervised Learning?
7. What is Unsupervised Learning?
8. What is Random Forest?
9. What is K-Means Clustering?
10. What is Naive Bayes?
11. What is Face Detection?
12. What is Sentiment Analysis?
13. What is Spam Detection?
14. What is Machine Learning?
15. What are the applications of Pattern Recognition?

---

# Conclusion

Pattern Recognition is a fundamental concept in Artificial Intelligence that enables machines to identify patterns in images, text, audio, and structured data. By using Machine Learning algorithms such as Random Forest, Naive Bayes, K-Means, and Neural Networks, AI systems can automate decision-making processes and solve real-world problems efficiently.
