# ── IMPORTS ───────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
import warnings
warnings.filterwarnings('ignore')
print("Libraries loaded!")



# ── CREATE SPAM DATASET ───────────────────────────────────────
# Real SMS messages style data
spam_messages = [
    "Congratulations you won a free prize claim now",
    "FREE entry win cash prize call immediately",
    "You have been selected win 1000 dollars free",
    "Urgent your account suspended click link now",
    "Win free iPhone congratulations selected winner",
    "Free money guaranteed win lottery prize claim",
    "Click here free gift exclusive offer limited time",
    "You won free vacation claim your prize now call",
    "Special offer free cash prize win today urgent",
    "Congratulations winner free reward claim immediately",
    "Win big free prize money urgent call now today",
    "Free exclusive deal claim prize winner selected",
    "Urgent free money win prize click now limited",
    "You selected free winner prize claim today",
    "Free gift win cash urgent click prize now",
    "Lottery winner free prize money claim urgent now",
    "Win free money prize today urgent selected",
    "Claim free prize winner congratulations urgent",
    "Free cash win today prize urgent click now",
    "Selected winner free prize claim money urgent",
]

normal_messages = [
    "Hey are you coming to dinner tonight",
    "Can we meet tomorrow for the project discussion",
    "Please send me the report by end of day",
    "Happy birthday hope you have a great day",
    "The meeting has been rescheduled to 3pm",
    "Did you finish the homework for tomorrow class",
    "I will be late today stuck in traffic sorry",
    "Can you please call me when you are free",
    "Thanks for the help yesterday really appreciate it",
    "Let us catch up over lunch this week sometime",
    "The weather is nice today want to go for walk",
    "Please bring the documents when you come tomorrow",
    "How are you doing hope everything is well",
    "I sent you the files please check your email",
    "See you at the office tomorrow morning okay",
    "Great work on the presentation everyone loved it",
    "Can you pick up groceries on your way home",
    "The kids have school event on Saturday morning",
    "Just checking in how did the interview go",
    "Remember to drink water and take your medicine",
]

# Combine into DataFrame
messages = spam_messages + normal_messages
labels   = ['spam'] * 20 + ['normal'] * 20

df = pd.DataFrame({'message': messages, 'label': labels})

# Shuffle so spam and normal are mixed
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Dataset shape: {df.shape}")
print(f"\nLabel distribution:\n{df['label'].value_counts()}")
print(f"\nSample messages:")
print(df.head(5).to_string())


# ── TEXT EDA ──────────────────────────────────────────────────

# Add message length feature
df['message_length'] = df['message'].apply(len)
df['word_count']     = df['message'].apply(lambda x: len(x.split()))

print("Average message length by label:")
print(df.groupby('label')[['message_length', 'word_count']].mean().round(1))

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle('Spam vs Normal — Text Analysis', fontsize=14)

# Plot 1: Label distribution
df['label'].value_counts().plot(
    kind='bar', ax=axes[0],
    color=['#FF6B6B', '#4ECDC4'], edgecolor='black')
axes[0].set_title('Message Count by Label')
axes[0].set_xlabel('Label')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=0)

# Plot 2: Message length distribution
df[df['label']=='spam']['message_length'].hist(
    ax=axes[1], alpha=0.7, color='red', label='Spam', bins=15)
df[df['label']=='normal']['message_length'].hist(
    ax=axes[1], alpha=0.7, color='green', label='Normal', bins=15)
axes[1].set_title('Message Length Distribution')
axes[1].set_xlabel('Length (characters)')
axes[1].legend()

# Plot 3: Word count
df[df['label']=='spam']['word_count'].hist(
    ax=axes[2], alpha=0.7, color='red', label='Spam', bins=10)
df[df['label']=='normal']['word_count'].hist(
    ax=axes[2], alpha=0.7, color='green', label='Normal', bins=10)
axes[2].set_title('Word Count Distribution')
axes[2].set_xlabel('Word Count')
axes[2].legend()

plt.tight_layout()
plt.savefig('spam_eda.png', dpi=150)
plt.show()
print("EDA complete!")


# ── PREPARE DATA ──────────────────────────────────────────────
X = df['message']   # raw text messages
y = df['label']     # spam or normal

# Convert labels to numbers
# spam=1, normal=0
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(y)
# normal → 0, spam → 1
print(f"Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
    # stratify → keeps same spam/normal ratio in train and test
    # without this, test might have all spam and no normal
)

print(f"\nTrain size: {len(X_train)}")
print(f"Test size:  {len(X_test)}")

# ── TF-IDF VECTORIZATION ──────────────────────────────────────
vectorizer = TfidfVectorizer(
    lowercase=True,       # convert all to lowercase
    stop_words='english', # remove: the, is, are, a, an...
    max_features=500,     # keep only top 500 most important words
    ngram_range=(1, 2)    # use single words AND pairs of words
    # ngram (1,2) means:
    # "free prize" → also treated as one feature
    # captures phrases not just single words
)

# Fit on train → learn vocabulary FROM train only
# Transform train → convert to numbers
X_train_vec = vectorizer.fit_transform(X_train)

# Transform test → use SAME vocabulary from train
X_test_vec = vectorizer.transform(X_test)

print(f"\nVocabulary size: {len(vectorizer.vocabulary_)}")
print(f"Train matrix shape: {X_train_vec.shape}")
# (32, 500) → 32 messages, each with 500 TF-IDF features

# See some vocabulary words
vocab_sample = list(vectorizer.vocabulary_.keys())[:20]
print(f"\nSample vocabulary: {vocab_sample}")


# ── TRAIN MODEL ───────────────────────────────────────────────
model = MultinomialNB(alpha=1.0)
# alpha=1.0 → Laplace smoothing
# prevents probability = 0 for unseen words
# like giving every word at least 1 chance

model.fit(X_train_vec, y_train)
print("Naive Bayes model trained!")

# ── EVALUATE ──────────────────────────────────────────────────
y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)

print("=" * 45)
print("       SPAM CLASSIFIER REPORT CARD")
print("=" * 45)
print(f"Accuracy: {accuracy*100:.1f}%")
print()
print("Detailed Report:")
print(classification_report(y_test, y_pred,
      target_names=['Normal', 'Spam']))

# ── Confusion Matrix ──────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Spam'],
            yticklabels=['Normal', 'Spam'])
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()


# ── PREDICT NEW MESSAGES ──────────────────────────────────────
def predict_spam(message):
    # vectorize the message
    msg_vec = vectorizer.transform([message])
    # predict
    prediction = model.predict(msg_vec)[0]
    # get probability
    probability = model.predict_proba(msg_vec)[0]
    
    label = "🚨 SPAM" if prediction == 1 else "✅ NORMAL"
    confidence = max(probability) * 100
    
    print(f"Message:    '{message}'")
    print(f"Prediction: {label}  (confidence: {confidence:.1f}%)")
    print("-" * 55)

print("=" * 55)
print("TESTING NEW MESSAGES")
print("=" * 55)

predict_spam("Congratulations you won a free prize click now")
predict_spam("Hey can we meet tomorrow for lunch")
predict_spam("FREE money win cash prize urgent claim now")
predict_spam("Please send the report before end of day")
predict_spam("Win free iPhone selected winner call immediately")
predict_spam("Happy birthday hope you have wonderful day")

# Test with YOUR own message
your_message = "Exclusive offer limited time free gift claim"
predict_spam(your_message)