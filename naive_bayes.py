import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load_and_prepare_data(filepath):
    """
    Load and prepare the dataset
    """
    try:
        # Try different encodings if needed
        try:
            df = pd.read_csv(filepath, encoding='latin-1')
        except:
            df = pd.read_csv(filepath, encoding='utf-8')
        
        # Common column names in spam datasets
        if 'v1' in df.columns and 'v2' in df.columns:
            df = df[['v1', 'v2']]
            df.columns = ['label', 'message']
        elif 'Category' in df.columns and 'Message' in df.columns:
            df = df[['Category', 'Message']]
            df.columns = ['label', 'message']
        else:
            print("Dataset structure:")
            print(df.columns.tolist())
            # Ask user to specify columns
            label_col = input("Enter the column name for labels: ")
            message_col = input("Enter the column name for messages: ")
            df = df[[label_col, message_col]]
            df.columns = ['label', 'message']
        
        # Clean data
        df = df.dropna(subset=['label', 'message'])
        df['message'] = df['message'].astype(str)
        
        # Check unique labels
        print(f"\nFound {len(df)} messages")
        print("Label distribution:")
        print(df['label'].value_counts())
        
        # Map labels - handle different label formats
        label_mapping = {}
        unique_labels = df['label'].unique()
        
        # Auto-detect common label formats
        for label in unique_labels:
            label_lower = str(label).lower().strip()
            if label_lower in ['ham', 'not spam', 'legit', '0']:
                label_mapping[label] = 0
            elif label_lower in ['spam', '1']:
                label_mapping[label] = 1
            else:
                # Ask user for unknown labels
                print(f"\nUnknown label found: '{label}'")
                user_input = input("Is this SPAM (1) or HAM (0)? Enter 1 for spam, 0 for ham: ")
                label_mapping[label] = int(user_input)
        
        df['label_num'] = df['label'].map(label_mapping)
        
        # Show mapping for clarity
        print("\nLabel mapping applied:")
        for label, num in label_mapping.items():
            category = "SPAM" if num == 1 else "HAM"
            print(f"  '{label}' → {num} ({category})")
        
        return df
    
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        print("Please check the file path and try again.")
        exit()
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        exit()

def evaluate_model(model, X_test, y_test, y_pred):
    """
    Evaluate and display model performance
    """
    print("\n" + "="*50)
    print("MODEL PERFORMANCE")
    print("="*50)
    
    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✓ Accuracy: {accuracy * 100:.2f}%")
    
    # Classification report
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['HAM', 'SPAM']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("📊 Confusion Matrix:")
    print(f"               Predicted")
    print(f"               HAM   SPAM")
    print(f"Actual HAM     {cm[0,0]:4d}   {cm[0,1]:4d}")
    print(f"Actual SPAM    {cm[1,0]:4d}   {cm[1,1]:4d}")
    
    # Additional metrics
    tn, fp, fn, tp = cm.ravel()
    print(f"\n📈 Additional Metrics:")
    print(f"True Negatives (HAM correctly identified): {tn}")
    print(f"False Positives (HAM mistaken as SPAM): {fp}")
    print(f"False Negatives (SPAM mistaken as HAM): {fn}")
    print(f"True Positives (SPAM correctly identified): {tp}")

def predict_single_message(model, vectorizer, message):
    """
    Predict if a single message is spam or ham
    """
    message_vec = vectorizer.transform([message])
    prediction = model.predict(message_vec)[0]
    probability = model.predict_proba(message_vec)[0]
    
    return prediction, probability

def main():
    print("="*50)
    print("SPAM DETECTION SYSTEM")
    print("="*50)
    
    # File path - you can change this to your actual path
    filepath = r"C:\Users\LENOVO\Downloads\spam.csv"
    # Alternative: Ask user for file path
    # filepath = input("Enter the path to your CSV file: ").strip()
    
    # -----------------------------
    # 1. LOAD AND PREPARE DATA
    # -----------------------------
    print("\n📂 Loading dataset...")
    df = load_and_prepare_data(filepath)
    
    # -----------------------------
    # 2. SPLIT DATA
    # -----------------------------
    print("\n🔀 Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        df['message'], df['label_num'], 
        test_size=0.2, 
        random_state=42,
        stratify=df['label_num']  # Maintain class distribution
    )
    
    print(f"   Training samples: {len(X_train):,}")
    print(f"   Testing samples: {len(X_test):,}")
    
    # -----------------------------
    # 3. TEXT VECTORIZATION
    # -----------------------------
    print("\n🔠 Vectorizing text data...")
    vectorizer = CountVectorizer(
        stop_words='english',  # Remove common English words
        max_features=5000      # Limit features to most common words
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"   Vocabulary size: {len(vectorizer.vocabulary_):,} words")
    
    # -----------------------------
    # 4. TRAIN MODEL
    # -----------------------------
    print("\n🤖 Training Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    print("   ✓ Model training completed!")
    
    # -----------------------------
    # 5. EVALUATE MODEL
    # -----------------------------
    y_pred = model.predict(X_test_vec)
    evaluate_model(model, X_test_vec, y_test, y_pred)
    
    # -----------------------------
    # 6. INTERACTIVE PREDICTION
    # -----------------------------
    print("\n" + "="*50)
    print("INTERACTIVE SPAM DETECTOR")
    print("="*50)
    print("Type messages to check if they're spam or ham.")
    print("Commands:")
    print("  'exit' - Quit the program")
    print("  'test' - Test with sample messages")
    print("  'stats' - Show model statistics")
    print("-" * 50)
    
    # Sample messages for testing
    sample_messages = {
        "ham": [
            "Hey, are we still meeting for lunch tomorrow?",
            "Your package has been delivered. Track at www.courier.com/12345",
            "Mom: Don't forget to buy milk on your way home",
            "Meeting rescheduled to 3 PM tomorrow in conference room B"
        ],
        "spam": [
            "WINNER! You've won a $1000 Walmart gift card! Click here to claim: bit.ly/fake123",
            "URGENT: Your bank account has been suspended. Call immediately: 1-800-FAKE-NUM",
            "Congratulations! You're selected for a free iPhone 15. Claim now: scam-site.com",
            "Make $5000 weekly from home! No experience needed. Start today: money-scam.net"
        ]
    }
    
    while True:
        print("\n" + "-" * 30)
        user_input = input("Enter message (or command): ").strip()
        
        if user_input.lower() == 'exit':
            print("\n👋 Thank you for using the Spam Detection System!")
            break
            
        elif user_input.lower() == 'test':
            print("\n🧪 Testing with sample messages...")
            for category, messages in sample_messages.items():
                print(f"\n{category.upper()} messages:")
                for msg in messages:
                    pred, prob = predict_single_message(model, vectorizer, msg)
                    result = "🔴 SPAM" if pred == 1 else "🟢 HAM"
                    spam_prob = prob[1] * 100
                    print(f"  {result} ({spam_prob:.1f}% spam) - '{msg[:60]}...'")
            continue
            
        elif user_input.lower() == 'stats':
            print(f"\n📊 Model Statistics:")
            print(f"  Training samples: {len(X_train):,}")
            print(f"  Testing samples: {len(X_test):,}")
            print(f"  Vocabulary size: {len(vectorizer.vocabulary_):,}")
            print(f"  Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
            continue
            
        elif not user_input:
            print("⚠️  Please enter a message or command.")
            continue
        
        # Make prediction
        try:
            prediction, probabilities = predict_single_message(model, vectorizer, user_input)
            
            # Display results
            print("\n" + "="*50)
            print("PREDICTION RESULT")
            print("="*50)
            
            if prediction == 1:
                print("🔴 Classification: SPAM")
            else:
                print("🟢 Classification: HAM (Not Spam)")
            
            print(f"\n📊 Confidence Scores:")
            print(f"  Probability of being HAM: {probabilities[0] * 100:.2f}%")
            print(f"  Probability of being SPAM: {probabilities[1] * 100:.2f}%")
            
            print(f"\n💡 Message analyzed: '{user_input[:100]}{'...' if len(user_input) > 100 else ''}'")
            
            # Show top words contributing to prediction
            print(f"\n🔍 Top words considered:")
            words = vectorizer.get_feature_names_out()
            coef = model.feature_log_prob_[prediction] - model.feature_log_prob_[1 - prediction]
            top_indices = np.argsort(coef)[-5:]  # Top 5 words
            top_words = words[top_indices]
            print(f"  Most indicative words: {', '.join(top_words)}")
            
        except Exception as e:
            print(f"⚠️  Error processing message: {str(e)}")

if __name__ == "__main__":
    main()