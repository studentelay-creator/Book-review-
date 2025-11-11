import re, string, pandas as pd, numpy as np

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
nltk.download('stopwords')
nltk.download('wordnet')

try:
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
except:
    stop_words = set([...])  # fallback list omitted for brevity
    lemmatizer = None

def clean_text(text):
    if pd.isna(text) or not isinstance(text, str): return ""
    text = re.sub(r"http\S+|www\S+|@\w+", "", text.lower())
    text = re.sub(f"[{string.punctuation}]", " ", text)
    tokens = [w for w in text.split() if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

def process_text_in_batches(df, text_column="review/text", batch_size=10000):
    cleaned = []
    for i in range(0, len(df), batch_size):
        batch = df[text_column].iloc[i:i+batch_size]
        cleaned.extend(batch.apply(clean_text).tolist())
    return cleaned

def create_synthetic_rating(text):
    if pd.isna(text): return 3.0
    text = text.lower()
    if any(w in text for w in ['amazing', 'perfect', 'masterpiece', 'brilliant', 'outstanding', 'incredible', 
                                          'fantastic', 'exceptional', 'phenomenal', 'superb', 'magnificent', 'breathtaking', 
                                          'stunning', 'flawless', 'extraordinary']): return 5.0
    if any(w in text for w in ['terrible', 'awful', 'horrible', 'worst', 'hate', 'disgusting',
                                          'atrocious', 'dreadful', 'appalling', 'pathetic', 'abysmal', 'unbearable',
                                          'insufferable', 'excruciating', 'disastrous']): return 1.0
    if any(w in text for w in ['good', 'great', 'excellent', 'love', 'enjoyed', 'liked', 'recommend',
                                          'wonderful', 'nice', 'solid', 'engaging', 'compelling', 'captivating',
                                          'fascinating', 'inspiring', 'moving', 'addictive', 'gripping']): return 4.0
    if any(w in text for w in ['bad', 'boring', 'disappointing', 'poor', 'waste', 'regret',
                                          'dull', 'mediocre', 'underwhelming', 'confusing', 'tedious', 'predictable',
                                          'slow', 'weak', 'lacking', 'frustrating', 'annoying']): return 2.0
    return 3.0

def extract_domain_features(df):
    if 'review/score' in df.columns:
        df['review_score'] = pd.to_numeric(df['review/score'], errors='coerce').fillna(3.0)
    else:
        df['review_score'] = df['review/text'].apply(create_synthetic_rating)
    df['is_harsh_critic'] = (df['review_score'] <= 2.0).astype(int)
    df['is_enthusiastic_fan'] = (df['review_score'] >= 4.5).astype(int)
    df['review_length'] = df['review/text'].str.len().fillna(0)
    df['word_count'] = df['review/text'].str.split().str.len().fillna(0)
    df['complexity_score'] = df['review/text'].str.count(r'[.!?]+').fillna(0) / (df['word_count'] + 1) * 100
    df['is_long_review'] = (df['review_length'] > df['review_length'].quantile(0.8)).astype(int)
    df['uses_complex_words'] = df['review/text'].str.contains(r'\b(?:analysis|critique|literary|narrative|protagonist)\b', case=False, na=False).astype(int)
    df['sentiment_polarity'] = df['review/text'].str.count('good|great|excellent|love') - df['review/text'].str.count('bad|poor|terrible|hate')
    df['sentiment_polarity'] = df['sentiment_polarity'] / (df['word_count'] + 1)
    df['potential_fake_review'] = (abs(df['sentiment_polarity'] - (df['review_score'] - 3) / 2) > 0.7).astype(int)
    df['mentions_price'] = df['review/text'].str.contains(r'\b(?:price|cost|expensive|cheap)\b', case=False, na=False).astype(int)
    df['price_complaint'] = df['review/text'].str.contains(r'\b(?:overpriced|not worth|waste.*money)\b', case=False, na=False).astype(int)
    df['praises_illustrations'] = df['review/text'].str.contains(r'\b(?:illustration|picture|artwork)\b', case=False, na=False).astype(int)
    df['mentions_writing_quality'] = df['review/text'].str.contains(r'\b(?:writing|prose|style|grammar)\b', case=False, na=False).astype(int)
    df['academic_language'] = df['review/text'].str.contains(r'\b(?:research|academic|theory)\b', case=False, na=False).astype(int)
    df['educational_use'] = df['review/text'].str.contains(r'\b(?:class|student|teach|textbook)\b', case=False, na=False).astype(int)
    df['mentions_characters'] = df['review/text'].str.contains(r'\b(?:character|protagonist|villain)\b', case=False, na=False).astype(int)
    df['mentions_plot'] = df['review/text'].str.contains(r'\b(?:plot|story|twist|ending)\b', case=False, na=False).astype(int)
    df['exclamation_ratio'] = df['review/text'].str.count('!') / (df['review_length'] + 1)
    return df