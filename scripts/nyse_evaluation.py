# nyse evaluation - seeing how well our NASDAQ-trained models do on NYSE data

import pandas as pd
import numpy as np
import json
import random
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

random.seed(42)
np.random.seed(42)

# load nyse data and the params we learned from nasdaq
print("=" * 60)
print("CROSS-SOURCE EVALUATION: NASDAQ → NYSE")
print("=" * 60)

nyse = pd.read_csv('nyse_formatted.csv')
print(f"\nNYSE records: {len(nyse)}")

with open('params_learned.json', 'r') as f:
    params = json.load(f)

# generate test pairs from nyse
print("\n--- Generating NYSE Test Pairs ---")

# positive pairs = same company name (these should match)
positive_pairs = []
for company, group in nyse.groupby('Company Name'):
    if len(group) > 1 and str(company).strip() != '':
        indices = group.index.tolist()
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                positive_pairs.append((indices[i], indices[j]))

print(f"Positive pairs (same company): {len(positive_pairs)}")

# trying to keep a similar ratio to what we had during training
target_negatives = max(len(positive_pairs) * 12, 5000)

# hard negatives - companies that look similar but aren't the same
print("Computing TF-IDF similarities for hard negatives...")
vectorizer = TfidfVectorizer(min_df=1, ngram_range=(1, 2))
tfidf_matrix = vectorizer.fit_transform(nyse['Company Name'].fillna(''))
# sample so we dont blow up memory
sample_size = min(3000, len(nyse))
sample_indices = random.sample(range(len(nyse)), sample_size)
tfidf_sample = tfidf_matrix[sample_indices]
sim_matrix = cosine_similarity(tfidf_sample)

positive_set = set((min(a, b), max(a, b)) for a, b in positive_pairs)
hard_negatives = set()
target_hard = int(target_negatives * 0.35)

for ii in range(len(sample_indices)):
    if len(hard_negatives) >= target_hard:
        break
    i = sample_indices[ii]
    sims = [(jj, sim_matrix[ii, jj]) for jj in range(len(sample_indices)) if jj != ii]
    sims.sort(key=lambda x: x[1], reverse=True)

    for jj, sim in sims[:10]:
        j = sample_indices[jj]
        if nyse.iloc[i]['Company Name'] != nyse.iloc[j]['Company Name']:
            pair = (min(i, j), max(i, j))
            if pair not in positive_set:
                hard_negatives.add(pair)
                if len(hard_negatives) >= target_hard:
                    break

print(f"Hard negatives: {len(hard_negatives)}")

# extra hard negatives from ETF families (vanguard vs vanguard etc - tricky ones)
extra_hard = set()
for pattern in ['Vanguard', 'SPDR', 'iShares', 'Invesco', 'Direxion', 'VanEck',
                'FT Vest', 'PGIM', 'Innovator', 'Goldman Sachs', 'JPMorgan']:
    matching = nyse[nyse['Company Name'].str.contains(pattern, case=False, na=False)]
    if len(matching) > 1:
        match_indices = matching.index.tolist()
        for i in range(min(len(match_indices), 15)):
            for j in range(i + 1, min(len(match_indices), 15)):
                idx1, idx2 = match_indices[i], match_indices[j]
                if nyse.iloc[idx1]['Company Name'] != nyse.iloc[idx2]['Company Name']:
                    pair = (min(idx1, idx2), max(idx1, idx2))
                    if pair not in positive_set and pair not in hard_negatives:
                        extra_hard.add(pair)

print(f"Extra hard negatives (ETF families): {len(extra_hard)}")

# medium negatives - same first letter, different company
medium_negatives = set()
target_medium = int(target_negatives * 0.30)
first_letter_groups = nyse.groupby(nyse['Company Name'].fillna('Z').str[0].str.upper())

for letter, group in first_letter_groups:
    if len(group) < 2 or len(medium_negatives) >= target_medium:
        continue
    indices = group.index.tolist()
    for _ in range(min(200, len(indices) * 5)):
        if len(medium_negatives) >= target_medium:
            break
        idx1, idx2 = random.sample(indices, 2)
        pair = (min(idx1, idx2), max(idx1, idx2))
        if nyse.iloc[idx1]['Company Name'] != nyse.iloc[idx2]['Company Name']:
            if pair not in positive_set and pair not in hard_negatives and pair not in extra_hard:
                medium_negatives.add(pair)

print(f"Medium negatives: {len(medium_negatives)}")

# random negatives to fill out the rest
random_negatives = set()
target_random = target_negatives - len(hard_negatives) - len(extra_hard) - len(medium_negatives)

attempts = 0
while len(random_negatives) < target_random and attempts < target_random * 5:
    idx1 = random.randint(0, len(nyse) - 1)
    idx2 = random.randint(0, len(nyse) - 1)
    if idx1 != idx2:
        pair = (min(idx1, idx2), max(idx1, idx2))
        if nyse.iloc[idx1]['Company Name'] != nyse.iloc[idx2]['Company Name']:
            if pair not in positive_set and pair not in hard_negatives and pair not in extra_hard and pair not in medium_negatives:
                random_negatives.add(pair)
    attempts += 1

print(f"Random negatives: {len(random_negatives)}")

# combine everything and shuffle
all_negatives = list(hard_negatives) + list(extra_hard) + list(medium_negatives) + list(random_negatives)
all_pairs = positive_pairs + all_negatives
all_labels = [1] * len(positive_pairs) + [0] * len(all_negatives)

combined = list(zip(all_pairs, all_labels))
random.shuffle(combined)
all_pairs, all_labels = zip(*combined)
all_pairs = list(all_pairs)
all_labels = list(all_labels)

print(f"\nTotal pairs: {len(all_pairs)}")
print(f"  Positive: {sum(all_labels)} ({sum(all_labels)/len(all_labels)*100:.1f}%)")
print(f"  Negative: {len(all_labels) - sum(all_labels)} ({(len(all_labels) - sum(all_labels))/len(all_labels)*100:.1f}%)")

# feature computation - same stuff we did for nasdaq
print("\n--- Computing Features ---")

def jaccard_similarity(s1, s2):
    s1, s2 = str(s1).lower().strip(), str(s2).lower().strip()
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    set1, set2 = set(s1.split()), set(s2.split())
    intersection = set1 & set2
    union = set1 | set2
    return len(intersection) / len(union) if union else 0.0

def tfidf_cosine_similarity(s1, s2):
    s1, s2 = str(s1).lower().strip(), str(s2).lower().strip()
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    try:
        vec = TfidfVectorizer()
        tfidf = vec.fit_transform([s1, s2])
        return cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except:
        return 0.0

fields = ['Company Name', 'Security Name', 'Symbol', 'Market Category', 'Financial Status']
field_keys = ['company', 'security', 'symbol', 'market_category', 'financial_status']

def compute_features(idx1, idx2):
    r1 = nyse.iloc[idx1]
    r2 = nyse.iloc[idx2]
    features = {}
    for field, key in zip(fields, field_keys):
        v1, v2 = str(r1[field]).strip(), str(r2[field]).strip()
        features[f'{key}_exact'] = 1.0 if v1.lower() == v2.lower() else 0.0
        features[f'{key}_jaccard'] = jaccard_similarity(v1, v2)
        features[f'{key}_tfidf'] = tfidf_cosine_similarity(v1, v2)
    return features

# run fellegi-sunter with the nasdaq-trained params
print("\n--- Running Fellegi-Sunter (NASDAQ-trained) on NYSE ---")

m_probs = params['m_probs']
u_probs = params['u_probs']
thresholds = params['feature_thresholds']
decision_threshold = params['decision_threshold']

def fellegi_sunter_score(features):
    log_lr = 0.0
    for feat_name in m_probs:
        if feat_name.endswith('_exact'):
            agrees = features[feat_name] == 1.0
        else:
            thresh_key = feat_name
            thresh = thresholds.get(thresh_key, 0.5)
            agrees = features[feat_name] >= thresh

        m = m_probs[feat_name]
        u = u_probs[feat_name]

        if agrees:
            lr = m / u if u > 0 else m / 0.001
        else:
            lr = (1 - m) / (1 - u) if (1 - u) > 0 else (1 - m) / 0.001

        if lr > 0:
            log_lr += np.log(lr)

    # convert log-odds to probability
    odds = np.exp(log_lr)
    probability = odds / (1 + odds)
    return probability

fs_predictions = []
fs_probabilities = []

for i, (pair, label) in enumerate(zip(all_pairs, all_labels)):
    if i % 500 == 0:
        print(f"  Processing pair {i}/{len(all_pairs)}...")

    features = compute_features(pair[0], pair[1])
    prob = fellegi_sunter_score(features)
    fs_probabilities.append(prob)
    fs_predictions.append(1 if prob >= decision_threshold else 0)

# try roberta if the service is up
print("\n--- Running RoBERTa (NASDAQ-trained) on NYSE ---")

roberta_available = False
roberta_predictions = []
roberta_probabilities = []

try:
    test_response = requests.get('http://localhost:5001/health', timeout=3)
    if test_response.status_code == 200:
        roberta_available = True
        print("RoBERTa service is running!")
except:
    print("RoBERTa service not available. Skipping RoBERTa evaluation.")

if roberta_available:
    for i, (pair, label) in enumerate(zip(all_pairs, all_labels)):
        if i % 100 == 0:
            print(f"  Processing pair {i}/{len(all_pairs)}...")

        r1 = nyse.iloc[pair[0]]
        r2 = nyse.iloc[pair[1]]

        try:
            response = requests.post('http://localhost:5001/predict', json={
                'record1': {
                    'companyName': str(r1['Company Name']),
                    'securityName': str(r1['Security Name']),
                    'symbol': str(r1['Symbol']),
                    'marketCategory': str(r1['Market Category']),
                    'financialStatus': str(r1['Financial Status'])
                },
                'record2': {
                    'companyName': str(r2['Company Name']),
                    'securityName': str(r2['Security Name']),
                    'symbol': str(r2['Symbol']),
                    'marketCategory': str(r2['Market Category']),
                    'financialStatus': str(r2['Financial Status'])
                }
            }, timeout=10)

            result = response.json()
            prob = result.get('probability', 0.5)
            roberta_probabilities.append(prob)
            roberta_predictions.append(1 if result.get('isMatch', False) else 0)
        except Exception as e:
            roberta_probabilities.append(0.5)
            roberta_predictions.append(0)

# ensemble - weighted combo of both models
if roberta_available:
    print("\n--- Computing Ensemble (α=0.6) ---")
    ALPHA = 0.6
    ensemble_probabilities = [
        ALPHA * fs_p + (1 - ALPHA) * rb_p
        for fs_p, rb_p in zip(fs_probabilities, roberta_probabilities)
    ]
    ensemble_predictions = [1 if p >= decision_threshold else 0 for p in ensemble_probabilities]

# print out all the results
print("\n" + "=" * 60)
print("RESULTS: Cross-Source Evaluation (NASDAQ → NYSE)")
print("=" * 60)

def print_metrics(name, y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except:
        auc = 0.0

    print(f"\n  {name}:")
    print(f"    Accuracy:  {acc:.4f} ({acc*100:.2f}%)")
    print(f"    Precision: {prec:.4f} ({prec*100:.2f}%)")
    print(f"    Recall:    {rec:.4f} ({rec*100:.2f}%)")
    print(f"    F1 Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"    AUC-ROC:   {auc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    print(f"    Confusion Matrix:")
    print(f"      TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"      FN={cm[1][0]}  TP={cm[1][1]}")

    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'auc': auc}

print(f"\nDataset: NYSE ({len(nyse)} records)")
print(f"Test pairs: {len(all_pairs)} (Positive: {sum(all_labels)}, Negative: {len(all_labels) - sum(all_labels)})")

fs_metrics = print_metrics("Fellegi-Sunter", all_labels, fs_predictions, fs_probabilities)

if roberta_available:
    rb_metrics = print_metrics("RoBERTa", all_labels, roberta_predictions, roberta_probabilities)
    ens_metrics = print_metrics("Ensemble (α=0.6)", all_labels, ensemble_predictions, ensemble_probabilities)

# summary table for the report
print("\n" + "=" * 60)
print("SUMMARY TABLE")
print("=" * 60)
print(f"{'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'AUC':>10}")
print("-" * 75)
print(f"{'Fellegi-Sunter':<25} {fs_metrics['accuracy']*100:>9.2f}% {fs_metrics['precision']*100:>9.2f}% {fs_metrics['recall']*100:>9.2f}% {fs_metrics['f1']*100:>9.2f}% {fs_metrics['auc']:>9.4f}")

if roberta_available:
    print(f"{'RoBERTa':<25} {rb_metrics['accuracy']*100:>9.2f}% {rb_metrics['precision']*100:>9.2f}% {rb_metrics['recall']*100:>9.2f}% {rb_metrics['f1']*100:>9.2f}% {rb_metrics['auc']:>9.4f}")
    print(f"{'Ensemble (α=0.6)':<25} {ens_metrics['accuracy']*100:>9.2f}% {ens_metrics['precision']*100:>9.2f}% {ens_metrics['recall']*100:>9.2f}% {ens_metrics['f1']*100:>9.2f}% {ens_metrics['auc']:>9.4f}")

print("\n" + "=" * 60)
print("NOTE: Market Category and Financial Status are synthetic.")
print("Models were trained on NASDAQ only — this tests generalisability.")
print("=" * 60)
