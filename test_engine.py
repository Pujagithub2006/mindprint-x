import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

print("==========================================================")
print("  MindPrint X: Headless Engine Simulator (v3)")
print("==========================================================")

DIMENSIONS = 32
TRAIN_SAMPLES = 20

print(f"[*] Provisioning {TRAIN_SAMPLES} baseline vectors...")
true_user_baseline = np.random.normal(loc=100.0, scale=5.0, size=(TRAIN_SAMPLES, DIMENSIONS))

scaler = StandardScaler()
X_train = scaler.fit_transform(true_user_baseline)

svm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)
svm.fit(X_train)
print("[*] SVM Trained. Baseline established.\n")

LOCK_THRESHOLD = 0.60
ABSORB_THRESHOLD = 0.80

def test_scenario(name, data_vector):
    X_test = scaler.transform(data_vector.reshape(1, -1))
    raw_score = svm.decision_function(X_test)[0]
    
    # Calibrated Sigmoid: SVM raw scores in 32D are very small (e.g., 0.01 to 0.1)
    # We multiply by 25 to stretch the curve so the centroid hits ~0.90+
    confidence = 1 / (1 + np.exp(-raw_score * 25)) 
    
    print(f"--- Scenario: {name} ---")
    print(f"Raw SVM Margin   : {raw_score:.4f}")
    print(f"Confidence Score : {confidence:.3f}")
    
    if confidence >= ABSORB_THRESHOLD:
        print("Status           : 🟢 AUTHENTICATED")
        print("Profile Action   : 💾 ABSORBED (High confidence, updating baseline)")
    elif confidence >= LOCK_THRESHOLD:
        print("Status           : 🟡 AUTHENTICATED (Buffer Zone)")
        print("Profile Action   : 🛑 REJECTED (Preventing data poisoning)")
    else:
        print("Status           : 🔴 LOCKED (Threat Detected)")
        print("Profile Action   : 🛑 REJECTED")
    print("-" * 30 + "\n")

# 1. The True Centroid (The absolute perfect mathematical average of your training data)
perfect_user = np.mean(true_user_baseline, axis=0)
test_scenario("True User (Perfect Match)", perfect_user)

# 2. Noisy User (Slight deviations, simulating natural human variance)
noisy_user = perfect_user + np.random.normal(0, 4, size=DIMENSIONS)
test_scenario("True User (Noisy/Fast Typing)", noisy_user)

# 3. Impostor (Brother typing with different rhythm)
impostor = np.random.normal(loc=180.0, scale=25.0, size=DIMENSIONS)
test_scenario("Impostor (Brother)", impostor)