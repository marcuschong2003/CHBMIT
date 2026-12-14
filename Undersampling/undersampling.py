import numpy as np
import pandas as pd
import time
from sklearn.model_selection import GroupShuffleSplit
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics.pairwise import euclidean_distances
from kmedoids import fasterpam

healthy_removed_indices = np.loadtxt("F:\\Excluded_healthy_index.csv", delimiter = ",")
ictal_removed_indices = np.loadtxt("F:\\Excluded_ictal_index.csv", delimiter = ",")

#print(healthy_removed_indices.shape)
patient_sample_remove_healthy = [int(x) for x in np.unique(healthy_removed_indices[:,0]).tolist()]
patient_sample_remove_ictal = [int(x) for x in np.unique(ictal_removed_indices[:,0]).tolist()]
# ictal_remove_patient_03 = ictal_removed_indices[ictal_removed_indices[:,0] == 3.0,1]
# int_indices = [int(x) for x in ictal_remove_patient_03.tolist()]

def filter_rows(file, indices):
    with open(file, "r") as f:
        for idx, line in enumerate(f):
            if idx not in indices:
                yield line

# ictal_clean = pd.read_csv("F:\\CHB-MIT\\Ictal_03.csv",sep = ",", skiprows = int_indices).to_numpy()
# ictal = pd.read_csv("F:\\CHB-MIT\\Ictal_03.csv",sep = ",").to_numpy()
# ictal_clean_index = pd.read_csv("F:\\Ictal_index_03.csv",sep = ",", skiprows = int_indices).to_numpy()
# ictal_index = pd.read_csv("F:\\Ictal_index_03.csv",sep = ",").to_numpy()
print(patient_sample_remove_healthy)
print(patient_sample_remove_ictal)

def doubledigit(x):
    return f"0{x}" if x<10 else str(x)

gss = GroupShuffleSplit(n_splits = 1, test_size= 0.2, random_state = 42)
smote = SMOTE(random_state = 42)
rus = RandomUnderSampler(random_state = 42, sampling_strategy = 0.1)

for x in range(4):
    timestamp = time.time()
    if x in patient_sample_remove_healthy:
        int_indices = [int(x) for x in healthy_removed_indices[healthy_removed_indices[:,0] == float(x),1]]
        healthy_clean = pd.read_csv(f"F:\\CHB-MIT\\Non-Ictal_{doubledigit(x)}.csv", skiprows = int_indices)
        healthy_indices = pd.read_csv(f"F:\\Non-Ictal_index_{doubledigit(x)}.csv", skiprows= int_indices)
    else:
        healthy_clean = pd.read_csv(f"F:\\CHB-MIT\\Non-Ictal_{doubledigit(x)}.csv")
        healthy_indices = pd.read_csv(f"F:\\Non-Ictal_index_{doubledigit(x)}.csv")
    if x in patient_sample_remove_ictal:
        int_indices = [int(x) for x in ictal_removed_indices[ictal_removed_indices[:,0] == float(x),1]]
        ictal_clean = pd.read_csv(f"F:\\CHB-MIT\\Ictal_{doubledigit(x)}.csv", skiprows = int_indices)
        ictal_indices = pd.read_csv(f"F:\\Ictal_index_{doubledigit(x)}.csv", skiprows= int_indices)
    else:
        ictal_clean = pd.read_csv(f"F:\\CHB-MIT\\Ictal_{doubledigit(x)}.csv")
        ictal_indices = pd.read_csv(f"F:\\Ictal_index_{doubledigit(x)}.csv")
    print(f"Time used to read Non-Ictal and Ictal data for patient {x+1}: {time.time()-timestamp} seconds")
    current = time.time()
    healthy_clean = healthy_clean.to_numpy()
    ictal_clean = ictal_clean.to_numpy()
    healthy_indices = healthy_indices.to_numpy()
    ictal_indices = ictal_indices.to_numpy()
    healthy_idx = np.char.add(healthy_indices[:,0].astype(str),healthy_indices[:,1].astype(str))
    ictal_idx = np.char.add(ictal_indices[:,0].astype(str),ictal_indices[:,1].astype(str))
    healthy_indices = np.column_stack([healthy_indices,healthy_idx])
    ictal_indices = np.column_stack([ictal_indices,ictal_idx])
    healthy_label = np.array([0]*healthy_indices.shape[0])

    healthy_train_idx, healthy_test_idx = next(gss.split(healthy_clean, healthy_label, healthy_idx))
    healthy_train_X = healthy_clean[healthy_train_idx,:]
    healthy_train_Y = np.array([0]*len(healthy_train_idx))
    healthy_test_X = healthy_clean[healthy_test_idx,:]
    healthy_test_Y = np.array([0]*len(healthy_test_idx))
    healthy_train_indices = healthy_indices[healthy_train_idx,-1]
    print(healthy_train_X.shape)
    print(healthy_train_Y.shape)
    print(healthy_train_idx.shape)

    healthy_train_idx, healthy_val_idx = next(gss.split(healthy_train_X,healthy_train_Y, healthy_train_indices))
    healthy_final_train_X = healthy_train_X[healthy_train_idx,:]
    healthy_final_train_Y = np.array([0]*len(healthy_train_idx))
    healthy_val_X = healthy_train_X[healthy_val_idx, :]
    healthy_val_Y = np.array([0]*len(healthy_val_idx))
    print(f"Final Healthy Train Size: {healthy_final_train_X.shape}")
    print(f"Final Healthy Train Size: {healthy_final_train_Y.shape}")
    print(f"Final Healthy Validation Size: {healthy_val_X.shape}")
    print(f"Final Healthy Validation Size: {healthy_val_Y.shape}")
    print(f"Time to process healthy data: {time.time() - current}")
    current = time.time()

    ictal_val_idx = np.unique(ictal_indices[:,-1]).tolist()[-3:-1]
    test_val_indices = np.unique(ictal_indices[:,-1]).tolist()[-3:]

    ictal_test_X = ictal_clean[ictal_indices[:,-1] == np.unique(ictal_indices[:,-1]).tolist()[-1], :]
    ictal_test_Y = np.array([1]*ictal_test_X.shape[0])
    ictal_val_X = ictal_clean[np.isin(ictal_indices[:,-1], ictal_val_idx), :]
    ictal_val_Y = np.array([1]*ictal_val_X.shape[0])
    ictal_train_X = ictal_clean[~np.isin(ictal_indices[:,-1], test_val_indices), :]
    ictal_train_Y = np.array([1]*ictal_train_X.shape[0])
    print(f"Final Ictal Train Size: {ictal_train_X.shape}")
    print(f"Final Ictal Train Size: {ictal_train_Y.shape}")
    print(f"Final Ictal Validation Size: {ictal_val_X.shape}")
    print(f"Final Ictal Validation Size: {ictal_val_Y.shape}")
    print(f"Final Ictal Test Size: {ictal_test_X.shape}")
    print(f"Final Ictal Test Size: {ictal_test_Y.shape}")
    print(f"Time to process ictal data: {time.time() - current}")
    current = time.time()

    raw_ratio_train_X = np.vstack([healthy_train_X, ictal_train_X])
    raw_ratio_train_Y = np.vstack([0]*healthy_train_X.shape[0] + [1]*ictal_train_X.shape[0])

    X_undersampled, Y_undersampled = rus.fit_resample(raw_ratio_train_X, raw_ratio_train_Y)
    print(f"Undersampled Size: {X_undersampled.shape}")
    print(f"Undersampled Size: {Y_undersampled.shape}")
    print(f"Time to undersample: {time.time() - current}")
    current = time.time()
    undersampled_healthy_indices = np.flatnonzero(Y_undersampled == 0)
    diss = euclidean_distances(X_undersampled[undersampled_healthy_indices,:])
    print(f"Time to calculate distances: {time.time() - current}")
    current = time.time()
    fp = fasterpam(diss, 10*(ictal_train_X.shape[0]))
    X_medoids_indices = fp.medoids
    undersampled_ictal_indices = np.flatnonzero(Y_undersampled == 1)
    undersampled_ictal_X = X_undersampled[undersampled_ictal_indices,:]
    X_medoids_indices_pre_undersample = undersampled_healthy_indices[X_medoids_indices]
    X_medoids = X_undersampled[X_medoids_indices_pre_undersample,:]
    print(f"Medoids Size: {X_medoids.shape}")
    print(f"Time to do k medoids clustering: {time.time() - current}")
    current = time.time()
    post_K_medoids_X = np.vstack([X_medoids, undersampled_ictal_X])
    post_K_medoids_Y = np.vstack([0]*X_medoids.shape[0] + [1]*undersampled_ictal_X.shape[0])
    print(f"Time to recompile undersampled data: {time.time() - current}")
    current = time.time()
    X_oversampled , Y_oversampled = smote.fit_resample(post_K_medoids_X, post_K_medoids_Y)
    print(f"Oversampled Size: {X_oversampled.shape}")
    print(f"Oversampled Size: {Y_oversampled.shape}")
    print(f"Time to do ictal oversampling: {time.time() - current}")
    current = time.time()

    print(f"Patient {x} Sanity Check:")
    print(f"Final Healthy Train Size: {healthy_final_train_X.shape}")
    print(f"Final Healthy Train Size: {healthy_final_train_Y.shape}")
    print(f"Final Healthy Validation Size: {healthy_val_X.shape}")
    print(f"Final Healthy Validation Size: {healthy_val_Y.shape}")
    print(f"Final Healthy Test Size: {healthy_test_X.shape}")
    print(f"Final Healthy Test Size: {healthy_test_Y.shape}")
    print(f"Final Ictal Train Size: {ictal_train_X.shape}")
    print(f"Final Ictal Train Size: {ictal_train_Y.shape}")
    print(f"Final Ictal Validation Size: {ictal_val_X.shape}")
    print(f"Final Ictal Validation Size: {ictal_val_Y.shape}")
    print(f"Final Ictal Test Size: {ictal_test_X.shape}")
    print(f"Final Ictal Test Size: {ictal_test_Y.shape}")
    print(f"Undersampled Size: {X_undersampled.shape}")
    print(f"Undersampled Size: {Y_undersampled.shape}")
    print(f"Medoids Size: {X_medoids.shape}")
    print(f"Oversampled Size: {X_oversampled.shape}")
    print(f"Oversampled Size: {Y_oversampled.shape}")

    if x in patient_sample_remove_healthy or x in patient_sample_remove_ictal:
        del int_indices
    del healthy_clean, ictal_clean, healthy_indices, ictal_indices
    del healthy_idx, ictal_idx, healthy_label
    del healthy_train_idx, healthy_test_idx, healthy_train_indices, healthy_val_idx
    del healthy_train_X, healthy_train_Y, healthy_test_X, healthy_test_Y
    del healthy_final_train_X, healthy_final_train_Y
    del healthy_val_X, healthy_val_Y
    del ictal_val_X, test_val_indices
    del raw_ratio_train_X, raw_ratio_train_Y
    del X_undersampled, Y_undersampled
    del diss, fp, X_medoids
    del post_K_medoids_X, post_K_medoids_Y
    del X_oversampled, Y_oversampled
