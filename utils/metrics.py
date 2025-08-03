from sklearn.metrics import hamming_loss,label_ranking_loss,\
    label_ranking_average_precision_score,f1_score

def calculate_confusion_matrix(y_hat, y):
    y_hat = np.array(y_hat)
    y = np.array(y)

    n, m = y_hat.shape
    TP = np.zeros(m)
    FP = np.zeros(m)
    TN = np.zeros(m)
    FN = np.zeros(m)

    for h in range(m):
        for v in range(n):
            if y_hat[v, h] == 1 and y[v, h] == 1:
                TP[h] += 1
            elif y_hat[v, h] == 1 and y[v, h] == 0:
                FP[h] += 1
            elif y_hat[v, h] == 0 and y[v, h] == 1:
                FN[h] += 1
            elif y_hat[v, h] == 0 and y[v, h] == 0:
                TN[h] += 1

    return TP, FP, TN, FN

def Accuracy(y_hat, y):
    count = 0
    k = 0
    for i in range(y.shape[0]):
        p = sum(np.logical_and(y[i], y_hat[i]))
        q = sum(np.logical_or(y[i], y_hat[i]))
        if q == 0:
            k += 1
            continue
        count += p / q
    return count / (y.shape[0] - k)




import numpy as np

def evaluate_metrics(score_label, y, threshold=0.5):
    preds = np.where(score_label >= threshold, 1, 0)
    y_hat = preds.copy()
    AP = label_ranking_average_precision_score(y, y_hat)
    rloss = label_ranking_loss(y,y_hat)
    accuracy = Accuracy(y_hat, y)
    hamm_loss = hamming_loss(y,y_hat)
    f1_e = f1_score(y, y_hat, average='samples')
    f1_macro = f1_score(y, y_hat, average='macro')
    f1_micro = f1_score(y, y_hat, average='micro')
    # Calculate confusion matrix
    TP, FP, TN, FN = calculate_confusion_matrix(y_hat, y)
    return AP, rloss, accuracy, hamm_loss, f1_e, f1_macro, f1_micro, TP, FP, TN, FN





