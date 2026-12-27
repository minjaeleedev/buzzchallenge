## Overview

The previous section presented a set of model metrics, all calculated at a single classification threshold value. 
But if you want to evaluate a model's quality across all possible thresholds, you need different tools.

## Receiver-operating characteristic curve (ROC)

The [**ROC curve**](https://developers.google.com/machine-learning/glossary#roc-receiver-operating-characteristic-curve) is a visual representation of model performance across all thresholds. 
The long version of the name, receiver operating characteristic, is a holdover from WWII radar detection.

The ROC curve is drawn by calculating the true positive rate (TPR) and false positive rate (FPR) at every possible threshold (in practice, at selected intervals), then graphing TPR over FPR. 
A perfect model, which at some threshold has a TPR of 1.0 and a FPR of 0.0, can be represented by either a point at (0, 1) if all other thresholds are ignored, or by the following:

![Figure 1. A graph of TPR (y-axis) against FPR (x-axis) showing the
performance of a perfect model: a line from (0,1) to (1,1).](https://developers.google.com/static/machine-learning/crash-course/images/auc_1-0.png)

**Figure 1.** ROC and AUC of a hypothetical perfect model.

## Area under the curve (AUC)

The [**area under the ROC curve (AUC)**](https://developers.google.com/machine-learning/glossary#AUC) represents the probability that the model, if given a randomly chosen positive and negative example, will rank the positive higher than the negative.

The perfect model above, containing a square with sides of length 1, has an area under the curve (AUC) of 1.0. 
This means there is a 100% probability that the model will correctly rank a randomly chosen positive example higher than a randomly chosen negative example. 
In other words, looking at the spread of data points below, AUC gives the probability that the model will place a randomly chosen square to the right of a randomly chosen circle, independent of where the threshold is set.

![Figure 2. Visualization of a classifier with AUC = 1.0, where all positive examples are ranked to the right of negative examples.](https://developers.google.com/static/machine-learning/crash-course/images/no_slider_data.png)

**Figure 2.** A spread of predictions for a binary classification model. AUC is the chance a randomly chosen square is positioned to the right of a randomly chosen circle.

In more concrete terms, a spam classifier with AUC of 1.0 always assigns a random spam email a higher probability of being spam than a random legitimate email. 
The actual classification of each email depends on the threshold that you choose.

For a binary classifier, a model that does exactly as well as random guesses or coin flips has a ROC that is a diagonal line from (0,0) to (1,1). 
The AUC is 0.5, representing a 50% probability of correctly ranking a random positive and negative example.

> 보충설명 - 무작위 모델의 ROC는 왜 대각선일까?
> 실제 스팸 여부와 관계없이 (0,1) 확률을 무작위로 부여하는 모델이 있다고 가정하자. 스팸 1000개, 정상 메일 1000개가 있다고 하자.
> 임곗값이 0.7이면 스팸 중 스팸으로 예측하는게 약 300개일 것이고, 정상 중 스팸으로 예측하는 것도 300개일 것이다. 그러면 (FPR, TPR)은 (0.3, 0.3)이다.
> 서로 다른 임곗값들에 대해 마찬가지로 반복해보면, 점들이 대각선 위에 놓인다.
> 모델이 스팸과 정상 메일을 구별하지 못한다는 것이다.

In the spam classifier example, a spam classifier with AUC of 0.5 assigns a random spam email a higher probability of being spam than a random legitimate email only half the time.

![Figure 3. A graph of TPR (y-axis) against FPR (x-axis) showing the
performance of a random 50-50 guesser: a diagonal line from (0,0)
to (1,1).](https://developers.google.com/static/machine-learning/crash-course/images/auc_0-5.png)

**Figure 3.** ROC and AUC of completely random guesses.

> **Precision-recall curve (PRC)**
> AUC and ROC work well for comparing models when the dataset is roughly balanced between classes. 
> When the dataset is imbalanced, precision-recall curves (PRCs) and the area under those curves may offer a better comparative visualization of model performance.
> Precision-recall curves are created by plotting precision on the y-axis and recall on the x-axis across all thresholds.
> ![Precision-recall curve example with downward convex curve from (0,1)
to (1,0)](https://developers.google.com/static/machine-learning/crash-course/images/prauc.png)

> 보충설명) **불균형할 때 ROC-AUC보다 PRC가 차이를 더 잘 보여주는 이유**
> 데이터가 스팸 100개, 정상 9900개라고 가정해보자.
> Recall이 0.8일 때 A, B 두 모델의 FPR이 0.01, 0.03이라고 해보자.
> FPR 차이로 보면 0.02지만, 수치로 보면 B는 A보다 정상 메일을 더 많이 오분류한다.
> 계산해보면 정밀도는 모델 A, B는 0.45, 0.21로 차이가 커진다.

## AUC and ROC for choosing model and threshold

AUC is a useful measure for comparing the performance of two different models, as long as the dataset is roughly balanced. 
The model with greater area under the curve is generally the better one.

![Figure 4.a. ROC/AUC graph of a model with AUC=0.65.](https://developers.google.com/static/machine-learning/crash-course/images/auc_0-65.png) ![Figure 4.b. ROC/AUC graph of a model with AUC=0.93.](https://developers.google.com/static/machine-learning/crash-course/images/auc_0-93.png)

**Figure 4.** ROC and AUC of two hypothetical models. The curve on the right, with a greater AUC, represents the better of the two models.

The points on a ROC curve closest to (0,1) represent a range of the best-performing thresholds for the given model. 
As discussed in the [Thresholds](https://developers.google.com/machine-learning/crash-course/classification/thresholding), [Confusion matrix](https://developers.google.com/machine-learning/crash-course/classification/thresholding#confusion_matrix) and [Choice of metric and tradeoffs](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall#choice_of_metric_and_tradeoffs) sections, the threshold you choose depends on which metric is most important to the specific use case. 
Consider the points A, B, and C in the following diagram, each representing a threshold:

![Figure 5. A ROC curve of AUC=0.84 showing three points on the
convex part of the curve closest to (0,1) labeled A, B, C in order.](https://developers.google.com/static/machine-learning/crash-course/images/auc_abc.png)

**Figure 5.** Three labeled points representing thresholds.

If false positives (false alarms) are highly costly, it may make sense to choose a threshold that gives a lower FPR, like the one at point A, even if TPR is reduced. 
Conversely, if false positives are cheap and false negatives (missed true positives) highly costly, the threshold for point C, which maximizes TPR, may be preferable. 
If the costs are roughly equivalent, point B may offer the best balance between TPR and FPR.

Here is the ROC curve for the data we have seen before:

## Exercise: Check your understanding

1. In practice, ROC curves are much less regular than the illustrations given above. Which of the following models, represented by their ROC curve and AUC, has the best performance?

2. Which of the following models performs worse than chance?

3. Which of the following changes can be made to the worse-than-chance model in the previous question to cause it to perform better than chance?

- Reverse the predictions, so predictions of **1** become **0**, and predictions of **0** become **1**.
- Have it always predict the positive class.
- Have it always predict the negative class.

4. Imagine a situation where it's better to allow some spam to reach the inbox than to send a business-critical email to the spam folder. You've trained a spam classifier for this situation where the positive class is spam and the negative class is not-spam. Which of the following points on the ROC curve for your classifier is preferable?