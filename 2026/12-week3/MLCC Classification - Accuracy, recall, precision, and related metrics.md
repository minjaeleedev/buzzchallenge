## Overview

True and false positives and negatives are used to calculate several useful metrics for evaluating models. 
Which evaluation metrics are most meaningful depends on the specific model and the specific task, the cost of different misclassifications, and whether the dataset is balanced or imbalanced.

All of the metrics in this section are calculated at a single fixed threshold, and change when the threshold changes. 
Very often, the user tunes the threshold to optimize one of these metrics.

## Accuracy (정확도)

[**Accuracy**](https://developers.google.com/machine-learning/glossary#accuracy) is the proportion of all classifications that were correct, whether positive or negative. 
It is mathematically defined as:

$$ \text{Accuracy} = \frac{\text{correct classifications}}{\text {total classifications}} = \frac{TP+TN}{TP+TN+FP+FN} $$

In the spam classification example, accuracy measures the _fraction of all emails correctly classified._

A perfect model would have zero false positives and zero false negatives, and therefore an accuracy of 1.0, or 100%.

Because it incorporates all four outcomes from the [confusion matrix](https://developers.google.com/machine-learning/crash-course/classification/thresholding#confusion_matrix) (TP, FP, TN, FN), given a balanced dataset, with similar numbers of examples in both classes, accuracy can serve as a coarse-grained measure of model quality. 
For this reason, it is often the default evaluation metric used for generic or unspecified models carrying out generic or unspecified tasks.

However, when the dataset is imbalanced, or where one kind of mistake (FN or FP) is more costly than the other, which is the case in most real-world applications, it's better to optimize for one of the other metrics instead.

For heavily imbalanced datasets, where one class appears very rarely, say 1% of the time, a model that predicts negative 100% of the time would score 99% on accuracy, despite being useless.

> **Note:** In machine learning (ML), words like _recall_, _precision_, and _accuracy_ have mathematical definitions that may differ from, or be more specific than, more commonly used meanings of the word.

## Recall, or true positive rate (재현율, 참양성률)

The **true positive rate (TPR)**, or the proportion of all actual positives that were classified correctly as positives, is also known as [**recall**](https://developers.google.com/machine-learning/glossary#recall).

Recall is mathematically defined as:

$$\text{Recall(or TPR)} = \frac{\text{correctly classified actual positives}}{\text{all actual positives}} = \frac{TP}{TP + FN}$$

False negatives are actual positives that were misclassified as negatives, which is why they appear in the denominator. 
In the spam classification example, recall measures the _fraction of spam emails that were correctly classified as spam._ 
This is why another name for recall is **probability of detection**: it answers the question "What fraction of spam emails are detected by this model?"

A hypothetical perfect model would have zero false negatives and therefore a recall (TPR) of 1.0, which is to say, a 100% detection rate.

In an imbalanced dataset where the number of actual positives is very low, recall is a more meaningful metric than accuracy because it measures the ability of the model to correctly identify all positive instances. 
For applications like disease prediction, correctly identifying the positive cases is crucial.
A false negative typically has more serious consequences than a false positive. 
For a concrete example comparing recall and accuracy metrics, see the notes in the definition of [**recall**](https://developers.google.com/machine-learning/glossary#recall).

## False positive rate(거짓양성률)

The [**false positive rate (FPR)**](https://developers.google.com/machine-learning/glossary#false-positive-rate-fpr) is the proportion of all actual negatives that were classified _incorrectly_ as positives, also known as the **probability of false alarm.** 
It is mathematically defined as:

$$\text{FPR} = \frac{\text{incorrectly classified actual negatives}}{\text{all actual negatives}} = \frac{FP}{FP + TN}$$

False positives are actual negatives that were misclassified, which is why they appear in the denominator. 
In the spam classification example, FPR measures the _fraction of legitimate emails that were incorrectly classified as spam,_ or the model's rate of false alarms.

A perfect model would have zero false positives and therefore a FPR of 0.0, which is to say, a 0% false alarm rate.

For an imbalanced dataset, FPR is generally a more informative metric than accuracy.
However, if the number of actual negatives is very low, FPR may not be an ideal choice, due to its volatility. 
For example, if there are only four actual negatives in a dataset, one misclassification results in an FPR of 25%, while a second misclassification causes the FPR to jump to 50%. 
In cases like this, [precision](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall?_gl=1*zueb7e*_up*MQ..*_ga*MTAwNjUwNTMxMi4xNzk3NzcyODI4*_ga_SM8HXJ53K2*czE3OTc3NzI4MjgkbzEkZzAkdDE3OTc3NzI4MjgkajYwJGwwJGgw#precision) (described next) may be a more stable metric for evaluating the effects of false positives.

## Precision (정밀도)

[**Precision**](https://developers.google.com/machine-learning/glossary#precision) is the proportion of all the model's positive classifications that are actually positive. 
It is mathematically defined as:

$$\text{Precision} = \frac{\text{correctly classified actual positives}}{\text{everything classified as positive}} = \frac{TP}{TP + FP}$$

In the spam classification example, precision measures the _fraction of emails classified as spam that were actually spam._

A hypothetical perfect model would have zero false positives and therefore a precision of 1.0.

In an imbalanced dataset where the number of actual positives is very, very low, say 1-2 examples in total, precision is less meaningful and less useful as a metric.

Precision improves as false positives decrease, while recall improves when false negatives decrease. 
But as seen in the previous section, increasing the classification threshold tends to decrease the number of false positives and increase the number of false negatives, while decreasing the threshold has the opposite effects. 
As a result, precision and recall often show an inverse relationship, where improving one of them worsens the other.

Try it yourself:

> What does NaN mean in the metrics?
> NaN, or "not a number," appears when dividing by 0, which can happen with any of these metrics. 
> When TP and FP are both 0, for example, the formula for precision has 0 in the denominator, resulting in NaN. 
> While in some cases NaN can indicate perfect performance and could be replaced by a score of 1.0, it can also come from a model that is practically useless. 
> A model that never predicts positive, for example, would have 0 TPs and 0 FPs and thus a calculation of its precision would result in NaN.

## Choice of metric and tradeoffs

The metric(s) you choose to prioritize when evaluating the model and choosing a threshold depend on the costs, benefits, and risks of the specific problem. 
In the spam classification example, it often makes sense to prioritize recall, nabbing all the spam emails, or precision, trying to ensure that spam-labeled emails are in fact spam, or some balance of the two, above some minimum accuracy level.

| Metric                           | Guidance                                                                                                                                                                                                                              |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Accuracy                         | Use as a rough indicator of model training progress/convergence for balanced datasets.<br><br>For model performance, use only in combination with other metrics.<br><br>Avoid for imbalanced datasets. Consider using another metric. |
| Recall  <br>(True positive rate) | Use when false negatives are more expensive than false positives.                                                                                                                                                                     |
| False positive rate              | Use when false positives are more expensive than false negatives.                                                                                                                                                                     |
| Precision                        | Use when it's very important for positive predictions to be accurate.                                                                                                                                                                 |

### (Optional, advanced) F1 score

The **F1 score** is the harmonic mean (a kind of average) of precision and recall.

Mathematically, it is given by:

$$F_1 = 2 \times \frac{\text{precision} \times \text{recall}}{\text{precision} + \text{recall}} = \frac{2TP}{2TP + FP + FN}$$

This metric balances the importance of precision and recall, and is preferable to accuracy for class-imbalanced datasets. 
When precision and recall both have perfect scores of 1.0, F1 will also have a perfect score of 1.0. 
More broadly, when precision and recall are close in value, F1 will be close to their value.
When precision and recall are far apart, F1 will be similar to whichever metric is worse.

> **왜 산술평균이 아니라 조화평균일까?** 
> 산술평균은 한쪽이 아주 나빠도 다른 쪽이 높으면 점수가 괜찮게 나오지만, 조화평균은 **작은 값 쪽으로 가까워진다**. 
> 앞에서 본 "모든 메일을 스팸으로 예측하는 모델"을 예로 들어 보자. 재현율은 1.0이고, 스팸이 10%라면 정밀도는 0.1이다.
>  - 산술평균: (1.0 + 0.1) / 2 = **0.55**
> - F1: 2 × (1.0 × 0.1) / (1.0 + 0.1) ≈ **0.18**
> F1 지표를 통해 쓸모없는 모델이라는 게 드러난다.

## Exercise: Check your understanding

1. A model outputs 5 TP, 6 TN, 3 FP, and 2 FN. Calculate the recall.
- 0.625
- 0.714
- 0.455

2. A model outputs 3 TP, 4 TN, 2 FP, and 1 FN. Calculate the precision.

- 0.75
- 0.429
- 0.6

3. You're building a binary classifier that checks photos of insect traps for whether a dangerous invasive species is present. If the model detects the species, the entomologist (insect scientist) on duty is notified. Early detection of this insect is critical to preventing an infestation. A false alarm (false positive) is easy to handle: the entomologist sees that the photo was misclassified and marks it as such. Assuming an acceptable accuracy level, which metric should this model be optimized for?

- Recall
- Precision
- False positive rate (FPR)