## Overview

Let's say you have a logistic regression model for spam-email detection that predicts a value between 0 and 1, representing the probability that a given email is spam. 
A prediction of 0.50 signifies a 50% likelihood that the email is spam, a prediction of 0.75 signifies a 75% likelihood that the email is spam, and so on.

> signify: 뜻하다, 나타내다, 의미하다

You'd like to deploy this model in an email application to filter spam into a separate mail folder. 
But to do so, you need to convert the model's raw numerical output (e.g., `0.75`) into one of two categories: "spam" or "not spam."

To make this conversion, you choose a threshold probability, called a [**classification threshold**](https://developers.google.com/machine-learning/glossary#classification-threshold). 
Examples with a probability above the threshold value are then assigned to the [**positive class**](https://developers.google.com/machine-learning/glossary#positive_class), the class you are testing for (here, `spam`). 
Examples with a lower probability are assigned to the [**negative class**](https://developers.google.com/machine-learning/glossary#negative_class), the alternative class (here, `not spam`).

> 분류 임곗값에 대한 추가 설명(more details on the classification threshold)
> You may be wondering: what happens if the predicted score is equal to the classification threshold (for instance, a score of 0.5 where the classification threshold is also 0.5)? 
> Handling for this case depends on the particular implementation chosen for the classification model. 
> The [Keras](https://keras.io/) library predicts the negative class if the score and threshold are equal, but other tools/frameworks may handle this case differently

Suppose the model scores one email as 0.99, predicting that email has a 99% chance of being spam, and another email as 0.51, predicting it has a 51% chance of being spam. 
If you set the classification threshold to 0.5, the model will classify both emails as spam. 
If you set the threshold to 0.95, only the email scoring 0.99 will be classified as spam.

While 0.5 might seem like an intuitive threshold, it's not a good idea if the cost of one type of wrong classification is greater than the other, or if the classes are imbalanced. 
If only 0.01% of emails are spam, or if misfiling legitimate emails is worse than letting spam into the inbox, labeling anything the model considers at least 50% likely to be spam as spam produces undesirable results.

## Confusion matrix (혼동 행렬)

The probability score is not reality, or [**ground truth**](https://developers.google.com/machine-learning/glossary#ground_truth). 
There are four possible outcomes for each output from a binary classifier. 
For the spam classifier example, if you lay out the ground truth as columns and the model's prediction as rows, the following table, called a [**confusion matrix**](https://developers.google.com/machine-learning/glossary#confusion_matrix), is the result:

|               | **실제 양성(Actual positive)**                                                                                                                                               | **실제 음성(Actual negative)**                                                                                                                                     |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| **예측 양성** | **참양성(TP)**: 스팸 이메일을 스팸으로 올바르게 분류한 경우입니다. 스팸함으로 자동으로 보내지는 스팸 메시지가 여기에 해당합니다.                            | **거짓양성(FP)**: 스팸이 아닌 이메일을 스팸으로 잘못 분류한 경우입니다. 결국 스팸함에 들어가게 되는 정상 이메일이 여기에 해당합니다.              |
| **예측 음성** | **거짓음성(FN)**: 스팸 이메일을 스팸이 아닌 것으로 잘못 분류한 경우입니다. 스팸 필터에 걸리지 않고 받은편지함까지 들어오는 스팸 이메일이 여기에 해당합니다. | **참음성(TN)**: 스팸이 아닌 이메일을 스팸이 아닌 것으로 올바르게 분류한 경우입니다. 받은편지함으로 바로 전달되는 정상 이메일이 여기에 해당합니다. |

Notice that the total in each row gives all predicted positives (TP + FP) and all predicted negatives (FN + TN), regardless of validity. 
The total in each column, meanwhile, gives all real positives (TP + FN) and all real negatives (FP + TN) regardless of model classification.

When the total of actual positives is not close to the total of actual negatives, the dataset is [**imbalanced**](https://developers.google.com/machine-learning/glossary#class_imbalanced_data_set). 
An instance of an imbalanced dataset might be a set of thousands of photos of clouds, where the rare cloud type you are interested in, say, volutus clouds, only appears a few times.

## Effect of threshold on true and false positives and negatives

Different thresholds usually result in different numbers of true and false positives and true and false negatives. The following video explains why this is the case.

Try changing the threshold yourself.

This widget includes three toy datasets:

- **Separated**, where positive examples and negative examples are generally well differentiated, with most positive examples having higher scores than negative examples.
- **Unseparated**, where many positive examples have lower scores than negative examples, and many negative examples have higher scores than positive examples.
- **Imbalanced**, containing only a few examples of the positive class.

### Check your understanding

1. Imagine a phishing or malware classification model where phishing and malware websites are in the class labeled **1** (true) and harmless websites are in the class labeled **0** (false). This model mistakenly classifies a legitimate website as malware. What is this called?

- A true positive
- A true negative
- A false negative
- A false positive

2. In general, what happens to the number of false positives when the classification threshold increases? What about true positives? Experiment with the slider above.

- True positives increase. False positives decrease.
- Both true and false positives increase.
- Both true and false positives decrease.

3. In general, what happens to the number of false negatives when the classification threshold increases? What about true negatives? Experiment with the slider above.

- Both true and false negatives increase.
- True negatives increase. False negatives decrease.
- Both true and false negatives decrease.