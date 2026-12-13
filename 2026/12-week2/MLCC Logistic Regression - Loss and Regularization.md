## Overview

[**Logistic regression**](https://developers.google.com/machine-learning/glossary#logistic_regression) models are trained using the same process as [**linear regression**](https://developers.google.com/machine-learning/crash-course/linear-regression) models, with two key distinctions:

- Logistic regression models use [**Log Loss**](https://developers.google.com/machine-learning/glossary#Log_Loss) as the loss function instead of [**squared loss**](https://developers.google.com/machine-learning/glossary#l2-loss).
- Applying [regularization](https://developers.google.com/machine-learning/crash-course/overfitting/regularization) is critical to prevent [**overfitting**](https://developers.google.com/machine-learning/glossary#overfitting).

The following sections discuss these two considerations in more depth.

## Log Loss

In the [Linear regression module](https://developers.google.com/machine-learning/crash-course/linear-regression), you used [**squared loss**](https://developers.google.com/machine-learning/glossary#l2-loss) (also called L2 loss) as the [**loss function**](https://developers.google.com/machine-learning/glossary#loss-function). 
**Squared loss works well** for a linear model where **the rate of change of the output values is constant**. 
For example, given the linear model $y'=b+3x_1$ , each time you increment the input value $x_1$ by 1, the output value $y'$ increases by 3.

However, the rate of change of a logistic regression model is _not_ constant. 
As you saw in [Calculating a probability](https://developers.google.com/machine-learning/crash-course/logistic-regression/sigmoid-function), the [**sigmoid**](https://developers.google.com/machine-learning/glossary#sigmoid-function) curve is s-shaped rather than linear. 
When the log-odds ($z$) value is closer to 0, small increases in $z$ result in much larger changes to $y$ than when $z$ is a large positive or negative number. 
The following table shows the sigmoid function's output for input values from 5 to 10, as well as the corresponding precision required to capture the differences in the results.

|input|logistic output|required digits of precision|
|---|---|---|
|5|0.993|3|
|6|0.997|3|
|7|0.999|3|
|8|0.9997|4|
|9|0.9999|4|
|10|0.99996|5|

If you used squared loss to calculate errors for the sigmoid function, as the output got closer and closer to `0` and `1`, you would need more memory to preserve the precision needed to track these values.

> 보충설명) 정밀도 유지에 따라 메모리가 더 든다는 것이 제곱 손실을 쓰지 않는 핵심적인 이유는 아니다. 
> float32, float64는 원래 크기가 고정이므로 값이 1에 가까워진다고 메모리를 더 쓰는건 아니다.
> 출력이 0이나 1에 가까이 붙으면 확률 공간에서의 차이가 아주 작아진다는 직관을 표현하는 것으로 이해해야 한다.
> 로지스틱 회귀에서 로그 손실을 사용하는 이유는 다음 세 가지로 볼 수 있다.
> 1. 기울기 소실 문제
> 제곱손실을 쓴다고 가정해보자. $L=(\sigma(z)-y)^2$를 $z$로 미분하면
> $$ \frac{\partial L}{\partial z} = 2(\sigma(z)-y)\cdot\sigma(z)(1-\sigma(z))$$
> 여기서 $\sigma(z)(1-\sigma(z))$는 sigmoid의 도함수이다. 
> 식을 보면 $z$가 크거나 작으면 기울기는 0에 가까워진다. 그래서 정답이 $y=1$인데 모델이 $\sigma(z) \approx 0$으로 확신해서 틀린 경우에도 기울기가 거의 0이 되어, 학습이 진행되지 않는다.
> 로그 손실을 쓰면 기울기를 다음처럼 정리할 수 있다.
> $$ \frac{\partial L}{\partial z} = \sigma(z) - y$$
> 시그모이드 도함수 항이 사라지므로, 크게 틀릴수록 기울기도 큰 상태로 유지할 수 있다.
> 2. 볼록성
>  로그 손실은 로지스틱 회귀의 가중치에 대해 convex 함수이므로 local minimum에 갇힐 걱정이 없다. 시그모이드에 제곱 손실을 붙이면 가중치에 대해 볼록하지 않게 된다. (예시가 여러개 일 때)
> 3. 확률적 근거
> 로그 손실은 레이블이 베르누이 분포를 따른다고 가정했을 때의 **negative log-likelihood**와 같다. 
> 그래서 로그 손실을 최소화하는 것은 최대우도추정(MLE)과 같다. 선형 회귀의 제곱 손실이 가우시안 노이즈 가정에서 나오는 것과 같은 관계이다.

> 보충설명2) Linear Regression은 왜 제곱손실을 쓰는가?
> 로지스틱 회귀에서 로그 손실을 쓰는 세 가지 이유를 선형 회귀에 적용해 보면, 선형 회귀에서는 제곱 손실이 같은 조건을 만족한다.
> 1. 기울기
> 선형 회귀의 예측은 $y'=z$이고, sigmoid를 거치지 않는다. $L=(y'-y)^2$를 $z$로 미분하면
> $$ \frac{\partial L}{\partial z} = 2(y'-y)$$
> 기울기가 오차에 비례하므로, 크게 틀릴수록 기울기도 커진다. sigmoid의 도함수 항이 없어서 기울기 소실 문제가 생기지 않는다.
> 2. 볼록성
> 예측 $y'$이 가중치에 대한 선형 함수이므로, 제곱 손실은 가중치에 대해 convex 함수이다. 그래서 경사 하강법으로 찾은 최솟값이 전체 최솟값이 된다.
> 3. 확률적 근거
> 레이블이 예측값에 평균이 0이고 분산이 일정한 가우시안 노이즈 $\epsilon$이 더해진 값, 즉 $y = y' + \epsilon$이라고 가정하자. 이때 **negative log-likelihood**는 상수항을 제외하면 제곱 오차의 합에 비례한다.
> 그래서 제곱 손실을 최소화하는 것은 가우시안 노이즈 가정에서의 최대우도추정(MLE)과 같다.
> 
> 정리하면, 제곱 손실은 레이블의 분포를 가우시안으로 가정했을 때의 negative log-likelihood이고, 로그 손실은 레이블의 분포를 베르누이로 가정했을 때의 negative log-likelihood이다. 예측하려는 값이 연속적인 수치인지 확률인지에 따라 알맞은 손실 함수가 달라진다.

Instead, the loss function for logistic regression is [**Log Loss**](https://developers.google.com/machine-learning/glossary#Log_Loss). The Log Loss equation returns the logarithm of the magnitude of the change, rather than just the distance from data to prediction. Log Loss is calculated as follows:

$$\text{Log Loss} = -\frac{1}{N}\sum^{N}_{i=1} \left[ y_i\log(y'_i) + (1-y_i)\log(1-y'_i) \right]$$

where:

- $N$ is the number of labeled examples in the dataset
- $i$ is the index of an example in the dataset (e.g., $(x_3, y_3)$ is the third example in the dataset)
- $y_i$ is the label for the $i$th example. Since this is logistic regression, $y_i$ must either be 0 or 1.
- $y'_i$ is your model's prediction for the $i$th example (somewhere between 0 and 1), given the set of features in $x_i$.

> More about Log Loss
> This form of the Log Loss function calculates the mean Log Loss across all points in the dataset. 
> Using **mean Log Loss** (as opposed to total Log Loss) is desirable in practice, because it enables us to **decouple tuning of the batch size and the learning rate.**

## Regularization in logistic regression

[**Regularization**](https://developers.google.com/machine-learning/glossary#regularization), a mechanism for penalizing model complexity during training, is extremely important in logistic regression modeling. 
Without regularization, the asymptotic nature of logistic regression would keep driving loss towards 0 in cases where the model has a large number of features. 
Consequently, most logistic regression models use one of the following two strategies to decrease model complexity:

- [L2 regularization](https://developers.google.com/machine-learning/crash-course/overfitting/regularization)
- [Early stopping](https://developers.google.com/machine-learning/crash-course/overfitting/regularization#early_stopping_an_alternative_to_complexity-based_regularization): Limiting the number of training steps to halt training while loss is still decreasing.

> **Note:** You'll learn more about regularization in the [Datasets, Generalization, and Overfitting](https://developers.google.com/machine-learning/crash-course/overfitting) module of the course.



