## Overview

Many problems require a probability estimate as output. 
[**Logistic regression**](https://developers.google.com/machine-learning/glossary#logistic_regression) is an extremely efficient mechanism for calculating probabilities. 
Practically speaking, you can use the returned probability in either of the following two ways:

- Applied "as is." For example, if a spam-prediction model takes an email as input and outputs a value of `0.932`, this implies a `93.2%` probability that the email is spam.
- Converted to a [**binary category**](https://developers.google.com/machine-learning/glossary#binary-classification) such as `True` or `False`, `Spam` or `Not Spam`.
    
This module focuses on using logistic regression model output **as-is**. In the [Classification module](https://developers.google.com/machine-learning/crash-course/classification/index), you'll learn how to convert this output into a binary category.

## Sigmoid function

You might be wondering how a logistic regression model can ensure its output represents a probability, always outputting a value between 0 and 1. 
As it happens, there's a family of functions called **logistic functions** whose output has those same characteristics. 
The standard logistic function, also known as the [**sigmoid function**](https://developers.google.com/machine-learning/glossary#sigmoid-function) (_sigmoid_ means "s-shaped"), has the formula:

$$ f(x) = \frac{1}{1+e^{-x}} $$

where:

- $f(x)$ is the output of the sigmoid function.
- $e$ is [Euler's number](https://wikipedia.org/wiki/E_\(mathematical_constant\)): a mathematical constant ≈ 2.71828.
- $x$ is the input to the sigmoid function.

Figure 1 shows the corresponding graph of the sigmoid function.

![Sigmoid (s-shaped) curve plotted on the Cartesian coordinate plane,
centered at the origin.](https://developers.google.com/static/machine-learning/crash-course/logistic-regression/images/sigmoid_function_with_axes.png)

**Figure 1.** Graph of the sigmoid function. The curve approaches 0 as $x$ values decrease to negative infinity, and 1 as $x$ values increase toward infinity.

As the input, `x`, increases, the output of the sigmoid function approaches but never reaches `1`. 
Similarly, as the input decreases, the sigmoid function's output approaches but never reaches `0`.

> The table below shows the output values of the sigmoid function for input values in the range –7 to 7. 
> Note how quickly the sigmoid approaches 0 for decreasing negative input values, and how quickly the sigmoid approaches 1 for increasing positive input values.
> However, no matter how large or how small the input value, the output will always be greater than 0 and less than 1.

### Transforming linear output using the sigmoid function

The following equation represents the linear component of a logistic regression model:

$$ z = b + w_{1}x_{1} + w_{2}x_{2} + \cdots + w_{N}x_{N}$$

where:

- $z$ is the output of the linear equation, also called the [**log odds**](https://developers.google.com/machine-learning/glossary#log-odds).
- $b$ is the bias.
- The $w$ values are the model's learned weights.
- The $x$ values are the feature values for a particular example.

To obtain the logistic regression prediction, the $z$ value is then passed to the sigmoid function, yielding a value (a probability) between 0 and 1:

$$ y' = \frac{1}{1+e^{-z}} $$

where:

- $y'$ is the output of the logistic regression model.
- $e$ is [Euler's number](https://wikipedia.org/wiki/E_\(mathematical_constant\)): a mathematical constant ≈ 2.71828.
- $z$ is the linear output (as calculated in the preceding equation).

> **more about log odds**
> In the equation $z = b + w_{1}x_{1} + w_{2}x_{2} + \cdots + w_{N}x_{N}$, 
> $z$ is referred to as the **log-odds** because if you start with the following sigmoid function (where is the output of a logistic regression model, representing a probability):
> $$ y = \frac {1}{1+e^{-z}}$$
> 
> And then solve for $z$:
> 
> $$ z= \ln(\frac{y}{1-y}) $$
> 
> Then $z$ is defined as the natural logarithm of the ratio of the probabilities of the two possible outcomes: $y$ and $1 – y$.

> 추가설명) 통계학에서 오즈(odds, 승산으로 번역)의 의미: 어떤 일이 일어날 확률을 일어나지 않을 확률로 나눈 값이다. $y=0.8$이면 확률은 0.8이고, 오즈는 4이다. 여기에 로그를 취했으므로 **로그 오즈** 라고 부르고, 이 함수를 **로짓(logit)** 이라고도 한다.

> 추가설명2) 왜 이 해석이 중요할까?
> 확률 $y$는 0과 1사이에만 있지만, 로그 오즈 $z$ 는 $-\infty$, $+\infty$ 어떤 값이든 가능하다.
> 예를 들어 $y=0.5$ 이면 $z=0$이고, $y \rightarrow 1$이면 $z \rightarrow +\infty$이다.
> 즉, 로지스틱 회귀는 로그 오즈가 feature에 대해 선형이라고 가정하는 모델이다.

Figure 2 illustrates how linear output is transformed to logistic regression output using these calculations.

![Left: Line with the points (-7.5, –10), (-2.5, 0), and (0, 5)
highlighted. Right: Sigmoid curve with the corresponding transformed
points (-10, 0.00004), (0, 0.5), and (5, 0.9933) highlighted.](https://developers.google.com/static/machine-learning/crash-course/logistic-regression/images/linear_to_logistic.png)

**Figure 2.** Left: graph of the linear function $z = 2x + 5$, with three points highlighted. Right: Sigmoid curve with the same three points highlighted after being transformed by the sigmoid function.

In Figure 2, a linear equation becomes input to the sigmoid function, which bends the straight line into an s-shape. 
Notice that the linear equation can output very big or very small values of z, but the output of the sigmoid function, y', is always between 0 and 1, exclusive. 
For example, the yellow square on the left graph has a z value of –10, but the sigmoid function in the right graph maps that –10 into a y' value of 0.00004.

## Exercise: Check your understanding

A logistic regression model with three features has the following bias and weights:

$$ b = 1 \\
	 w_1 = 2 \\
	 w_2 = -1 \\ 
	 w_3 = 5
$$

Given the following input values:

$$ x_1 = 0 \\
	 x_2 = 10 \\
	 x_3 = 2
$$

Answer the following two questions.

1. What is the value of _z_ for these input values?
	- -1
	- 0
	- 0.731
	- 1
2. What is the logistic regression prediction for these input values?
	- 0.268
	- 0.5
	- 0.731
	- 1