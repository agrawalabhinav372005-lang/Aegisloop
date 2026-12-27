# Mathematical foundations

## Forecast distribution

With component weights \(w_k=\operatorname{softmax}(z)_k\), means \(\mu_k\), and scales \(\sigma_k>0\), the mixture CDF is

$$
F(x)=\sum_k w_k\,\Phi\!\left(\frac{x-\mu_k}{\sigma_k}\right),
\qquad \sum_k w_k=1.
$$

A central \(1-\alpha\) interval uses the mixture quantiles at probabilities \(\alpha/2\) and \(1-\alpha/2\). To compute them, solve \(F(x)=p\) for each probability. The mixture mean for point error is \(\sum_k w_k\mu_k\).

## Gaussian mixture scoring

For an issued distribution with independent draws \(X,X'\sim F\) and an observed target \(y\), CRPS is

$$
\operatorname{CRPS}(F,y)=\mathbb E|X-y|-\tfrac12\mathbb E|X-X'|.
$$

Define \(A(d,s)=2s\phi(d/s)+d[2\Phi(d/s)-1]\), the mean absolute value of a normal random variable with mean \(d\) and scale \(s\). For Gaussian mixtures, conditioning each expectation on its component gives

$$
\operatorname{CRPS}(F,y)=
\sum_i w_i A(y-\mu_i,\sigma_i)
-\tfrac12\sum_{i,j}w_iw_j A\!\left(\mu_i-\mu_j,\sqrt{\sigma_i^2+\sigma_j^2}\right).
$$

Here \(\phi\) and \(\Phi\) are the standard normal density and CDF. Lower CRPS is better. [Proper scoring rules by Gneiting and Raftery](https://doi.org/10.1198/016214506000001437) and [Gaussian mixture CRPS by Grimit et al.](https://doi.org/10.1256/qj.05.235)

## Point baselines

For target y(t), persistence predicts y(t-1) and seasonal naive predicts y(t-24). With e = actual minus predicted, bias is mean(e), MAE is mean(|e|), MSE is mean(e squared), and RMSE is the square root of MSE. Relative skill for a loss L is 1 - L(model)/L(reference) when the reference loss is positive.

## Ridge autoregression

For centered standardized histories and targets, Ridge minimizes the sum of squared errors plus alpha times the squared coefficient norm. The fitted intercept restores the mean and is unpenalized. The objective is the residual sum of squares plus $\alpha\|\beta\|_2^2$. At the optimum the residuals sum to zero and their inner products with the design columns equal alpha times the corresponding coefficients.

## Heteroscedastic MLP

The network estimates a history-dependent mean and SD. Its normalized Gaussian SD is Softplus(rho) + a positive floor. The floor is 0.01 for three clients and 0.10 for MT_131. Training minimizes Gaussian negative log likelihood and checkpoint selection minimizes validation normalized CRPS. Per-client mean and scale use different inverse transformations.

## Offline MLP scale calibration

For a fixed forecast mean and original positive SD, let $z_i=(y_i-\mu_i)/s_i$. The NLL change per observation averaged over the calibration rows is $\log c + (c^{-2}-1)\operatorname{mean}(z_i^2)/2$. Differentiating with respect to $\log c$ gives $1-\operatorname{mean}(z_i^2)/c^2$. For positive RMS the optimum is the residual RMS, projected onto the allowed interval $[c_{\min},\infty)$. At zero RMS the lower bound minimizes the constrained objective. Changing units multiplies both residual and scale by the same constant.

## Mixture inference

Stable log-sum-exp gives mixture NLL. Central intervals invert the weighted CDF, and mixture variance includes both within-component variance and differences in component means.

## Differentiable two-component scores

For each observation the diagonal CRPS contribution subtracted from the first expectation is $\sum_i w_i^2\sigma_i/\sqrt{\pi}$ because $A(0,\sqrt{2}\sigma_i)=2\sigma_i/\sqrt{\pi}$. The two equal off-diagonal terms together subtract $w_1w_2 A(\mu_1-\mu_2,\sqrt{\sigma_1^2+\sigma_2^2})$. For logits $z$, the derivative of NLL with respect to $z_i$ is $w_i-w_i f_i(y)/\sum_j w_j f_j(y)$, where $f_i$ is the component density.


## Gate-only adaptation

For completed examples $H_t$, let $x_i$ be the scaled feature row, $g_\theta$ the gate and $F_{ik}$ the frozen expert distributions. The gate update minimizes

$$
L_t(\theta)=\frac{1}{|H_t|}\sum_{i\in H_t}
\operatorname{CRPS}\left(\sum_k \operatorname{softmax}(g_\theta(x_i))_k F_{ik},y_i\right).
$$

Only the weights depend on the gate parameters. The historical objective evaluates the current gate on past examples. The replay score uses the distribution saved before each observation. [Synthetic comparisons](RESULTS.md)
